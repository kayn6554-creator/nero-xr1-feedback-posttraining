# Phase 2 实现审计：损失、Mask、DDP 与测试缺口

> 这是针对当前归档源码和 2026-12-01 实际 resolved config 的静态审查。它提出需要验证/修改的项目，不代表这些修复已经提交或训练过。

## 1. 总体判断

核心负反馈损失的**局部数学梯度方向正确**，参考分支也采用同噪声、同时间步、同动作目标比较。但当前实现存在三个高优先级问题：

1. **DDP 各 rank 本地均值再平均**，不等价于全局负样本加权均值。
2. **负样本 KTO 直接复用 nero_joint_sb action mask**，把 Step Flag 也纳入负反馈。
3. **当前指标没有全局 KTO 统计**，不能判断真实负反馈梯度强度。

另有失败 chunk 的时间归因粒度、失败类型未进入 loss、测试未覆盖 KTO 梯度等问题。

## 2. P1：DDP 的本地负样本均值

### 2.1 当前实现

xr1.py 的逻辑等价于：

    m_neg = action_mask[is_neg_rep].float()
    denom = m_neg.sum(dim=(1, 2)).clamp_min(1.0)
    mse_theta = (((pred - target).pow(2)) * m_neg).sum((1, 2)) / denom
    mse_ref = (((ref_pred - target).pow(2)) * m_neg).sum((1, 2)) / denom
    w_neg = sample_weight_rep[is_neg_rep].float()
    loss_kto = (sigmoid(-beta * (mse_theta - mse_ref)) * w_neg).sum() / w_neg.sum().clamp_min(1e-6)

这个均值是在**当前 rank 的负样本集合**上计算。某个 rank 没有负样本时，走 pred.sum() * 0.0。DDP 再平均各 rank 梯度。

当前目标：

\[
g_{local-DDP}=\frac{1}{R}\sum_{r=1}^{R}
\nabla\left(
\frac{\sum_{i\in N_r}w_i\ell_i}
{\sum_{i\in N_r}w_i+\epsilon}
\right)
\]

而合并所有 rank 后的全局样本加权目标是：

\[
g_{global}=\nabla\left(
\frac{\sum_r\sum_{i\in N_r}w_i\ell_i}
{\sum_r\sum_{i\in N_r}w_i+\epsilon}
\right)
\]

两者一般不相等，尤其是负样本稀疏、不同 rank 负样本数差异较大时。

### 2.2 本次数据下的稀疏程度

负样本占比约 3.9274%，每卡 microbatch=4。近似独立采样时：

- 单卡一个 microbatch 至少含 1 个负样本：约 14.81%；
- 四卡合计 16 个样本的一个 microbatch 至少含 1 个负样本：约 47.33%；
- 单个 rank 跨 4 个 gradient-accumulation microbatches（16 个样本）至少遇到一个负样本：约 47.33%。

这些是基于随机抽样的概率估计，不是日志中直接观测的 rank 计数。

在负样本梯度近似同质的简化情况下，本地 batch 有负样本的 rank 才贡献一个本地均值；DDP 仍除以 world size。期望梯度幅度可能只有全局样本均值目标的大约 0.148 量级。这个数是诊断估算，不是实际测得的缩放系数；具体值取决于 rank 分配、负样本权重和各样本梯度。

### 2.3 推荐修正

每个 rank 计算本地负样本 numerator 与 denominator；对 denominator 做跨 rank 求和（不需要梯度），并利用 DDP 的梯度平均机制缩放本地 numerator：

\[
L_r^{backward}=R\cdot\frac{S_r}{D_{global}}
\]

其中 S_r=sum(w_i*l_i)，D_global=sum_r sum_i(w_i)。DDP 对 rank 梯度取平均后，得到全局加权均值的梯度。需要处理 global denominator 为 0 的情况，并为日志另行 all-reduce numerator/denominator。

注意 gradient accumulation：若每个 microbatch 单独做全局均值，最终是 microbatch 均值的平均；若要求整个 optimizer step 内按所有负样本统一归一，需要进一步跨 accumulation window 累积分子/分母或设计等价缩放。实现时应先明确目标定义。

必须补充 4-rank 单元测试：不同 rank 分配 0、1、多个负样本时，DDP 梯度应与单进程把同一 global batch 合并计算的梯度一致。

## 3. P1：Step Flag 被纳入负样本 Mask

本次 resolved config：

- data：action_layout=nero_joint_sb
- model：action_layout=nero_joint
- data 的 build_action_mask() 会依据 nero_joint_sb 将 0:7 joints、7 gripper、8 step_flag 置为有效。
- KTO 使用被 prefix 裁剪后的 action_mask，没有排除 index 8。

因此，负样本的 Step Flag 也参与 e_theta 与 e_ref 的比较。Step Flag 是“当前帧是否已经进入下一 step”的阶段边界监督，并非机械臂物理控制量。

**建议：**
- 新增独立 kto_action_mask，默认对 0:8 物理控制维度施加负反馈；
- Step Flag 保留正样本监督；
- 只有在能确认“阶段边界本身错误”时，才引入单独的 boundary-negative 标签/损失；
- 报告中分别统计 physical-action KTO 与 Step-Flag 监督，不混成一个指标。

### model/data action_layout 名称不一致

当前模型配置是 nero_joint，数据配置是 nero_joint_sb。在当前 xr1.py 中，模型侧 action_layout 主要影响默认 freq_excluded_dims 和 Piper 左臂特殊 frequency weighting；本次明确设置 freq_excluded_dims=[]，所以没有证据表明这个名字差异改变了本次 KTO mask。真正决定 KTO mask 的是 dataset 返回的 action_mask。仍建议把模型侧配置名统一为 nero_joint_sb，避免后续恢复默认参数时出现隐式差异。

## 4. P1：fail chunk 的时间归因过粗

prepare_posttrain_data.py 对 st_outcome == "fail" 设置 is_negative=True，而 eff_steps 初值为 30。只有前置 done chunk 若跨入下一 fail step，才按 boundary 截断。负样本本身通常是完整 30-step horizon 的负目标；每个 chunk 只有一个有效 anchor（valid_frames=[0]）。

这意味着模型被要求降低对整个失败 chunk horizon 的拟合。实际错误可能只发生在末尾的夹爪时机、接触位置或插入深度；前面一段动作可能是合理的。

建议未来增加：
- 失败发生时间 / 首次偏离时间；
- 动作维度级 attribution（joint、gripper、Step Flag 分开）；
- 时间权重 w_t，只对明确相关的时间区间施加负反馈；
- 无法可靠定位的失败保持低权重或仅作 episode-level 标签，不伪造精确帧标签。

## 5. P1：fail_kind 存储但未进入训练目标

数据准备脚本把 fail_kind 放入 source 元数据，但训练 forward 读取的关键标签是 is_negative 和 sample_weight。因此提前合爪、抓取偏位、未夹住、插入深度不足等失败在当前损失里没有区别。

建议先保留统一 KTO 作为 baseline，再做 failure-conditioned ablation：根据可靠的失败标签选择 action mask、时间权重或纠正目标。不要在缺少标注置信度时直接按 fail_kind 施加强假设。

## 6. P1：日志不具备全局可解释性

BaseRunner.training_step 对每个 loss 调用 self.log(...)，未设置 sync_dist=True。而 loss_kto 在本地无负样本时直接为 0。metrics.csv 因此不能作为全局 KTO loss 曲线。

推荐额外记录：
- kto/negative_count_local、kto/negative_count_global
- kto/active_rank_count
- kto/numerator_global、kto/weight_denominator_global
- kto/loss_global、kto/weighted_contribution
- kto/delta_error_mean、分位数、正负号比例
- physical action 与 Step Flag 分开的误差
- 每个 optimizer step 内的负样本数，而不是只记录 rank-zero 当前 microbatch。

仅对本地均值使用 sync_dist=True 仍不够；应该先聚合分子/分母，再计算全局加权均值。

## 7. P2：正负损失的误差加权不完全对称

正向 compute_flow_loss() 使用由 prefix prediction error 得到的 weight，并按有效元素归一；负向 KTO 的 mse_theta/mse_ref 则使用普通 masked squared error，没有使用同一个 weight。这不是必然错误，但代表正向与负向对不同时间位置/动作维度的强调方式不同。建议将其作为显式算法选择写入配置，并做 weighted/unweighted KTO 消融。

## 8. P1：参考分支正确性需要测试兜底

源码在参考 VLM 与 DiT forward 时使用 disable_adapter()，并在 torch.no_grad() 下计算。若 PEFT wrapper 不具备预期 API，当前 fallback nullcontext() 会让参考分支仍启用 adapter，导致 policy/ref 不再是两个不同策略。当前 Stage2 LoRA 测试主要验证 adapter 注入、trainable 参数集合和 checkpoint round-trip；没有覆盖参考输出、disable-adapter 是否真正生效、参考梯度是否为零、KTO 梯度方向。

建议 Stage 2 + KTO 启用时对缺少 disable_adapter 的模块直接 fail-fast，而不是静默 fallback。新增测试：
1. adapter enabled 与 disabled 输出在固定输入上有可测差异（使用可控的非零 LoRA 权重）；
2. reference forward 的所有参数梯度为 None；
3. reference 权重在一次 optimizer step 前后完全不变；
4. e_theta<e_ref 时负反馈梯度推动 e_theta 增大；
5. 负样本不进入正向 MSE/Frequency/Choice/Score；
6. 全正、全负、混合 batch 都能正常反向；
7. DDP 不同 rank 负样本数下梯度与 global-batch reference 一致。

## 9. 建议的修复优先级

| 优先级 | 工作 | 验收 |
|---|---|---|
| P0 | 保留当前 Phase 2 checkpoint，先完成只读评估 | 不覆盖原始 checkpoint |
| P1 | KTO 全局 DDP 分子/分母归一化 | 4-rank 与单进程梯度一致 |
| P1 | KTO mask 排除 Step Flag | 物理动作负反馈与边界监督分开 |
| P1 | Reference adapter fail-fast 与梯度测试 | 参考分支固定、无梯度 |
| P1 | 增加全局 KTO 监控 | 负样本数、全局 loss、delta、梯度可见 |
| P2 | 时间/维度级失败归因 | 有可信标注与 ablation |
| P2 | failure-conditioned / counterfactual correction | 有同状态正确修正轨迹 |

**当前只完成审计与建议，不修改训练代码、不覆盖 checkpoint，也没有声称这些修复已经验证。**
