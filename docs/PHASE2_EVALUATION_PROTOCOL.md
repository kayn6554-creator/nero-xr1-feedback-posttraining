# Phase 2 效果验证方案：离线对照与 NERO 真机评测

## 1. 验证目标

当前只能确认 Phase 2 训练完成，不能确认算法有效。评测需要分别回答：

1. 负样本上的 Flow 预测是否相对 Phase 1 发生预期变化？
2. 人类示范与成功 rollout 上的原有动作能力是否保留？
3. Step Flag 阶段边界能力是否受到负反馈影响？
4. 真机上目标失败类型是否减少，整体任务成功率是否提高？

训练集 loss 不能替代以上验证。

## 2. 模型对照组

至少保留三个模型：

| 组别 | 模型 | 用途 |
|---|---|---|
| A | 原始 M5 Step Flag | 后训练前基线 |
| B | Phase 1 | 仅正向经验强化 |
| C | Phase 2 | 正向强化 + 负反馈 |

如果后续完成算法修正，再增加：
- D：Phase 2 + global DDP normalization；
- E：Phase 2 + physical-action-only KTO mask；
- F：Phase 2 + failure-conditioned temporal mask；
- G：Phase 2 + counterfactual correction。

所有模型必须使用相同的输入协议、相机键、动作布局、Step Flag 解释、prompt 和安全约束。

## 3. 离线 holdout 评测

### 3.1 数据隔离

按原始 rollout run / episode / 场景划分 train 与 holdout，不允许同一个 run 的 chunk 分散到两边。重复采样的副本必须跟随原始 chunk 一起划分，不能将重复样本当作独立测试数据。

建议 holdout 至少覆盖：
- 人类成功示范；
- 真机成功 rollout；
- done/safe chunk；
- fail chunk；
- 不同 fail_kind；
- 不同任务类型。

### 3.2 固定随机条件比较

对 Phase 1 与 Phase 2 使用相同 observation、state、action target、noise、Flow timestep、prefix length 和 action mask。记录：

\[
\Delta e=e_{Phase2}-e_{Phase1}
\]

分别报告：
- 成功样本的 MSE / Frequency；
- 失败样本的 MSE；
- 物理动作维度 0:8；
- Step Flag 维度 8；
- 不同 fail_kind；
- 不同任务与阶段。

理想方向是：负样本的物理动作 Flow 误差相对增加，同时成功/人类样本误差不显著恶化。该方向仍是 surrogate 诊断，不直接等于成功率。

### 3.3 必须输出的离线统计

| 指标 | 目的 |
|---|---|
| policy Flow MSE | 当前模型拟合目标的程度 |
| reference Flow MSE | Phase 1 对照 |
| delta error | Phase 2 相对 Phase 1 的变化 |
| negative KTO raw loss | surrogate 数值 |
| negative KTO weighted contribution | 乘以 kto_weight 后的实际损失贡献 |
| positive MSE / Frequency | 监测原有能力 |
| Choice / Score | 监测候选动作能力 |
| Step Flag accuracy / F1 | 单独监测阶段边界 |
| per-failure-type metrics | 判断不同失败类型是否同向变化 |

所有指标按样本数报告，不只报告总体均值；对小类别同时报告样本量和置信区间。

## 4. 算法单元测试

在重新训练前完成：

1. **梯度符号：** 构造 e_theta<e_ref 的负样本，反向传播后确认更新方向使 e_theta 增大；反向情况同样测试。
2. **Reference 固定：** adapter disabled + no_grad 的参考输出稳定，reference 参数无梯度、optimizer step 前后权重不变。
3. **正负分流：** 负样本不进入正向 MSE/Frequency/Choice/Score；正样本不进入 KTO。
4. **Mask：** 物理动作 mask 与 Step Flag mask 分开验证；prefix 后有效长度正确。
5. **DDP：** 4 rank 分别放置 0、1、多条负样本，比较 DDP 梯度与单进程合并 batch 梯度。
6. **极端 batch：** 全正、全负、混合 batch、某 rank 无负样本、全局无负样本。
7. **数值稳定：** BF16 mixed 下 loss/gradient finite，sigmoid 不发生意外饱和。
8. **保存恢复：** checkpoint 保存、重新加载后 adapter 状态与固定输入输出一致。

## 5. 真机 A/B 评测

### 5.1 实验控制

- 在相同任务、相同工位、相同物体初始位姿与相同 prompt 下对照。
- 采用随机交替顺序执行 A/B/C，避免时间、光照、机械臂温度和操作者熟练度成为系统偏差。
- 尽可能使用相同的起始状态；每次任务前恢复机械臂和物体状态。
- 记录模型版本、checkpoint hash、配置、服务端口、run ID、相机状态和人工干预。
- 首轮先 dry-run / 低风险检查，确认动作范围、夹爪和 Step Flag 后再执行 live；现场操作者保留急停控制权。

### 5.2 核心任务和失败类型

优先检查：
- weigh：提前合爪、称重物体夹持不稳；
- pH：探头对位偏差、没有夹住、插入深度不足；
- 其他温度/TDS/红外测温任务：检查是否出现能力遗忘或动作边界错误。

不要只报告总体成功率。必须按阶段记录 done/fail、失败类型、超时和人工干预。

### 5.3 评价指标

| 指标 | 定义 |
|---|---|
| Task success rate | 成功完成任务数 / 尝试总数 |
| Step success rate | 每个子阶段 done 数 / 该阶段尝试数 |
| Premature-grasp rate | 提前合爪失败次数 / 相关任务次数 |
| Alignment failure rate | 对位失败次数 / 相关任务次数 |
| Missed-grasp rate | 未夹住次数 / 相关任务次数 |
| Boundary error rate | Step Flag 过早/过晚/遗漏次数 / 边界总数 |
| Completion time | 从任务启动到完成的时间 |
| Intervention rate | 需要人工接管/重置的次数 / 尝试总数 |

每项指标报告分子、分母，不只报百分比。先做小规模 pilot 估计方差和基线，再决定正式样本量；不要预先把少量成功样本解释为显著提升。

### 5.4 统计比较

如果三个模型在相同起始状态上配对测试，保留每个起始状态的配对结果。二元成功/失败可考虑配对检验（例如 McNemar）；不同场景、任务和失败类型应分层报告。样本量不足时明确标记为探索性结果。

## 6. 通过标准

Phase 2 只有同时满足以下条件，才可以写“真机效果改善”：

- 离线 holdout 负样本的物理动作 delta error 呈预期方向；
- 成功/人类 holdout 的动作误差和 Step Flag 指标没有明显恶化；
- 真机目标失败类型减少；
- 整体成功率或关键阶段成功率改善；
- 其他任务没有明显遗忘；
- 对照实验有可复查的样本量、分子分母和模型版本。

在完成这些验证之前，结论只能是“训练完成，算法效果待验证”。
