# Phase 2 算法复盘：Reference-relative Flow Matching Negative Suppression

> 复盘对象：M5 Step Flag → Phase 1 正向后训练 → Phase 2 负反馈后训练  
> 代码位置：xr1-posttrain/mibot/models/VLA/xr1.py  
> 训练证据：evidence/phase2-20261201/  
> 本文区分源码事实、训练证据与研究判断；不是 Phase 2 真机效果报告。

## 1. 一句话概括

Phase 2 以 Phase 1 合并模型作为初始化和参考基准：成功/人类样本继续使用原有正向 Flow Matching、Frequency、Choice、Score 监督；失败 rollout 不进入这四项正向监督，而是通过比较当前策略与关闭 LoRA 后的参考策略在同一噪声、同一时间步、同一目标动作上的 Flow 预测误差，推动当前策略增大对失败动作轨迹的回归误差。

因此，当前方法的准确定位是：

**Reference-relative Flow Matching Negative Suppression（参考策略相对的 Flow Matching 负样本抑制）**。

项目内部称其为 Flow-KTO；这个名称可以作为工程简称，但不应将其描述为已经实现了标准 KTO 目标。

## 2. Phase 2 实际加载和训练什么

### 2.1 初始化

本次 resolved config 记录：

- 起点：/data/hep/panhe/models/m5-posttrain-phase1/merged.ckpt
- stage2=true
- posttrain_from_full_ckpt=true
- reset_action_boundaries=false
- VLM LoRA：rank 16、alpha 32、dropout 0.05，target modules 为 q/k/v/o projection
- DiT LoRA：rank 16、alpha 32、dropout 0.05，target modules 为 qkv/o/gate/up/down projection
- stage2_full_trainable_modules=[]

训练日志参数统计：

| 参数 | 数值 |
|---|---:|
| 模型总参数 | 5,526,361,600 |
| 可训练参数 | 24,182,784 |
| VLM LoRA | 11,796,480 |
| DiT LoRA | 12,386,304 |
| 可训练占比 | 约 0.437% |

Stage 2 先加载 Phase 1 full checkpoint，再注入 VLM 与 DiT LoRA；基础参数冻结。参考分支不是另存一份独立模型：同一个模型对象在前向时通过 disable_adapter() 暂时关闭 LoRA，并在 torch.no_grad() 下计算参考输出。它节省了重复保存一份完整基座的需要，但参考前向仍然有额外计算和 KV/激活开销。

### 2.2 正负样本如何分工

| 样本 | Flow MSE / Frequency | Choice / Score | KTO surrogate |
|---|---|---|---|
| 人类示范 | 是 | 是 | 否 |
| 成功 rollout | 是 | 是 | 否 |
| 失败前的 done/safe chunk | 是 | 是 | 否 |
| fail chunk | 否 | 否 | 是 |

源码中 pos_rep = ~is_neg_rep，正向 Flow loss 仅对非负样本计算；Choice/Score 同样通过 pos_orig 排除负样本。负样本只进入 KTO surrogate。

### 2.3 当前数据池

训练日志与已有 evidence/dataset-stats.json 交叉核对：

| 类别 | 文件/轨迹数 | 进入 Phase 2 的 anchors |
|---|---:|---:|
| 人类示范 | 429 | 99,563 |
| 正向 rollout | 224 chunks | 21,280（重复后） |
| 负向 rollout | 52 chunks | 4,940（重复后） |
| 合计 | 705 JSON | 125,783 |

人类 anchors 99,563 由总数扣除 rollout anchors 得出，并与 Phase 1 的 dwell 过滤统计相符。负样本占训练 anchors 约 3.93%。正/负 rollout 的 21,280/4,940 是重复采样后的数量，不是独立真机执行次数；重复采样不会增加独立失败案例。

## 3. Flow Matching 目标与负反馈损失

模型训练时采样噪声 noise 和 Flow 时间步 t：

    noisy_action = (1 - t) * noise + t * action
    target = action - noise

其中 action 是数据集中的动作目标，target 是对应条件概率路径的 Flow 向量场监督。当前策略预测为 v_theta，关闭 LoRA 的 Phase 1 参考策略预测为 v_ref。

在有效动作 mask M 上，源码计算：

\[
e_\theta =
\frac{\sum M\odot(v_\theta-u)^2}{\max(\sum M,1)}
\qquad
e_{ref} =
\frac{\sum M\odot(v_{ref}-u)^2}{\max(\sum M,1)}
\]

其中 u 表示 Flow target。负样本损失为：

\[
L_{neg}=\frac{\sum_i w_i\,\sigma[-\beta(e_{\theta,i}-e_{ref,i})]}
{\sum_i w_i+\epsilon}
\]

本次配置 kto_beta=2.0、kto_weight=0.2。总损失为：

\[
L =
0.5L_{MSE}
+1.0L_{freq}
+0.5L_{choice}
+0.5L_{score}
+0.2L_{neg}
\]

这里的 kto_beta 是负反馈 sigmoid 的温度系数；模型内部用于 Flow 时间步采样的 Beta(1.5,1.0) 分布是另一件事，不要混淆。

### 3.1 梯度方向

令 d=e_theta-e_ref，则：

\[
L_{neg}=\sigma(-\beta d)
\]

\[
\frac{\partial L_{neg}}{\partial e_\theta}
=-\beta\sigma(-\beta d)(1-\sigma(-\beta d)) < 0
\]

因此，最小化该损失会推动当前策略增大失败样本上的 Flow 回归误差；参考分支在 no_grad 下，不接收梯度。

- d>0：当前策略对失败 Flow target 的误差已经高于参考策略，损失低于 0.5。
- d=0：两者误差相等，损失为 0.5。
- d<0：当前策略比参考策略更容易拟合失败 target，损失高于 0.5，惩罚会推动误差差值向正方向移动。

**数学方向与“降低对失败动作的拟合”这一意图一致。** 但这只证明了 surrogate 的局部梯度方向，不证明真实生成概率下降，也不证明真机成功率提高。

### 3.2 同噪声配对是优点

当前策略与参考策略复用同一批 noise、timestep、prefix、状态条件、位置编码和动作 target。这个配对设计能减少两次独立随机采样带来的方差，使误差差值更有可比性。应保留这一设计。

## 4. 为什么它不是标准 KTO

标准 KTO（Ethayarajh et al., ICML 2024）基于策略与参考策略的 log-probability ratio，并通过 prospect-theoretic utility 对 desirable / undesirable 二元反馈进行优化。

本项目的负反馈分支：

- 没有计算 log pi_theta(y|x) - log pi_ref(y|x)；
- 没有计算动作序列的精确 log probability；
- 没有复现标准 KTO 的 reference-point / utility 目标；
- 使用的是两个 Flow 向量场的 masked MSE 差值，再经过 sigmoid。

因此它是 **KTO-inspired / preference-inspired surrogate**，不是标准 KTO 的直接实现。建议论文或技术报告使用“参考策略相对的 Flow Matching 负样本抑制”，并在方法部分明确给出 surrogate 公式。

参考：
- Ethayarajh et al., KTO: Model Alignment as Prospect Theoretic Optimization, ICML 2024: https://proceedings.mlr.press/v235/ethayarajh24a.html
- Lipman et al., Flow Matching for Generative Modeling: https://arxiv.org/abs/2210.02747

## 5. 方法的能力边界

### 5.1 它告诉模型“不要更像这样”，但没有提供替代动作

负样本项只要求当前策略相对参考策略增大失败动作的 Flow 回归误差。它没有指出应该向左移动、延迟合爪、改变插入深度或采取哪条恢复轨迹。

因此它是负向排斥/抑制，不是显式失败纠正。若同一观测下没有正确替代动作，模型可能只是降低对某个动作的拟合，而不一定学到更好的动作。

### 5.2 参考相对，不等于绝对安全

即使 e_theta>e_ref，也只说明当前策略比参考策略更难拟合该失败 Flow target。若参考模型本身对该失败动作误差已经很大，或两者在绝对误差上都很差，surrogate 仍不能表达动作是否安全、是否成功。

### 5.3 失败标签没有进入细粒度目标

数据文件保存了 source.fail_kind，但当前模型训练实际使用的是 is_negative 与 sample_weight。不同失败类型目前共用同一个负反馈公式；失败类型不会自动转化为不同动作维度、时间区间或恢复目标。

### 5.4 当前负样本按完整 horizon 抑制

数据准备脚本对 st_outcome == "fail" 设置 is_negative=True，而 eff_steps 默认 30；只有跨越到 fail 的前置 done chunk 才会根据 boundary 截断。因而一个 fail chunk 的完整 30-step 动作 horizon 会作为负目标，而不是只标记最后几帧。

这不等于 30 个独立负样本：每个 rollout chunk 的 valid_frames=[0]，它是一个 anchor 对应一个 30-step action horizon。

### 5.5 Step Flag 可能被一起抑制

数据配置使用 action_layout=nero_joint_sb，其有效 mask 包括关节 0:7、夹爪 7、Step Flag 8。KTO 直接复用这个 action_mask，因此负样本损失也覆盖第 9 维 Step Flag。

Step Flag 是阶段边界监督，不是物理执行动作。若失败来自抓取/对位，而 Step Flag 本身正确，当前损失仍会压低模型对这段正确边界信号的拟合。这是下一版应优先拆开的监督通道。

## 6. 当前结论

**已经实现并跑完：** Phase 1 正向锚定 + Phase 2 参考相对 Flow 误差负反馈，Phase 2 达到 1000/1000 optimizer steps。

**已经由代码确认：** 正负样本分流、同噪声参考比较、参考分支 no-grad / disable-adapter、负样本 sigmoid 误差差值。

**尚未证明：** 负反馈在 DDP 下的目标权重是否等于设计值、负样本拟合是否稳定下降、Step Flag 是否受损、正向能力是否遗忘、真实机器人成功率是否提高。

在完成 DDP 修正、mask 分离、离线 holdout 和真机对照前，不应将 Phase 2 描述为“已经学会避免失败”。
