# 下一阶段研究方向：从负样本抑制到失败纠正

## 1. 当前 Phase 2 的位置

现有方法已经建立了一个有价值的起点：

- Phase 1：成功示范与成功 rollout 提供正向动作锚定；
- Phase 2：失败 rollout 与 Phase 1 reference 比较，降低当前策略对失败 Flow target 的拟合。

但它仍然是 episode/chunk 级负反馈。模型没有明确收到“失败发生在哪一帧、哪个控制维度、应该如何修正”的信息。

下一步不应直接叠加更多损失，而应先确认当前 Phase 2 的负反馈梯度确实按预期生效，再逐步提高反馈粒度。

## 2. 路线 A：先修复当前方法（Phase 2.1）

优先级最高，目标是让现有算法可解释、可复现：

1. 将 KTO loss 改为跨 rank 全局分子/分母归一化；
2. 将物理动作 mask 与 Step Flag mask 分开；
3. 参考分支必须 fail-fast 验证 disable_adapter；
4. 记录每 rank / global negative count、delta error、weighted contribution；
5. 补齐 KTO 梯度方向、DDP 等价性、参考模型冻结测试；
6. 固定数据划分，完成 Phase 1/2 离线 holdout 对照。

这一步不需要改变研究问题，只是让 Phase 2 的实现与实验结论可信。

## 3. 路线 B：Failure-conditioned Feedback

目标：不再把所有失败都作为相同的负样本。

数据结构可以逐步扩展为：

- fail_kind：失败类别；
- fail_step：失败所属任务阶段；
- fail_time / fail_frame：首次明确偏离时间；
- affected_dimensions：受影响的关节、夹爪或末端控制维度；
- confidence：失败归因置信度；
- safe_prefix：确认仍然正确的前缀；
- correction_available：是否有可用修正示范。

模型目标：
- 对明确导致失败的物理动作维度施加负反馈；
- 对确定正确的安全前缀不施加负反馈；
- Step Flag 单独监督；
- 低置信度失败只作弱约束或不进入细粒度 loss。

例如：
- 提前合爪：主要定位夹爪闭合时机，不应该自动惩罚整段接近动作；
- pH 探头对位偏差：重点关注末端位置/姿态和接触前后的时间区间；
- 插入深度不足：重点关注插入方向与深度阶段，而不是把前面的抓取和搬运都当成失败。

关键前提是标注可信。不能从最终失败标签反推精确的错误帧，也不能把失败后未执行的动作当作真实执行轨迹。

## 4. 路线 C：Counterfactual Positive Actions

这是从“不要这样做”迈向“应该怎么修正”的关键。

构造同一任务条件下的对照：
- 失败轨迹 A：在观测 x 下执行动作 a_bad，最终失败；
- 修正轨迹 B：在尽可能相同的观测 x 或可恢复状态下执行动作 a_good，最终成功。

模型不仅看到 a_bad 不应被拟合，也看到 a_good 值得被拟合。

可用来源：
1. 人类遥操作纠正；
2. 失败后人工接管并完成剩余任务；
3. 复位到相同状态后重新执行成功轨迹；
4. 仿真中在相同初始状态下搜索可行修正动作；
5. 由规划/视觉伺服模块生成候选修正，再由真机验证。

注意：如果两条轨迹的观测状态差异很大，就不能直接把它们当成严格 counterfactual pair。需要记录 reset 状态、观测差异、物体位姿和操作者介入。

可能的目标组合：
- 正向 Flow Matching：拟合成功修正动作；
- 负向 Flow surrogate：降低失败动作拟合；
- Pairwise / ranking objective：在同一条件下让成功修正相对失败动作更受偏好；
- Recovery objective：学习从失败前状态恢复，而不是仅拒绝失败动作。

## 5. 必做消融

| 实验 | 变化 | 要回答的问题 |
|---|---|---|
| Baseline | Phase 1 | 正向锚定基线 |
| Current Phase 2 | 当前实现 | 现有负反馈是否有增益 |
| Global DDP | 仅修正全局归一化 | 原实现是否低估负反馈 |
| No-StepFlag KTO | 负反馈排除 Step Flag | 是否避免阶段边界被误伤 |
| Temporal mask | 仅惩罚错误时间段 | 粗粒度标签是否拖累正确动作 |
| Failure-conditioned | 按 fail_kind 分配维度/时间权重 | 失败类型是否需要不同策略 |
| Counterfactual | 增加同条件成功修正动作 | 提供正向替代是否优于单纯抑制 |

每次只改变一个关键因素，保留模型、数据划分、训练步数和部署协议的版本记录。

## 6. 研究问题如何逐步升级

可以将研究主线表述为：

**阶段一：Can failure feedback suppress repeated failed action patterns?**  
验证参考相对 Flow 负反馈是否能抑制失败动作拟合，同时保持成功能力。

**阶段二：Can the model identify which part of an action caused failure?**  
研究失败反馈的时间和动作维度信用分配。

**阶段三：Can the model learn a better correction instead of merely avoiding a bad action?**  
通过 counterfactual successful correction 学习更好的替代动作。

**阶段四：Can the robot recover online after detecting execution deviation?**  
把离线失败经验迁移到在线偏差检测与恢复执行。

建议当前先完成 Phase 2.1 与离线/真机对照，再决定是否进入下一阶段。不要把路线图中的想法写成已经实现的功能。
