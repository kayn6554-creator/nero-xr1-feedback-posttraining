# 审计：已证实、风险与验收

本次包含服务器证据包复核、训练日志与 metrics.csv 分析、resolved config 检查，以及当前仓库源码静态审查。没有执行新的 GPU 训练、checkpoint merge 或真机实验。

## 1. 状态更新

- Phase 1：1900/1900 optimizer steps 完成。
- Phase 2：已完成 1000/1000 optimizer steps；保存 step500 与 step1000 checkpoint。
- 早期因 merged.ckpt 不存在而启动失败是历史状态；14:36 左右后续启动成功并训练到 max_steps。
- Phase 2 当前只能标记为“训练完成”。离线 holdout、模型导出和真机效果仍未验证。

## 2. 风险与验收门槛

|优先|问题|当前证据与验收|
|---|---|---|
|P0|checkpoint 保护与完整性|step500/step1000 文件清单存在，last.ckpt 指向 step1000；证据包未含权重/hash。先算 SHA256、检查 global_step/state_dict/finite，再在新目录导出，绝不覆盖原件。|
|P1|DDP KTO 本地均值|各 rank 本地对负样本求均值，DDP 平均 rank 梯度；不等价于全局负样本加权均值。实现 global numerator/denominator，并与单进程 global batch 梯度对照。|
|P1|KTO metrics 非全局|BaseRunner.training_step 的 self.log 未设 sync_dist；当前 CSV 的 17/20 零值是 rank-local 记录，不能代表全局关闭。增加 negative count、active ranks、global numerator/denominator、global loss 和 delta error。|
|P1|Step Flag 负向 mask|nero_joint_sb 的 action mask 包含 index 8，KTO 直接复用。默认只对物理动作维度负向约束，Step Flag 单独监督/评价。|
|P1|Reference adapter|参考 VLM/DiT 依赖 disable_adapter + no_grad；缺少 API 时 fallback nullcontext 有静默风险。Stage2 + KTO 必须 fail-fast，并测试输出差异、无梯度和权重冻结。|
|P1|失败时间归因|fail chunk 默认 effective_steps=30，整个 30-step horizon 作为一个负样本 anchor。需要更精确的首次偏离时间、动作维度和安全前缀标注。|
|P1|fail_kind 未进入 loss|数据存储 fail_kind，但模型训练只读 is_negative/sample_weight。不同失败类型目前没有不同损失或维度权重。|
|P1|训练代码来源 dirty|训练 HEAD=54915a9，但工作区 120 files changed，关键文件 modified；完整 git diff 未归档。补齐关键文件 diff/hash 才能锁定真实训练源码。|
|P1|真机收益未知|没有 Phase 1/Phase 2 holdout 或 A/B 数据。不能声称成功率提升、提前合爪减少或对位改善。|
|P2|正负目标加权不对称|正向 Flow loss 使用 prefix prediction-derived weight；负向 KTO 用普通 masked MSE。明确这是设计选择并做 weighted/unweighted ablation。|
|P2|model/data action_layout 命名不一致|resolved config 中 model=nero_joint、data=nero_joint_sb；本次 freq_excluded_dims=[]，未见直接影响 KTO mask，但应统一以避免默认参数差异。|
|P2|训练步数与日志稀疏|metrics.csv 每 50 steps 一条，共 20 条；只可用于粗略诊断，不可代替逐 step/global metrics 或 validation。|

## 3. 当前算法最小验收

1. 固定 noise/timestep/prefix，验证 KTO 梯度方向。
2. Reference adapter disabled、no_grad，基础权重保持不变。
3. 负样本不进入正向 MSE/Frequency/Choice/Score。
4. KTO physical-action mask 与 Step Flag mask 分开。
5. 4-rank 不同负样本分配下，DDP 梯度与单进程 global-batch 梯度一致。
6. 全正、全负、混合 batch 和某 rank 无负样本时都能稳定训练。
7. 保存/加载 checkpoint 后 adapter 和固定输入输出一致。

## 4. 真机验收

原始 M5、Phase 1、Phase 2 同场景随机交替。重点 weigh 提前合爪、pH 对位偏差/未夹住，并检查温度、TDS、红外等任务是否遗忘。记录每个任务的成功/尝试分子分母、阶段 done/fail、失败类型、超时、动作异常、人工接管、执行时间、模型 hash、配置和 run ID。

先 dry-run，核对动作边界、夹爪和 Step Flag；live 测试由现场操作者保留急停控制权。小样本结果标为探索性，不夸大显著性。

## 5. 下一步

按 [CURRENT_STATE.md](../handoff/CURRENT_STATE.md) 的顺序：保护 checkpoint → 锁定 dirty working tree → 完成离线算法单测与 holdout → 通过后再部署和真机 A/B。

详细分析：
- [Phase 2 算法复盘](PHASE2_ALGORITHM_REVIEW.md)
- [Phase 2 训练分析](PHASE2_TRAINING_ANALYSIS.md)
- [Phase 2 实现审计](PHASE2_IMPLEMENTATION_AUDIT.md)
- [Phase 2 效果验证协议](PHASE2_EVALUATION_PROTOCOL.md)
- [下一阶段研究路线](NEXT_RESEARCH_DIRECTIONS.md)
