# 当前交接：2026-12-03 Phase 2 训练完成后的状态

## 1. 当前结论

|事项|状态与依据|
|---|---|
|Phase 1|训练日志确认 1900/1900 optimizer steps 完成；Phase 2 成功运行从 Phase 1 merged.ckpt 路径加载|
|Phase 2|**已完成 1000/1000 optimizer steps**；成功日志明确记录 max_steps=1000 reached|
|Phase 2 runtime|2026-12-01，4×RTX 4090，DDP/NCCL，BF16 mixed，约 1h11m|
|训练池|705 JSON，训练日志每个 rank 均报告 125,783 finite-epoch samples|
|模型参数|5,526,361,600 total；24,182,784 trainable；VLM LoRA 11,796,480；DiT LoRA 12,386,304|
|训练配置|每卡 batch 4，梯度累积 4，名义 global optimizer batch 64；KTO weight=0.2，beta=2.0|
|checkpoint|step500、step1000 文件均存在；last.ckpt 指向 epoch0-step1000.ckpt；目录约 21GB|
|KTO metrics|20 个稀疏记录中 3 个非零，值约 0.4965/0.4984/0.5083；当前是 rank-local 指标，不是全局 KTO 曲线|
|离线效果|尚无 Phase 1 vs Phase 2 holdout 指标|
|真机效果|尚无 Phase 2 A/B 成功率或失败类型对照|
|导出/部署|本证据包未包含 Phase 2 merge/export 成功记录或真机部署记录|

## 2. 训练历史

两次较早的 Phase 2 启动在 14:24:01 与 14:31:16（UTC+8）因找不到 /data/hep/panhe/models/m5-posttrain-phase1/merged.ckpt 而失败；每次 4 个 rank 均生成 FileNotFoundError diagnostics。之后 14:36 左右成功启动，完成 1000 steps。不要再沿用旧状态“Phase 2 尚未训练”。

## 3. 数据组成

|类别|文件/chunk|训练 anchors|
|---|---:|---:|
|人类示范|429 episodes|99,563|
|正向 rollout|224 chunks|21,280（重复采样后）|
|负向 rollout|52 chunks|4,940（重复采样后）|
|合计|705 JSON|125,783|

负样本约占 3.93%。重复采样数不是独立真机失败次数。训练池总数由日志直接确认；分项与已有 dataset-stats.json 交叉核对。

## 4. 重要算法审计结果

1. 当前负反馈是参考相对 Flow Matching MSE surrogate，不是标准 KTO log-probability 目标。
2. 数学梯度方向正确：最小化 sigmoid[-beta*(MSE_policy-MSE_ref)] 会推动 policy 增大对失败 Flow target 的误差；这不等于证明生成概率或真机失败率下降。
3. 负样本 KTO 复用 nero_joint_sb action mask，Step Flag index 8 也被纳入负向约束；建议将物理动作和 Step Flag mask 分开。
4. 每个 DDP rank 本地求负样本均值，再由 DDP 平均梯度，不等价于全局按负样本权重求均值；当前 metrics 也没有 sync_dist/global denominator。
5. fail_kind 虽保存在 source 元数据，但没有进入训练损失；所有 fail 类型共用一个负反馈目标。
6. fail chunk 默认 effective_steps=30，整个 30-step horizon 作为一个负样本 anchor；还没有细粒度的错误时间/动作维度归因。
7. 训练关键文件的参考分支、KTO 梯度和 DDP 归一化测试尚不充分。

详见：
- docs/PHASE2_ALGORITHM_REVIEW.md
- docs/PHASE2_TRAINING_ANALYSIS.md
- docs/PHASE2_IMPLEMENTATION_AUDIT.md
- docs/PHASE2_EVALUATION_PROTOCOL.md
- docs/NEXT_RESEARCH_DIRECTIONS.md

## 5. 代码来源与可复现性

训练服务器 /data/hep/panhe/xr1_posttrain 的 Git HEAD 为 54915a968a9fd7d30bdd04919b8a8141da1c2221，commit message 为 copy of senior's xr1 code (baseline, unmodified)，但工作区 dirty。git status 摘要为 120 files changed，1024 insertions，69198 deletions；包括 VLA、JsonDataset、DataModule、collate、runner 和 tools/train.py 等关键文件。上传证据未包含完整 git diff。

因此当前仓库快照可用于理解和接手，但不能仅用这个 baseline SHA 唯一重建训练源码。下一次归档应保存关键源文件 diff 或 SHA256。

## 6. 下一步（按顺序）

### A. 保护当前结果
- 不覆盖、不删除 step500 / step1000 checkpoint。
- 在服务器计算两个 checkpoint 的 SHA256、文件大小、mtime，并记录 last.ckpt realpath。
- 只读检查 checkpoint 内 global_step、state_dict key、adapter 权重和 optimizer/scheduler 状态。
- 如果导出，使用新目录；先核对 merge 前后固定输入输出，不覆盖原 checkpoint。

### B. 锁定训练源码
- 对 xr1.py、json_dataset.py、base_datamodule.py、custom_collate.py、io.py、base_runner.py、tools/train.py 采集 git diff 或文件 SHA256。
- 对照仓库快照，确认运行时版本与归档版本一致；不一致的差异单独保存。

### C. 算法验证
- 增加 global DDP denominator 和 per-rank negative count 监控。
- KTO mask 排除 Step Flag，Step Flag 单独评价。
- 测试 reference disable_adapter、no_grad、权重冻结与 KTO 梯度符号。
- 在 run/episode 级独立 holdout 上比较 Phase 1 与 Phase 2 的正样本、负样本和各 fail_kind Flow error。

### D. 真机评测
- 原始 M5、Phase 1、Phase 2 同场景随机交替 A/B/C。
- 重点统计 weigh 提前合爪、pH 对位偏差/未夹住，以及其他任务遗忘。
- 报告成功率的分子/分母、阶段成功率、失败类型、完成时间和人工干预次数。

**当前准确状态：Phase 2 训练完成；算法效果、模型导出与真机收益仍待验证。**


## 7. Phase 2.1 implementation branch added (not yet trained)

A separate branch, phase2.1-teleop-failure-feedback-20261203, now contains the corrected implementation and data pipeline.

- New source review and runbook: docs/PHASE2_1_IMPLEMENTATION.md
- Dedicated F1–F4 teleoperation failure-data design: docs/PHASE2_1_TELEOP_FAILURE_DATA.md
- The old Phase 2 training pool did not include the dedicated nero_*_fail* teleoperation datasets: prepare_posttrain_data.py only enumerated eight ordinary human datasets; rollout negatives came from vla_eval/vla_runs.
- The new converter splits Fk episodes into safe positive prefix Steps and one negative failed Step. It does not fabricate frame-level attribution.
- Model loss separates physical-action KTO suppression from positive Step Flag Flow supervision.
- DDP loss normalization and negative-balanced sampling are implemented with unit tests.

**Status:** code and docs are committed on the feature branch only. Real data inventory/conversion, overlay installation, unit tests, 100-step weight sweep and 1000-step training have not been executed. Phase 2.1 must not be reported as trained or evaluated yet.
