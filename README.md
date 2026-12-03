# NERO × XR-1 Feedback-driven Post-training

从 M5 Step Flag 全参 checkpoint 出发，用人类示范锚点与真机 rollout 反馈开展两阶段 VLA 后训练；部署对象始终是 NERO 单臂。本工程是训练代码、数据准备逻辑和实验记录的可追溯交接项目。

## 当前状态（2026-12-03 更新）

- Phase 1：训练日志确认 1900/1900 optimizer steps 完成；Phase 2 的成功运行已从 Phase 1 merged checkpoint 路径加载模型。
- Phase 2：**训练已完成 1000/1000 optimizer steps**，4×RTX 4090，约 1 小时 11 分钟。
- Phase 2 checkpoint：epoch0-step500.ckpt、epoch0-step1000.ckpt；last.ckpt 指向 step1000；训练目录约 21 GB。
- 数据：705 JSON，训练日志确认 125,783 finite-epoch anchors；负样本 52 个原始 chunks，重复采样后约 4,940 anchors。
- **训练完成不等于算法有效。** 当前尚无 Phase 1/Phase 2 holdout 对照、部署合并验收或真机 A/B 成功率结果。
- metrics.csv 每 50 steps 记录一次；train/loss_kto 的 17/20 个零值是 rank-local 记录，不能当作全局 KTO 关闭。DDP 全局归一化仍需审查。
- 服务器训练工作区是 dirty tree；基线 commit SHA 不能单独唯一确定实际训练源码。

## Phase 2 复盘入口

1. [Phase 2 算法复盘](docs/PHASE2_ALGORITHM_REVIEW.md)：损失公式、梯度方向、与标准 KTO 的区别、能力边界。
2. [Phase 2 训练结果](docs/PHASE2_TRAINING_ANALYSIS.md)：1000 步实际训练配置、metrics 分析、checkpoint 证据。
3. [Phase 2 实现审计](docs/PHASE2_IMPLEMENTATION_AUDIT.md)：DDP 归一化、Step Flag mask、失败归因、参考分支和测试缺口。
4. [效果验证协议](docs/PHASE2_EVALUATION_PROTOCOL.md)：离线 holdout 与真机 A/B。
5. [下一阶段研究路线](docs/NEXT_RESEARCH_DIRECTIONS.md)：Phase 2.1、Failure-conditioned Feedback、Counterfactual Positive Actions。
6. [本次训练证据](evidence/phase2-20261201/)：metrics、resolved config 摘要、训练日志摘录、checkpoint 清单和代码来源说明。

## 第一次接触项目？

先读 [新手入门：到底后训练了什么、如何从零复现](docs/START_HERE.md)。已有实验环境优先接手当前状态，而不是重新训练。

## 新 AI 接手顺序

1. [AGENTS.md](AGENTS.md) 和 [约定.md](约定.md)
2. [handoff/CURRENT_STATE.md](handoff/CURRENT_STATE.md)：当前状态、证据、风险和下一步
3. [docs/OPERATIONS.md](docs/OPERATIONS.md)：环境、训练、导出和部署命令
4. [docs/DATA_AND_ALGORITHM.md](docs/DATA_AND_ALGORITHM.md)：真实数据与实现
5. [docs/AUDIT.md](docs/AUDIT.md)：验收门槛和未验证风险
6. [Phase 2 专项复盘](docs/PHASE2_ALGORITHM_REVIEW.md) 及其关联文档
7. 阅读 xr1-posttrain/ 原始快照、patches/ 差异、results/ 日志证据与 evidence/ 指标

## 目录

|目录|内容|
|---|---|
|data-preparation/|实际数据转换脚本与检查脚本|
|xr1-posttrain/|训练源码快照（含配置、启动脚本、导出脚本及 .bak）|
|inference-reference/|原推理工作区选定源码，仅供参考|
|patches/|相对于服务器 .bak 的统一 diff|
|model-metadata/|原 M5 config.yaml|
|evidence/|资产清单、统计、环境、源码校验与本次 Phase 2 训练证据|
|results/|Phase 1/2 CSV、resolved YAML、日志关键行|
|tools/|离线只读校验脚本|

## 边界

仓库不包含模型权重、原始录像/JPG、真实轨迹 JSON、完整训练日志或 venv。需使用实验室现有数据与机器。Phase 2 checkpoint 仍保存在训练服务器，当前 evidence 仅含文件清单，不含权重二进制。服务器实际训练工作区有未提交改动，完整 git diff 尚未归档；在补齐关键文件哈希/diff 前，不能声称仅凭仓库 commit 就能完全复现该次训练。不要将凭证或原始数据提交 GitHub。


## Phase 2.1 implementation branch (in progress)

A separate branch now contains the corrected Phase 2.1 implementation and the dedicated four-step teleoperation failure-data pipeline. It is not merged into main yet.

- [Phase 2.1 implementation/runbook](docs/PHASE2_1_IMPLEMENTATION.md)
- [Four-step teleoperation failure data design](docs/PHASE2_1_TELEOP_FAILURE_DATA.md)
- [Read-only teleop failure inventory](data-preparation/inspect_teleop_fail_data.py)
- [Step-aware teleop failure converter](data-preparation/prepare_teleop_fail_data.py)
- [Phase 2.1 source and tests](xr1-posttrain/)

The new converter keeps completed steps before Fk as positive chunks and marks only the failed Step k as negative. Phase 2.1 excludes Step Flag dimension 8 from negative suppression and gives it a separate positive Flow loss. The sampler supplies one negative anchor per 4-GPU global microbatch.

**Not yet run:** real-data inventory/conversion, overlay installation on 113, unit tests in the Atlas/4090 environment, smoke sweep, or formal training. Do not describe Phase 2.1 as trained until those steps complete.
