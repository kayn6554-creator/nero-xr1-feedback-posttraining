# NERO × XR-1 Feedback-driven Post-training

从 M5 Step Flag 全参 checkpoint 出发，用人类示范锚点与真机 rollout 反馈开展两阶段 VLA 后训练；部署对象始终是 NERO 单臂。本工程是 2026-12-01 14:24（UTC+8）实际服务器源码的可追溯交接快照，不是重新编写的训练实现。

## 当前状态（以归档为准）
- Phase 1 **完成 1900/1900 优化器步**，日志明确记录 Trainer.fit stopped: max_steps=1900 reached；实际模型是否成功保存并可合并仍待查。
- Phase 2 已有启动尝试，因 `/data/hep/panhe/models/m5-posttrain-phase1/merged.ckpt` 不存在而失败；没有证据证明 Phase 2 已训练。
- 先检查 Phase 1 checkpoint → 导出 → 键与数值校验 → 单独端口 6714 部署 → 真机对照 → 决定 Phase 2。不要重跑 Phase 1 或改动在线推理目录。

## 第一次接触项目？
先读 [新手入门：到底后训练了什么、如何从零复现](docs/START_HERE.md)。已有实验环境优先接手当前状态，而不是重跑。新增 `tools/preflight.py` 用于只读检查实际训练配置、数据和媒体路径；静态通过不代替 GPU smoke。

## 新 AI 接手顺序
1. [AGENTS.md](AGENTS.md) 和 [约定.md](约定.md)
2. [handoff/CURRENT_STATE.md](handoff/CURRENT_STATE.md)（现状、阻塞、精确下一步）
3. [docs/OPERATIONS.md](docs/OPERATIONS.md)（102/113、环境、重建、训练、导出和部署命令）
4. [docs/DATA_AND_ALGORITHM.md](docs/DATA_AND_ALGORITHM.md)（真实数据和实现）
5. [docs/AUDIT.md](docs/AUDIT.md)（未验证风险和验收门槛）
6. 阅读 `xr1-posttrain/` 原始快照、`patches/` 四份 .bak 差异、`results/` 实际日志证据及 metrics。

## 目录
|目录|内容|
|---|---|
|data-preparation/|102 实际数据转换脚本与检查脚本|
|xr1-posttrain/|113 训练源码快照（含配置、启动脚本、导出脚本及 .bak）|
|inference-reference/|原推理工作区选定源码，**仅参考，不覆盖在线环境**|
|patches/|相对于服务器 .bak 的四份统一 diff；不是对上游全量差异|
|model-metadata/|原 M5 config.yaml|
|evidence/|资产清单、统计、环境、源码校验|
|results/|Phase 1 CSV、两阶段 resolved YAML、日志关键行|
|tools/|离线只读校验脚本|

## 边界
不包含权重、原始评测 JSONL、录像/JPG、真实轨迹 JSON、完整日志或 venv。需使用实验室现有数据与机器。仅保留训练所需代码快照和有用历史配置；部分无关文档/manifest 已排除。源码未修改，新增文档和检查工具是交接辅助，未在真机运行。来源权利和公开许可尚未确认，建议先创建私有仓库，审查许可和内部路径后再公开。不要将凭证或原始数据提交 GitHub。
