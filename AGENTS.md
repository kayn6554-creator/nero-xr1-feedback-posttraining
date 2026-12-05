# AI 接手规范

任务唯一范围：NERO M5 Feedback-driven Post-training；Piper 混训、M6 及其它研究不在本次范围。原始代码快照是证据，不因文档中的设计意图而推断实际行为。

- 首先读 README、约定、handoff/CURRENT_STATE、docs/AUDIT。然后读实际运行源码与 resolved 配置。以机器实时检查为最终依据，日志仅代表归档时刻。
- 默认只读检查，禁止 kill 在线推理、覆盖 `/data/hep/panhe/xr1`、删除/覆盖现有数据集与 checkpoint；禁止擅自启动训练、部署或驱动真机。每次操作前确认目标工作区、GPU、端口、输出路径。
- 新代码必须位于独立工作区/分支，保留原文件与差异。记录命令、配置、数据版本、checkpoint、结果、失败与未完成项。更新约定和交接状态，不要将推断写成实测。
- M5-P21-Prefix 已完成正式训练。先读 handoff/PHASE2_1_PREFIX_20261203.md 核对训练变体和正式工作区。部署前检查 step1000、合并配置和 6717 接口，记录 102 网页版本和空跑。真机 live 由现场操作者确认。
- 原数据及 npz (allow_pickle=True)、checkpoint (weights_only=False) 只加载可信实验室来源。不要在 GitHub 放权重、数据、原始评测、内网凭据。所有命令中 SSH 地址由操作者填写；不要猜测登录凭据。
- 新 AI 无需重建历史项目：如果缺失资产，执行 docs/OPERATIONS 中的只读补采命令并向用户展示具体缺口。

- 面向第一次接触该项目的人，先读 docs/START_HERE.md，区分已有环境接续与外部复现。使用 tools/preflight.py 只读检查资产；不得把静态检查当训练已验证。
