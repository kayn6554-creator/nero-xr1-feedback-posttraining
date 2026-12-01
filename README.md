# NERO × XR-1 Feedback-driven Post-training

> 交接状态：2026-12-01 14:24 +08。当前远端先发布项目说明；完整源码快照、训练日志、配置和检查工具尚需从 v1.1 归档上传。请勿把本 README 当成可独立运行的工程。

## 我们到底后训练了什么？

以 NERO M5（XR-1，约 5.5B，Qwen3-VL + Flow Matching DiT）全参 checkpoint 为起点，不更换机器人、基础结构或原 M5 归一化。模型输入前置/腕部 RGB、自然语言和关节夹爪状态，预测 30 步动作：7 个关节、1 个夹爪，加一个非执行的 Step Flag。VLM 和 DiT 均加 r=16、alpha=32 的 LoRA；基础参数冻结。实际可训练参数 24,182,784，约占总参数 0.44%。

|阶段|学习内容|实际状态|
|---|---|---|
|Phase 1：Weighted Flow Matching|人类示范、成功 rollout、安全前序；逐样本权重分别为 1.0、1.2、0.8|1900/1900 步完成，未验证最终 checkpoint 合并和真机提升|
|Phase 2：Flow-KTO surrogate|保留上述监督，加入失败阶段负样本，相对冻结 Phase1 参考模型降低错误动作拟合程度|代码与配置已实现；归档时因缺 Phase1 merged.ckpt 启动失败|

Phase 1 不是在线强化学习；Phase 2 是有界 flow-error 偏好代理损失，不宣称等同标准 KTO 的概率目标。失败标签是弱监督，不是纠正动作。

数据：429 人类 episode（130413 原始帧）；154 个全程成功 chunk、70 个安全前序 chunk、52 个失败 chunk。每个 rollout chunk 只取起始观测作为采样锚点，repeat=95；Phase1 日志记录训练池 120843 anchors，正 rollout 占 17.61%。重复并不是新样本。

## 先做什么？

已有实验环境：不要重跑 Phase1。先核实 checkpoint 的真实 global_step、配置与磁盘内存，合并双 LoRA，比较合并前后固定输入输出；独立端口 dry，再经授权真机评估。之后再决定 Phase2。

从零复现：需要合法的 M5 权重、匹配的 Qwen3-VL processor、真实机器人数据和兼容的 CUDA/Python 环境；仓库不提供原始录像、评测记录、模型权重或虚拟环境。完整工程上传后阅读 docs/START_HERE.md、AGENTS.md、约定.md、handoff/CURRENT_STATE.md、docs/OPERATIONS.md、docs/AUDIT.md。不要覆盖在线推理目录或启动未经验证的训练/真机服务。

## 证据边界

训练步数完成不保证最后 checkpoint 已保存；训练 loss 不等于真机成功率。Phase2 的参考前向实际上处理整批，即使 no_grad 仍有计算及临时显存开销。需核验适配器关闭、冻结参考、负样本 mask、DDP 行为、实际执行轨迹与原始 prompt。完整源码及实验资产发布前请确认许可证和隐私要求。
