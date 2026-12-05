# M5-P21-Prefix 模型说明与实机交接

2026-12-03 的 113 正式训练日志显示 **1000/1000 步、1 小时 14 分 57 秒、`max_steps=1000 reached`**。截至 2026-12-05 已有训练完成证据，step1000 文件、合并导出、6717 握手、102 空跑和真机效果分别核验。

## 用一句话介绍这个模型

M5-P21-Prefix 是从 **M5 Phase 1 合并权重**开始的 NERO 单臂后训练模型。它从遥操作失败记录中再利用已经完成的步骤。例如一次称重在第 3 步放置失败，`prefix` 只把这条轨迹第 1 步抓取、第 2 步搬运中满足切分规则的片段作为正例，动作块在失败阶段前截断。第 3 步的失败动作留给单独的实验。

| 常见问题 | 这个模型的做法 |
| --- | --- |
| 输入和输出 | 前置与腕部 RGB、当前七关节和夹爪状态、带当前步骤的任务文本。每次推理生成 30 个时间点的动作块，每步包含七个绝对关节目标和一个绝对夹爪目标 |
| Step Flag | 与动作一起预测是否到达阶段边界。服务把 Flag 当辅助信息单独返回，机器人控制动作仍是 30×8。现场通过“本步完成”确认后进入下一步 |
| 学了哪些数据 | 保留原有成功人类示范、模型 rollout 正例与负例。新增 1,768 个遥操作正向前缀窗口。原 Phase 2 的 52 个独立负窗口来自模型 rollout |
| 更新了哪些参数 | 在 Qwen3-VL 和 Flow Matching DiT 上训练 LoRA，约 2,418 万可训练参数，占 55.26 亿总参数约 0.44%。冻结的 Phase 1 基座作为负反馈参考 |
| 负反馈作用在哪 | 用旧 rollout 失败动作作 reference-relative Flow 目标，损失权重 0.2、beta 2.0，按 DDP 全局 microbatch 聚合，只使用七关节和夹爪通道。Step Flag 仍在正向监督里 |
| 预期收益与验证 | 让策略多看到做对的抓取、搬运等片段。容器口对准、插入深度、碰撞与成功率需要固定留出集和真机对照。训练 loss 不能替代这些指标 |

`prefix-negative` 会额外纳入单独筛选的遥操作失败段。分支内还有固定负样本比例的 overlay 试验。当前 1,000 步日志属于 `prefix` 的独立启动包。Piper + NERO EE-SB step18000 属于混训，M6 RGB-D 属于感知扩展，两条线的权重和数据配置各自独立。

## 数据与版本

| 项目 | 已确认结果 |
| --- | --- |
| 102 源归档 | `/data/panhe/nero_failure_archive/20261203-145722`，793 条、93,957 帧 |
| 从 102 传到 113 | 1,040,249,238 字节，rsync 校验通过 |
| 本轮剔除的数据 | 三个历史 `v1` 集合共 100 条。原 M5 配置已引用其中的成功前缀。含 390 条的 `nero_weigh_fail_nero_button` 集合暂扣，等待复核采集目的 |
| 113 导出 | 298 条 episode 完成划分，2,212 个窗口，5 行待复核 |
| 新增训练样本 | 1,768 个正向 `prefix` JSON 窗口，每个重复 3 次，共 5,304 个采样锚点 |
| 留出窗口 | 444 个，由导出总窗口数减训练窗口数得出 |
| 实际训练池 | 2,473 个 JSON，131,087 个有限 epoch 采样锚点 |

导出按 episode 划分。F3 窗口只使用 Step 1–2 的动作，最晚在 Step 3 第一帧之前结束。这次保留了既有成功示范和模型 rollout 正负样本，新增数据只使用遥操作成功前缀。新增遥操作失败窗口属于后续 `prefix-negative` 对照。水温、风速、称重的原始归档分布见 [102 归档交接](https://github.com/kayn6554-creator/nero-xr1-experiments/blob/d6840b407f03012b58d27506af0a9ae3f255c55b/docs/AI-HANDOFF-2026-12-03-NERO-FAILURE-DATA.md)。

113 使用的 [独立启动包源码](../experiments/phase21-prefix/) 来自 `nero-m5-phase21.zip`，ZIP 的 SHA256 为 `fb11702966f7e2aa1492f8b92b7224297ac9a6d96d791e0e760ce4d905b953b3`。脚本在独立工作区复制并补丁化当前 XR-1 训练源码。补丁基于历史仓库提交 `3c32fd4` 的 `xr1.py`。实机工作区内生成的 `source.sha256` 记录启动时的关键文件哈希。

| 方案 | 本次实机 prefix 启动包 | 分支内固定负样本采样方案 |
| --- | --- | --- |
| 数据 | 旧 rollout 正负池加新成功前缀 | 支持加入成功前缀与失败阶段 |
| 采样 | 沿用原 JsonDataset / DataModule，通过 `sample_repeat` 增加前缀锚点 | 每个全局 microbatch 固定分配负锚点 |
| Flow 负反馈 | 跨 rank 归一化，mask 限定为维度 0–7，权重 0.2、beta 2.0 | 固定负例比例，另有负样本 Step Flag 正向损失与权重扫描 |
| 运行证据 | 双卡 2/2 并存盘，正式训练 1000/1000 | 本交接尚无实机日志 |

## 113 双卡实机验证

| 项目 | 已确认结果 |
| --- | --- |
| 加载器 | 实际 113 XR-1 loader 读取并 collate 了 3 个真实 JSON 样本 |
| 数据工具环境 | 独立的 Python 3.11.18、PyArrow 26.0.1、NumPy 2.4.6 |
| 初始化 | Phase 1 merged checkpoint，两 rank 均报告 `All keys matched successfully` |
| 算力 | GPU 4、5，2 × RTX 4090，DDP/NCCL，BF16 AMP |
| 模型 | 5,526,361,600 参数，24,182,784 个可训练参数 |
| 配置 | 每卡 batch 4，梯度累积 1，2 optimizer steps |
| 训练与存盘 | `max_steps=2 reached`，进度输出用时 01:07，末尾 train/loss=1.410，`last.ckpt -> epoch0-step2.ckpt` |

工作区为 `/data/hep/panhe/phase21/prefix-smoke-20261203-154630-1395564`，checkpoint 位于其 `out/project_xr1-4090-posttrain/phase21/` 下。两步日志确认了训练链路；其中没有提供全局负样本非零计数。正式日志需要核对 `kto_negative_count`、`kto_active_ranks` 和加权贡献，再评估不同负样本分布下的行为。两步损失不作为效果指标。

## 四卡正式训练

- 正式工作区 `/data/hep/panhe/phase21/prefix`，tmux 启动指引使用 `nero-phase21-prefix`。与前面的双卡 smoke 工作区独立。
- 计划参数为四张 4090、BF16 DDP、每卡 batch 4、梯度累积 4、名义全局 batch 64、每 500 步保存。提供的训练尾日志支持 1,000 步结束和末尾显示 `train/loss=1.490`。具体 GPU 编号以正式启动日志为准。
- 正式输出目录为 `out/project_xr1-4090-posttrain/phase21/`。部署前从该目录核对 `last.ckpt`、实存 step1000 权重和本次 `config.py`。当前记录中还没有 step1000 文件清单、哈希或 KTO CSV。

## 接手与部署

| 你要做什么 | 从哪里开始 |
| --- | --- |
| 理解正式训练代码 | [独立启动包](../experiments/phase21-prefix/) 的 `prepare.py`、`configure_113.py`、`run_113.sh` 和 `flow_feedback.py` |
| 在 113 恢复推理 | [6717 部署手册](../docs/OPERATIONS.md#phase-21-prefix-部署到-6717)，确认合并权重与服务进程命令 |
| 在 102 核对网页版本和预设 | [采集台交接](https://github.com/kayn6554-creator/nero-xr1-experiments/blob/main/docs/AI-HANDOFF-2026-12-05-M5-P21-PREFIX.md)，检查 8767 运行源码哈希、有效预设和 6717 握手 |
| 判断模型有没有变好 | 核对运行配置和训练统计，再用相同场景和任务对照 M5、旧 Phase 2 与 M5-P21-Prefix。分别记录抓取、转移定位、任务执行和复位成败 |

## 项目一致性审阅

- 本仓库 `experiments/phase21-prefix/` 是已运行方案的源码。已经合并的 `xr1-posttrain/` 含另一个固定负样本采样 overlay。部署优先使用 113 正式工作区内复制好、且参与本次训练的 exporter；重建时使用 [独立包的基线](https://github.com/kayn6554-creator/nero-xr1-feedback-posttraining/tree/3c32fd4e3ac7487bcb04e51b4a9605f877f17eb9) 和真实 113 已有 Dataset/环境。
- 旧的 `evidence/snapshot-sha256.txt` 保留为历史清单。当前检出对照该清单有 4 个历史 Dataset 文件缺失、4 个已有文件哈希不同。不同文件包括另一个 overlay 所修改的 3 个文件，以及历史基线就已不同的 `plan_json_epochs.py`。以 `python3 tools/verify_snapshot.py` 查看清单差异；正式运行的关键文件以 113 正式工作区的 `source.sha256` 为准。
- 训练日志、文件落盘、WebSocket 兼容、网页预设和真机任务结果各自有独立证据。6717 若响应了与 M5 一样的协议，仍需核对监听进程的 `--model-dir`，才能确定加载的是本次 step1000。
