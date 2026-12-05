# 新手入门：究竟后训练了什么，怎样复现

**接手最新模型 M5-P21-Prefix 时，先读 [Phase 2.1 模型说明和实机交接](../handoff/PHASE2_1_PREFIX_20261203.md)。** 正式训练已跑完 1,000 步，部署到 6717 的步骤见 [操作手册](OPERATIONS.md#phase-21-prefix-部署到-6717)。本页的资产和命令以 Phase 1 / Phase 2 历史复现为主。

## 1. 先理解实验，不要先跑训练

原始 XR-1 经过 NERO 适配得到 M5（5.5B，Qwen3-VL + Flow Matching DiT），输入自然语言、前置/腕部 RGB 图像和关节/夹爪状态，输出未来 30 个动作时间点。机器人执行七关节和夹爪共八个物理量；额外的第九维 Step Flag 预测阶段边界，不是控制量。后训练不更换模型结构、任务集合或动作归一化；在 M5 上使用两类 LoRA 改变视觉语言条件与动作生成器。参数统计：VLM 11,796,480，DiT 12,386,304，总计 24,182,784 / 5,526,361,600（约0.44%）。所有非 adapter 参数冻结（以实际配置和训练统计为证）。

Phase 1 是带权重的离线模仿学习，不是用奖励在线强化学习。人类示范保持原有能力，真机成功 rollout 增强已经做对的行为，失败轨迹中的已完成阶段保留可用动作（可能截断或过滤）。Phase 2 拟加入失败阶段的偏好 surrogate：让当前模型相对冻结的 Phase1 参考模型降低对失败动作的拟合程度。它不提供正确纠正动作，也不等价于标准 KTO 概率目标。Phase 1 和 Phase 2 已完成训练。Phase 2 曾在初次启动时找不到 merged checkpoint，后续成功运行了 1,000 步。真机提升尚待对照验证。

|来源|独立单位|权重|阶段|
|---|---:|---:|---|
|人类遥操作|429 episode / 130413 帧|1.0|1、2|
|真机全程成功|154 chunks|1.2|1、2|
|真机安全前序|70 chunks|0.8|1、2|
|失败阶段|52 chunks|1.0|2|

Rollout 每 chunk 只用起始观测作训练锚点，repeat=95 是重复采样不是新数据；Phase1 实际 120843 anchors，正 rollout 21280（17.61%）。人类数据的 dwell 策略丢弃冗余静止锚点。数据标签不是严格因果真值；切断边界、失败归因、实际执行索引和 prompt_used 都需审计。

正样本四项监督损失为 0.5*MSE + frequency + 0.5*choice + 0.5*score。每项以样本权重归一化聚合，原本 prefix 难度权重另算；score 监督的是候选动作模仿误差，不是人类奖励。Phase2 增加 0.2*weighted_mean(sigmoid(-2*(MSE_policy-MSE_ref)))，负样本排除四项正样本监督。参考 VLM、DiT 禁用 adapter，no_grad，实际仍对整批额外前向，必须验证固定基座、相同噪声/时间步、梯度符号及跨 rank 行为。细节看 DATA_AND_ALGORITHM.md 和 AUDIT.md。

## 2. 判断你是哪种新手

- 接手实验室已有环境：不要重跑 Phase1；首先读 handoff/CURRENT_STATE.md，核对 113 最新 checkpoint，然后导出、部署、评估。
- 复现相同实验：准备与原实验一致的数据和 M5 权重，使用隔离副本，按下方步骤检查再跑独立 smoke 与新实验名。
- 外部机器/不同机器人：仅凭仓库不能直接训练，必须取得合法基座、Qwen processor/tokenizer、对应数据和动作语义；没有这些资产不能复现实验结果。所有硬编码路径按实际机器修改副本，不能假设不同机器人可复用 M5 统计。

## 3. 必备资产清单

|资产|去哪里找|验证方式|
|---|---|---|
|源代码|本仓库 xr1-posttrain/、data-preparation/|python3 tools/verify_snapshot.py|
|M5 全参|113 实验室 M5 model 目录，epoch3-step4026.ckpt/checkpoint/mp_rank_00_model_states.pt|检查文件存在、原 config.py/config.yaml；可信来源才加载|
|Qwen3-VL-4B-Instruct|113 本地模型/processor 目录|config.json、processor/tokenizer 配置可读，实际 AutoProcessor 本地加载|
|原始数据|102 的 lerobot_data、vla_runs、vla_eval|8个任务、人类 episode、图像和阶段标签|
|转换数据|113 datasets/xr1_posttrain_202611/{data,media}|每个 JSON 的绝对媒体路径可读；705 文件（Phase1 653）是历史基线，不是新数据必然数值|
|训练环境|113 独立工作区 .venv|Python3.11.18、torch2.9.0、CUDA、lightning2.5.3、PEFT0.17.1、transformers4.57.1；evidence/python_environment.txt|

仓库不包含权重、媒体、原始评测和虚拟环境，也不包含所有上游安装资产。获取代码不代表已拥有授权使用的模型与数据。先使用现有训练环境验证；不要在在线推理 venv 中安装或升级。历史 pyproject/uv.lock 同时包含 NPU、DeepSpeed 和 wandb 依赖，不能作为 4090 后训练的无脑安装入口。

## 4. 复现步骤（实验室机器）

1. 在有 Git 权限的电脑 clone 本仓库，执行 `python3 tools/verify_snapshot.py`；该工具检查历史快照清单和当前源码语法。本仓库分支合并后，缺失与哈希差异的具体情况见 [实机交接的一致性审阅](../handoff/PHASE2_1_PREFIX_20261203.md#项目一致性审阅)。Windows 可使用 `py -3 tools/verify_snapshot.py`。将代码传到隔离工作区（不要覆盖在线推理目录）。原 `run_phase*.sh` 硬编码历史工作区，若使用新路径，要修改脚本副本的 cd、解释器、GPU、模型/数据路径和输出名。
2. 102 只在需要重建时复制 `data-preparation/prepare_posttrain_data.py` 到新位置，阅读脚本的 LEROBOT_ROOT/RUNS_DIR/EVAL_DIR/OUT_DIR/TARGET_ON_113。使用 numpy/pyarrow 可用的解释器；选择新输出目录避免现有目录 skip 和误删除。执行脚本并检查每个任务的统计，rsync --dry-run 核对 data 和 media 后再传输。脚本写入的是 113 绝对路径；如果换机需同步改目标根和 YAML 数据 paths。详细命令见 OPERATIONS.md。
3. 113 检查 `.venv/bin/python -V`、`nvidia-smi`、`df -h`、`free -h`，在隔离目录设置 `PYTHONPATH=$PWD`、`XR1_BASE_VLM` 为本地 processor 路径，验证 torch CUDA、peft、transformers、lightning、mmengine、imageio/cv2、liger_kernel。若无 venv，需基于实际 CUDA/驱动选择匹配的 torch/torchvision 并按环境清单重建独立环境；冷启动安装尚未实测，不要保证所有机器一键安装成功。
4. 执行新增只读 `tools/preflight.py`（见下一节）；再在独立训练工作区使用训练解释器实际构造 JsonDataset，检查样本的 images/messages、action/action_mask `(30,60)`、state `(1,60)`、slot 8 flag、sample_weight、is_negative、effective_steps，检查 collate 的 action token 计数。使用真实可信数据，不把示例当成训练数据。
5. 单卡小步 smoke，明确改变输出名、卡号、master port，先用 15 steps（历史 smoke 曾通过，不保证新环境通过）。归档启动脚本设置 CUDA_VISIBLE_DEVICES 0,3,4,5，RESOURCE_GPU=4、WORLD_SIZE=1；真实硬件可用性每次重新查。通过后才扩大 DDP。检查训练日志中的 24.18M 可训参数、无 nonfinite loss、真实有效样本量、CSV 日志和 checkpoint 能读；未通过不要开始正式训练。
6. Phase1 1900 步，DDP AdamW，batch=4/卡、4卡、累积4（名义64），training_repeat=4，bf16，warmup100，max_lr=1e-5，every500 steps。完整训练命令在 run_phase1.sh。复现必须用新 exp_name；已有实验不要重跑。checkpoint 需要核实实际 global_step，完成1900不保证保存1900。
7. 导出使用 `scripts/export_merged_ckpt.py`，依赖训练输出 config.py、原 M5 config.py/config.yaml 和权重。确认目标目录不存在、CPU RAM/磁盘足够，先读取真实 checkpoint，再合并 VLM/DiT、严格检查键、shape、dtype、finite，并用固定输入比较合并前后输出。参见 OPERATIONS.md 的真实路径和命令。仅键一致不是数值一致。Phase2 需要这个 merged.ckpt。
8. 独立推理端口 6714，对照原 M5 6713；GPU 和端口先检查，先 dry 后 live，用户操作机械臂且持急停。记录 task、场景、模型、run id、阶段成败、fail_kind、干预、耗时；相同评估协议，新场景/新 run 不泄漏训练数据。先看 weigh/ph/ircup，再检查其他任务是否遗忘。
9. Phase2 不是自动接着跑：Phase1 merged checkpoint 有效、参考冻结和负样本 loss 审计通过，再执行包含正负样本的 smoke；真实 `run_phase2_kto.sh` 默认1000步、kto_weight=0.2、beta=2。早期缺 checkpoint 的启动失败和后续 1,000 步完成记录见 [Phase 2 训练分析](PHASE2_TRAINING_ANALYSIS.md)。

## 5. 只读 preflight（新增辅助工具，不是历史训练代码）

在 113 使用仓库根目录运行，例如：

```bash
/data/hep/panhe/xr1_posttrain/.venv/bin/python tools/preflight.py \
  --workspace /data/hep/panhe/xr1_posttrain --phase 1
```

Phase2 改为 `--phase 2`；该工具检查实际配置的路径、归一化尺寸、全部 JSON 和媒体路径、step_index、动作/状态形状、样本权重与截断。它不加载模型、不启动 GPU、不解码视频、不修改数据。不保证完整训练成功；进一步 Dataset/collate、GPU smoke、导出及真机检查是必要条件。新工具只在合成 fixture 上测试，未在113实际运行。

## 6. 文档与证据定位

- `data-preparation/prepare_posttrain_data.py`：生成 JSON、因果过滤、repeat。
- `xr1-posttrain/mibot/data/datasets/json_dataset.py`：图像、mask、权重、flag。
- `xr1-posttrain/mibot/models/VLA/xr1.py`：双 LoRA、速度场、四项损失与 KTO。
- `xr1-posttrain/configs/{data,model,trainer}/`：实验可执行配置，历史数据 YAML 不代表本次设置。
- `results/phase1_metrics.csv`：实际训练记录；不是成功率证据。
- `docs/AUDIT.md`：Phase2 之前必须验证的风险；`handoff/CURRENT_STATE.md`：本次真实阻塞。
