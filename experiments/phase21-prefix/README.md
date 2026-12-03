# NERO M5 Phase 2.1｜按失败阶段使用遥操作反馈

## 数据与对照

102 的归档批次是 `/data/panhe/nero_failure_archive/20261203-145722`，含 793 条、93,957 帧。旧 Phase 2 直接使用的负例是 52 个模型 rollout chunks。原 M5 配置曾引用三个历史 `v1` 集合的成功前缀。本实验把这三个历史集合留在原 M5 的训练历史里，并从新增训练池与留出集排除它们。另排除 390 条的 `nero_weigh_fail_nero_button` 集合，等待核实其采集目的。剔除这两部分后有 303 条候选（F1 95、F2 90、F3 65、F4 53），其中 3 条待复核。实际可用数量以新导出报告为准。

| 训练变体 | 人类成功轨迹、旧 rollout 正/负样本 | 新的成功前缀 | 新的遥操作负段 |
| --- | --- | --- | --- |
| `rollout` | 保留 | — | — |
| `prefix` | 保留 | 加入 | — |
| `prefix-negative` | 保留 | 加入 | 加入已审阅的负段，或显式选择较低权重的阶段标签实验 |

三组使用同一 Phase 1 merged checkpoint、同一套已冻结的 M5 归一化统计、相同 LoRA 拓扑和修正后的 Flow 损失。比较 `rollout` 和 `prefix` 可看新前缀的贡献，比较 `prefix` 和 `prefix-negative` 可看新增遥操作负段的贡献。用相同 GPU 数、batch、梯度累积、训练步数和留出集做正式对照。

对于 F3，正例从 Step 1 或 Step 2 取观测，动作目标最晚在 Step 3 的第一帧前结束。允许正窗口跨过 Step 1→2，利用这条可信的成功边界。F1 没有成功前缀，F2 保留 Step 1，F4 保留 Step 1–3。阶段推进由操作者打标。若回看发现失败提前发生在所谓的成功前缀，应暂扣整条轨迹并修正归档标签。

默认只根据证据导出成功前缀。负例可额外提供人工复核的区间，或通过 `--weak-stage-negatives` 导出弱负段。后者在已标失败阶段内最多取 3 个短窗口，每个最多 12 帧，权重 0.35。这个权重用于负例的相对加权，单一权重在同权重 microbatch 中会约掉，因此也用窗口上限和采样次数限制数量。审阅区间权重 0.75，旧 rollout 权重由其原 JSON 决定。近似 20% 的留出按任务×失败阶段划分，组内少于 5 条时保留在训练。一次原始 episode 的所有窗口使用同一划分。以任务、步骤、状态、动作为摘要检查完全重复的轨迹。每个任务×失败阶段的训练集最多用 45 条。报告保留被跳过的条目、真实窗口数、episode 划分和证据类型。

Flow 反馈仅在物理动作维度 0–7 上比较 policy/reference 的 masked Flow MSE。第 9 维 Step Flag 继续接受正向监督。相同的噪声、时间步、动作和条件进入两条分支。使用关闭两路 LoRA 的 Phase 1 基座作为固定 reference。负反馈每个 microbatch 做跨 rank 加权归一化，再由 Lightning 做梯度累积。日志包括全局负例数、有效 rank 数、全局权重、policy/reference 平均误差差值和加权损失。对整个梯度累积窗口归一化属于另一个目标。

## 1. 从 Windows 放置代码包

在能登录 102 和 113 的 Windows 终端，进入下载目录。输入你平常实际使用的 SSH 主机地址或别名。以下命令以 Windows OpenSSH 可直接连通两台机器为前提。

```powershell
$Collector = Read-Host '输入 102 的 SSH 登录目标，例如 panhe@你的102地址'
$Trainer = Read-Host '输入 113 的 SSH 登录目标，例如 hep@你的113地址'
scp .\nero-m5-phase21.zip "${Collector}:~/nero-m5-phase21.zip"
scp .\nero-m5-phase21.zip "${Trainer}:~/nero-m5-phase21.zip"
ssh $Collector
```

## 2. 在 102 推送归档

```bash
unzip -n ~/nero-m5-phase21.zip -d ~
NERO_ARCHIVE=/data/panhe/nero_failure_archive/20261203-145722
NERO_TARGET=/data/hep/panhe/datasets/nero_failure_raw_20261203-145722
read -r -p '113 的 SSH 登录目标（user@host）: ' NERO_113
bash ~/nero-m5-phase21/transfer_102_to_113.sh "$NERO_ARCHIVE" "$NERO_113" "$NERO_TARGET"
```

传输选择实验所需的双路 RGB、数据 Parquet、元数据和标签。支持断点重传，完成后用 rsync 校验和核对。数据盘上的完整原归档在 102 保留。如果 102 直连 113 的 SSH 不通，可通过能连两台的跳板用相同脚本发起 SSH，或者通过 Windows/WSL 用 SSH 分两段中转。保持归档内各目录相对位置和 `episodes.csv` 原样即可。脚本的校验覆盖本次传输的文件。

## 3. 在 113 核验并导出

用另一个终端登录 113。这里沿用原 Phase 2 训练解释器。数据转换需要 PyArrow 与 ffmpeg/ffprobe，缺少 PyArrow 时可把 `DATA_PY` 指向已有 PyArrow 的独立解释器。训练环境沿用现有依赖组合。

```bash
unzip -n ~/nero-m5-phase21.zip -d ~
P21="$HOME/nero-m5-phase21"
export XR1_SRC=/data/hep/panhe/xr1_posttrain
DATA_PY="$XR1_SRC/.venv/bin/python"
RAW=/data/hep/panhe/datasets/nero_failure_raw_20261203-145722
EXPORT=/data/hep/panhe/datasets/nero_failure_xr1_phase21_prefix_20261203
BASE=/data/hep/panhe/datasets/xr1_posttrain_202611/data
JOBS=/data/hep/panhe/phase21
"$DATA_PY" -c 'import pyarrow; print(pyarrow.__version__)'
command -v ffmpeg ffprobe
"$DATA_PY" "$P21/prepare.py" --archive "$RAW" --audit-only > "$HOME/nero-phase21-audit.json"
"$DATA_PY" "$P21/prepare.py" --archive "$RAW" --output "$EXPORT"
```

核对导出结果：

```bash
"$DATA_PY" - "$EXPORT/report.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
print({k: r[k] for k in ("eligible_episodes", "assigned_episodes", "video")})
for group, count in r["windows_by_group"].items():
    print(group, count)
for row in r["rejected"]:
    print(row)
PY
```

做 `prefix-negative` 时用独立导出路径。人工审核 CSV 的坐标是原始 episode 的 0 起始帧编号，结尾为开区间。每条最多填一个经过审阅的连续区间，至少 8 帧，完全位于该 episode 的失败阶段。表头：

```csv
dataset,episode_index,start_frame,end_frame_exclusive,note
```

```bash
NEG_EXPORT=/data/hep/panhe/datasets/nero_failure_xr1_phase21_reviewed_20261203
"$DATA_PY" "$P21/prepare.py" --archive "$RAW" --output "$NEG_EXPORT" \
  --reviewed-intervals "$HOME/nero-reviewed-intervals.csv"
```

若还没有逐帧复核，可以用下面的独立路径尝试阶段级弱监督。它对失败阶段取短窗，无法定位实际首次偏离。

```bash
NEG_EXPORT=/data/hep/panhe/datasets/nero_failure_xr1_phase21_weak_20261203
"$DATA_PY" "$P21/prepare.py" --archive "$RAW" --output "$NEG_EXPORT" --weak-stage-negatives
```

导出会核对真实 Parquet 的关节顺序、帧与步骤连续性、视频时间偏移、双视角完整性和视频实际解码帧数，仅提取训练 anchor 用到的双视角 JPG。保留文件后 `report.json` 最后写入，训练入口以它判定导出完成。导出内绝对 JPG 路径对应本次 113 的输出目录。

## 4. 在 113 预检和启动

创建新的独立工作区，并以正式部署机上的实际 Phase 2 源码与解释器做真实数据加载和 collate 预检：

```bash
bash "$P21/run_113.sh" "$JOBS/prefix-smoke" prepare \
  --variant prefix --base-data "$BASE" --teleop "$EXPORT" --batch-size 4
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv
```

如果 113 的实际 `xr1.py` 与仓库快照存在上下文差异，`git apply --check` 会停止。检查差异及该工作区的 `loader-preflight.log`。训练引用默认文件为 `/data/hep/panhe/models/m5-posttrain-phase1/merged.ckpt/checkpoint/mp_rank_00_model_states.pt`。如果实机已移到别处，先将 `XR1_PHASE1_CKPT` 设为实际模型权重文件再执行 prepare。工作区记录关键文件 SHA256，后续启动时核对。

确认分配到 113 的 GPU 后，先运行两步 smoke，检查 checkpoint load、DDP、各 loss 和写盘：

```bash
read -r -p '输入已分配给本实验的 GPU 编号（逗号分隔）: ' NERO_GPUS
export CUDA_VISIBLE_DEVICES="$NERO_GPUS"
XR1_STEPS=2 XR1_ACCUMULATE=1 XR1_SAVE_INTERVAL=2 \
  bash "$P21/run_113.sh" "$JOBS/prefix-smoke" train
```

正式运行可在 `tmux` 内执行。前三组使用不同目录与同样的运行设置，一次占用一组已确认的 GPU。

```bash
bash "$P21/run_113.sh" "$JOBS/rollout" prepare \
  --variant rollout --base-data "$BASE" --batch-size 4
bash "$P21/run_113.sh" "$JOBS/prefix" prepare \
  --variant prefix --base-data "$BASE" --teleop "$EXPORT" --batch-size 4
bash "$P21/run_113.sh" "$JOBS/prefix-negative" prepare \
  --variant prefix-negative --base-data "$BASE" --teleop "$NEG_EXPORT" --batch-size 4

bash "$P21/run_113.sh" "$JOBS/rollout" train
bash "$P21/run_113.sh" "$JOBS/prefix" train
bash "$P21/run_113.sh" "$JOBS/prefix-negative" train
```

正式默认 1000 steps、梯度累积 4，每 500 steps 保存。日志在各工作区的 `train-*.log`，训练配置、checkpoints 与 `last.ckpt` 在各工作区的 `out/project_xr1-4090-posttrain/phase21/`。中断后若已有有效的 `last.ckpt`，使用对应工作区和原卡数：

```bash
bash "$P21/run_113.sh" "$JOBS/prefix" resume
```

`heldout/prefix` 和 `heldout/negative` 是该批次逐 episode 的评估清单。评估时各模型使用同一份留出数据。先比较正向 Flow 误差、Step Flag 与失败段相对 reference 的误差，再记录真实任务按阶段的通过率。这个归档涉及称重、水温、风速。pH 的对位失败需用独立 pH 数据评估。

## 来源和验证

- [102 本批归档分布](https://github.com/kayn6554-creator/nero-xr1-experiments/blob/d6840b407f03012b58d27506af0a9ae3f255c55b/docs/AI-HANDOFF-2026-12-03-NERO-FAILURE-DATA.md)
- [Phase 2 训练证据与算法审计](https://github.com/kayn6554-creator/nero-xr1-feedback-posttraining/tree/3c32fd4e3ac7487bcb04e51b4a9605f877f17eb9)
- 源码补丁基于上述后训练仓库提交的 `xr1-posttrain/mibot/models/VLA/xr1.py`。113 运行时在独立目录叠加。
- 本地验证覆盖合成 Parquet + 双路 MP4 的 F3 导出、留出切分、置信区间、负反馈 mask 和四 rank 梯度缩放的代数对照。真正 Gloo 进程通信需在允许本地 socket 的机器上设置 `NERO_RUN_GLOO_TEST=1` 再运行 `python -m unittest discover -s ~/nero-m5-phase21 -v`。归档实拍视频、113 的 CUDA/NCCL、模型权重和真机结果由实机步骤验证。
