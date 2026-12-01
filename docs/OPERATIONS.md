# 操作手册（命令由用户在对应机器执行）

## 机器与环境
102 用户 panhe，数据位于 /data/panhe，转换脚本 /home/panhe/prepare_posttrain_data.py。113 用户 hep，独立工作区 /data/hep/panhe/xr1_posttrain，原推理目录 /data/hep/panhe/xr1；GPU 8×4090，训练曾使用 0,3,4,5；venv `/data/hep/panhe/xr1_posttrain/.venv/bin/python` Python3.11.18 torch2.9.0 lightning2.5.3 peft0.17.1 transformers4.57.1；详见 evidence/python_environment.txt。不要在运行目录安装或升级包；真实 SSH 地址由操作者提供。

## 首次复现数据（只有确需重建时）
在 102 检查 `/data/panhe/lerobot_data /data/panhe/vla_runs /data/panhe/vla_eval`。使用现有 evo-rl 环境检查 numpy/pyarrow，选择新输出路径（复制脚本并改 OUT_DIR、TARGET_ON_113），不要删除当前数据。原脚本检测已存在输出目录后跳过；不是 resume。执行实际转换脚本：
```bash
cd /home/panhe
# 仅当目标目录不存在、且使用可信本地数据
python3 -c 'import numpy, pyarrow.parquet'
python3 prepare_posttrain_data.py
```
如果 python3 依赖缺失，用实际 evo-rl 解释器。使用 rsync/scp 将整个生成目录（data 和 media）复制到 113 目标；绝对路径必须一致，避免多套一层。示例（SSH113 替换成真实 SSH host）：
```bash
rsync -av --dry-run /data/panhe/xr1_posttrain_202611/ hep@SSH113:/data/hep/panhe/datasets/xr1_posttrain_202611/
# 核实目标和 dry-run 后，才执行相同命令去掉 --dry-run
```
核对 evidence/dataset-stats.json；确认媒体可读且 schema 与真实源码一致。不重复生成现有数据。

## 113 只读检查（当前首要）
```bash
cd /data/hep/panhe/xr1_posttrain
D=/data/hep/panhe/output/project_xr1-4090-posttrain/m5-posttrain-phase1
BASE=/data/hep/panhe/models/m5-stepflag
ls -lah "$D" "$BASE"
find "$D" -maxdepth 2 \( -type f -o -type l \) -name '*.ckpt' -printf '%p | %s bytes | %l\n'
readlink -f "$D/last.ckpt"
ls -lh "$D/config.py" "$D/config.yaml" "$BASE/config.py" "$BASE/config.yaml"
df -h /data/hep/panhe
free -h
nvidia-smi
ps -u "$(id -un)" -o pid,ppid,etime,args | grep -E '[t]ools/train.py|[s]erve_fast.py|[t]orch.distributed.run'
```
确认 last.ckpt 可读、actual global_step（torch.load 完整可信 checkpoint 需大量 RAM，确认资源后执行）：
```bash
.venv/bin/python - "$D/last.ckpt" <<'PY'
import sys,torch
c=torch.load(sys.argv[1],map_location='cpu',weights_only=False,mmap=True)
print('global_step=',c.get('global_step'),'epoch=',c.get('epoch'),'keys=',list(c))
PY
```
若 mmap 不支持该格式，先确认内存后再去掉 mmap。仅加载可信模型。

## Phase1 导出（检查通过后执行）
原脚本使用 config.py，不是 YAML；本包只归档 resolved YAML，真实机器 inventory 表明基座 config.py 存在，训练 config.py 由 cfg_utils 写出，仍需核实。目标必须不存在或经用户确认采用新目录，避免覆盖。
```bash
cd /data/hep/panhe/xr1_posttrain
D=/data/hep/panhe/output/project_xr1-4090-posttrain/m5-posttrain-phase1
BASE=/data/hep/panhe/models/m5-stepflag
OUT=/data/hep/panhe/models/m5-posttrain-phase1
if [ -f "$D/last.ckpt" ] && [ -f "$D/config.py" ] && [ -f "$BASE/config.py" ] && [ -f "$BASE/epoch3-step4026.ckpt/checkpoint/mp_rank_00_model_states.pt" ] && [ ! -e "$OUT" ]; then
  PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/export_merged_ckpt.py --train-dir "$D" --ckpt last.ckpt --out-dir "$OUT" --base-model-dir "$BASE"
else
  echo 'BLOCKED: 检查 checkpoint/config/目标目录'
fi
```
CPU 合并避免抢占在线 GPU；RAM 开销与 BF16 merge 兼容性需确认。成功证据：键名一致日志和真实 merged.ckpt/checkpoint/mp_rank_00_model_states.pt。仍需数值验证。

## 部署 6714（先 dry，用户批准后）
使用现有推理目录，不复制训练代码进去。先检查 GPU 空闲、端口 `ss -ltnp | grep ':6714'`、原 M5 6713 状态。示例仅当 GPU0 可用（否则替换实测空卡）：
```bash
cd /data/hep/panhe/xr1
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/panhe/serve_fast.py \
  --model-dir /data/hep/panhe/models/m5-posttrain-phase1 \
  --checkpoint merged.ckpt --device cuda:0 --port 6714 \
  --processor /data/hep/panhe/Qwen3-VL-4B-Instruct
```
先检查原推理 venv；保持已有服务不变。serve_fast 有 Conv3d 对照测试。独立验证端口、metadata、8维动作和 step_flag、dry 结果。102 客户端/网页入口未归档，使用现存客户端先查 --help，不猜参数或直接 live。

## 训练配置（历史复现 / 下一阶段）
Phase1 已完成，不重复执行。run_phase1.sh 1900 steps，run_phase2_kto.sh 1000 steps，均硬编码0,3,4,5 和 master port29500。DDP+AdamW，batch4/卡、accumulate4 → 名义有效batch64，实际 collate 可能丢样本；repeat4 是每样本 flow noise 重复，不是独立 batch。max_lr1e-5，warmup100，min1e-6，bf16，CSVLogger，每500步存，XR1_SAVE_TOP_K=-1。训练输出由 cfg_utils 拼接。检查端口29500、GPU、输出目录、ckpt 和实际 venv；复跑须改 exp_name 并保留原日志。

Phase2 在 Phase1 合并权重已验证、真机评估后才考虑执行 `bash run_phase2_kto.sh`。先用独立 exp_name 的小步 smoke（修改启动脚本副本），审计 docs/AUDIT 的参考与负样本逻辑。既有 Phase2 失败配置目录不是训练结果。恢复训练时检查 trainer.ckpt_path、config 结构及 optimizer/scheduler 完整性；归档未验证 resume，先 smoke。

## 补采清单（只读）
- Phase1 checkpoint 真实列表、global_step、合并成功日志、导出后目录：`find "$OUT" -maxdepth 3 -type f -printf '%p | %s bytes\n'`。
- 113 当前两个 config.py（原 M5 与 Phase1），仅在无敏感信息时归档，不上传权重。
- 102 实际客户端、nero_steps.py、任务预设和网页调用配置（只收集脚本、去除凭证）；用于准确复现 dry/live。原始评测和轨迹留私有审查。
