#!/usr/bin/env bash
set -euo pipefail

XR1_ROOT="${XR1_ROOT:-/data/hep/panhe/xr1_posttrain}"
GPU_IDS="${CUDA_VISIBLE_DEVICES:-0,3,4,5}"
PYTHON="${PYTHON:-$XR1_ROOT/.venv/bin/python}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/data/hep/panhe/output}"
PORT_BASE="${PORT_BASE:-29621}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cd "$XR1_ROOT"
[[ -x "$PYTHON" ]] || { echo "Missing Python: $PYTHON" >&2; exit 2; }
XR1_ROOT="$XR1_ROOT" OUTPUT_ROOT="$OUTPUT_ROOT" CUDA_VISIBLE_DEVICES="$GPU_IDS" bash "$SCRIPT_DIR/phase21_preflight.sh"

for spec in "0.05:w005" "0.10:w010" "0.20:w020"; do
  weight="${spec%%:*}"
  tag="${spec##*:}"
  port=$((PORT_BASE + 10#${tag#w}))
  exp="m5-phase21-smoke-${tag}"
  run_dir="$OUTPUT_ROOT/project_xr1-4090-posttrain-phase21-smoke/$exp"
  [[ ! -e "$run_dir" ]] || { echo "Refusing to reuse existing run directory: $run_dir" >&2; exit 2; }
  echo "===== Phase 2.1 smoke: kto_weight=$weight exp=$exp port=$port ====="
  CUDA_VISIBLE_DEVICES="$GPU_IDS" \
  XR1_DISABLE_CHECKPOINTS=1 \
  "$PYTHON" -m torch.distributed.run \
    --nnodes=1 --node_rank=0 --nproc_per_node=4 \
    --master_addr=localhost --master_port="$port" \
    tools/train.py \
    data=posttrain_m5_phase21 \
    model=posttrain_m5_phase21_lora \
    trainer=ddp_4090_bf16 \
    trainer.max_steps=100 \
    trainer.save_interval=100 \
    trainer.scheduler.params.num_warmup_steps=10 \
    trainer.project=xr1-4090-posttrain-phase21-smoke \
    trainer.exp_name="$exp" \
    trainer.default_root_dir="$OUTPUT_ROOT" \
    model.params.model.kto_weight="$weight"
done

echo "All three 100-step smoke runs finished. No checkpoints were written."
echo "Compare train/loss_kto, train/loss_stepflag, train/loss_mse, train/loss_freq,"
echo "and total loss in $OUTPUT_ROOT. This is a stability/scale probe, not a success-rate evaluation."
