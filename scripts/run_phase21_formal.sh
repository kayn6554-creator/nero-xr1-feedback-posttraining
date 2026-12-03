#!/usr/bin/env bash
set -euo pipefail

XR1_ROOT="${XR1_ROOT:-/data/hep/panhe/xr1_posttrain}"
GPU_IDS="${CUDA_VISIBLE_DEVICES:-0,3,4,5}"
PYTHON="${PYTHON:-$XR1_ROOT/.venv/bin/python}"
KTO_WEIGHT="${KTO_WEIGHT:-0.10}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/data/hep/panhe/output}"
EXP_NAME="${EXP_NAME:-m5-posttrain-phase21-kto-w010}"
MASTER_PORT="${MASTER_PORT:-29630}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cd "$XR1_ROOT"
[[ -x "$PYTHON" ]] || { echo "Missing Python: $PYTHON" >&2; exit 2; }
XR1_ROOT="$XR1_ROOT" OUTPUT_ROOT="$OUTPUT_ROOT" CUDA_VISIBLE_DEVICES="$GPU_IDS" bash "$SCRIPT_DIR/phase21_preflight.sh"

RUN_DIR="$OUTPUT_ROOT/project_xr1-4090-posttrain-phase21/$EXP_NAME"
[[ ! -e "$RUN_DIR" ]] || { echo "Refusing to reuse existing run directory: $RUN_DIR" >&2; exit 2; }

echo "Formal Phase 2.1 training"
echo "GPUs=$GPU_IDS"
echo "KTO_WEIGHT=$KTO_WEIGHT"
echo "OUTPUT_ROOT=$OUTPUT_ROOT"
echo "RUN_DIR=$RUN_DIR"
echo "EXP_NAME=$EXP_NAME"
echo "Phase 1 initialization is configured in posttrain_m5_phase21_lora.yaml."
echo "The existing Phase 2 checkpoint is not used or overwritten."

CUDA_VISIBLE_DEVICES="$GPU_IDS" \
XR1_DISABLE_CHECKPOINTS=0 \
XR1_SAVE_TOP_K=-1 \
"$PYTHON" -m torch.distributed.run \
  --nnodes=1 --node_rank=0 --nproc_per_node=4 \
  --master_addr=localhost --master_port="$MASTER_PORT" \
  tools/train.py \
  data=posttrain_m5_phase21 \
  model=posttrain_m5_phase21_lora \
  trainer=ddp_4090_bf16 \
  trainer.max_steps=1000 \
  trainer.save_interval=500 \
  trainer.project=xr1-4090-posttrain-phase21 \
  trainer.exp_name="$EXP_NAME" \
  trainer.default_root_dir="$OUTPUT_ROOT" \
  model.params.model.kto_weight="$KTO_WEIGHT"

echo "Phase 2.1 training process exited. Verify log and checkpoints before deployment."
