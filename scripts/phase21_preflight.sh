#!/usr/bin/env bash
set -euo pipefail

XR1_ROOT="${XR1_ROOT:-/data/hep/panhe/xr1_posttrain}"
PHASE1_CKPT="${PHASE1_CKPT:-/data/hep/panhe/models/m5-posttrain-phase1/merged.ckpt}"
BASE_DATA="${BASE_DATA:-/data/hep/panhe/datasets/xr1_posttrain_202611}"
TELEOP_DATA="${TELEOP_DATA:-/data/hep/panhe/datasets/xr1_posttrain_phase21_teleop_fail}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/data/hep/panhe/output}"
GPU_IDS="${CUDA_VISIBLE_DEVICES:-0,3,4,5}"

fail() { echo "BLOCKED: $*" >&2; exit 2; }

[[ -d "$XR1_ROOT" ]] || fail "XR1_ROOT missing: $XR1_ROOT"
[[ -f "$XR1_ROOT/phase21_overlay_applied.json" ]] || fail "Phase 2.1 overlay not installed in XR1_ROOT"
[[ -f "$XR1_ROOT/mibot/utils/phase21_loss.py" ]] || fail "Phase 2.1 loss helper missing"
[[ -f "$XR1_ROOT/mibot/data/datamodule/phase21_datamodule.py" ]] || fail "Phase 2.1 DataModule missing"
[[ -f "$PHASE1_CKPT" ]] || fail "Phase 1 merged checkpoint missing: $PHASE1_CKPT"
[[ -d "$BASE_DATA/data/human" ]] || fail "base human data missing: $BASE_DATA/data/human"
[[ -d "$BASE_DATA/data/rollout_pos" ]] || fail "rollout_pos missing"
[[ -d "$BASE_DATA/data/rollout_neg" ]] || fail "rollout_neg missing"
[[ -d "$TELEOP_DATA/data/teleop_fail_positive" ]] || fail "teleop positive directory missing"
[[ -d "$TELEOP_DATA/data/teleop_fail_negative" ]] || fail "teleop negative directory missing"
[[ -f "$TELEOP_DATA/manifest_teleop_fail.json" ]] || fail "teleop conversion manifest missing"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python3 "$SCRIPT_DIR/validate_phase21_teleop_data.py" --root "$TELEOP_DATA"

pos_count=$(find "$BASE_DATA/data/human" "$BASE_DATA/data/rollout_pos" "$TELEOP_DATA/data/teleop_fail_positive" -type f -name '*.json' | wc -l)
neg_count=$(find "$BASE_DATA/data/rollout_neg" "$TELEOP_DATA/data/teleop_fail_negative" -type f -name '*.json' | wc -l)
teleop_pos_count=$(find "$TELEOP_DATA/data/teleop_fail_positive" -type f -name '*.json' | wc -l)
teleop_neg_count=$(find "$TELEOP_DATA/data/teleop_fail_negative" -type f -name '*.json' | wc -l)
(( teleop_neg_count > 0 )) || fail "teleop failure converter produced no negative Step chunks"
(( pos_count > 0 )) || fail "no positive JSON trajectories found"
(( neg_count > 0 )) || fail "no negative JSON trajectories found"

python="$XR1_ROOT/.venv/bin/python"
[[ -x "$python" ]] || fail "training interpreter missing: $python"
"$python" - <<'PY'
import torch, lightning, mmengine, pyarrow
print("python dependencies: OK")
print("torch:", torch.__version__)
print("lightning:", lightning.__version__)
print("mmengine:", mmengine.__version__)
print("pyarrow:", pyarrow.__version__)
print("cuda available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available in the training environment")
print("visible CUDA devices:", torch.cuda.device_count())
PY

gpu_count=$(awk -F, '{print NF}' <<< "$GPU_IDS")
(( gpu_count == 4 )) || fail "expected four GPU IDs, got CUDA_VISIBLE_DEVICES=$GPU_IDS"
nvidia-smi -L
[[ -d "$OUTPUT_ROOT" ]] && echo "Output root already exists (will use unique exp_name): $OUTPUT_ROOT" || true

echo "Positive JSON trajectories: $pos_count"
echo "Negative JSON trajectories: $neg_count"
echo "Teleop safe-prefix chunks: $teleop_pos_count"
echo "Teleop failed-Step chunks: $teleop_neg_count"
echo "GPU selection: $GPU_IDS"
echo "Phase 1 checkpoint: $PHASE1_CKPT"
echo "Preflight passed. This script did not start training."
