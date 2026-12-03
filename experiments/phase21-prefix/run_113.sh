#!/usr/bin/env bash
set -euo pipefail

package=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ $# -lt 2 ]]; then
    echo "Usage: $0 ABSOLUTE_WORKSPACE {prepare|train|resume} [prepare options...]" >&2
    exit 2
fi
workspace=$1
mode=$2
[[ "$workspace" = /* ]] || { echo "Use an absolute workspace path." >&2; exit 2; }
workspace=$(realpath -m -- "$workspace")

if [[ "$mode" == prepare ]]; then
    shift 2
    source_tree=${XR1_SRC:-/data/hep/panhe/xr1_posttrain}
    python="$source_tree/.venv/bin/python"
    vlm=${XR1_BASE_VLM:-/data/hep/panhe/Qwen3-VL-4B-Instruct}
    checkpoint=${XR1_PHASE1_CKPT:-/data/hep/panhe/models/m5-posttrain-phase1/merged.ckpt/checkpoint/mp_rank_00_model_states.pt}
    [[ -x "$python" && -f "$vlm/config.json" && -s "$checkpoint" ]] ||
        { echo "Check XR1_SRC, XR1_BASE_VLM and XR1_PHASE1_CKPT (set it to the model-state file)." >&2; exit 1; }
    source_tree=$(realpath -- "$source_tree")
    python="$source_tree/.venv/bin/python"
    vlm=$(realpath -- "$vlm")
    checkpoint=$(realpath -- "$checkpoint")
    case "$workspace/" in
        "$source_tree/"*) echo "Use a workspace outside the Phase 2 source tree." >&2; exit 2 ;;
    esac
    mkdir -p -- "$(dirname -- "$workspace")"
    mkdir -- "$workspace"
    cp -aL -- "$source_tree"/{mibot,configs,tools} "$workspace/"
    mkdir -- "$workspace/scripts"
    cp -aL -- "$source_tree/scripts/export_merged_ckpt.py" "$workspace/scripts/"
    cd "$workspace"
    git apply --check -- "$package/xr1-flow-feedback.patch"
    git apply -- "$package/xr1-flow-feedback.patch"
    cp -- "$package/flow_feedback.py" mibot/utils/phase21_flow_feedback.py
    export PYTHONPATH="$workspace${PYTHONPATH:+:$PYTHONPATH}" XR1_BASE_VLM="$vlm"
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
    "$python" "$package/configure_113.py" "$@" | tee loader-preflight.log
    sha256sum mibot/models/VLA/xr1.py mibot/data/datasets/json_dataset.py \
        mibot/utils/phase21_flow_feedback.py mibot/data/collate/custom_collate.py \
        mibot/data/datamodule/base_datamodule.py mibot/models/runner/base_runner.py \
        tools/train.py configs/data/posttrain_m5_phase21.yaml \
        configs/model/posttrain_m5_4090_lora.yaml configs/trainer/ddp_4090_bf16.yaml > source.sha256
    printf '%s\n' "$python" "$vlm" "$checkpoint" > runtime.txt
    echo "Loader preflight passed for $workspace"
    exit
fi

[[ "$mode" == train || "$mode" == resume ]] ||
    { echo "Usage: $0 ABSOLUTE_WORKSPACE {prepare|train|resume} [prepare options...]" >&2; exit 2; }
[[ $# == 2 ]] || { echo "Set run settings through environment variables." >&2; exit 2; }
: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to the GPUs allocated on 113}"
[[ "$CUDA_VISIBLE_DEVICES" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "Use comma-separated GPU indices." >&2; exit 2; }
cd "$workspace"
sha256sum -c --quiet source.sha256
mapfile -t runtime < runtime.txt
python=${runtime[0]}
vlm=${runtime[1]}
checkpoint=${runtime[2]}
[[ -x "$python" && -s "$checkpoint" ]]
export CUDA_VISIBLE_DEVICES XR1_BASE_VLM="$vlm"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline TOKENIZERS_PARALLELISM=false
export XR1_DEVICE_TYPE=cuda XR1_DISABLE_CHECKPOINTS=0 XR1_SAVE_TOP_K=-1
unset XR1_SAVE_EPOCHS
export PYTHONPATH="$workspace${PYTHONPATH:+:$PYTHONPATH}"
export MLP_WORKER_NUM=1
gpu_count=$("$python" -c '
import os
import torch
ids = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
if len(ids) < 2 or len(ids) != len(set(ids)) or torch.cuda.device_count() != len(ids):
    raise SystemExit("Expected at least two distinct, visible CUDA GPUs for this DDP launcher.")
if not torch.cuda.is_bf16_supported():
    raise SystemExit("CUDA BF16 is unavailable")
print(len(ids))
')
export MLP_WORKER_GPU="$gpu_count"
# A lock protects config.py, config.yaml, and checkpoints from two live launches.
exec 9>training.lock
flock -n 9 || { echo "Another launch is using this workspace." >&2; exit 1; }
run_dir="$workspace/out/project_xr1-4090-posttrain/phase21"
if [[ "$mode" == train ]]; then
    [[ ! -e "$run_dir" && ! -e schedule.txt ]] || { echo "Use resume or prepare a fresh workspace." >&2; exit 1; }
    steps=${XR1_STEPS:-1000}
    accumulation=${XR1_ACCUMULATE:-4}
    interval=${XR1_SAVE_INTERVAL:-500}
    for value in "$steps" "$accumulation" "$interval"; do
        [[ "$value" =~ ^[1-9][0-9]*$ ]] || { echo "Steps, accumulation, and save interval must be positive integers." >&2; exit 2; }
    done
    (( interval <= steps )) || { echo "Save interval must be <= max steps." >&2; exit 2; }
    printf '%s\n' "$steps" "$accumulation" "$interval" "$gpu_count" > schedule.txt
    ckpt_arg=trainer.ckpt_path=null
else
    mapfile -t schedule < schedule.txt
    steps=${schedule[0]}
    accumulation=${schedule[1]}
    interval=${schedule[2]}
    [[ "$gpu_count" == "${schedule[3]}" && -s "$run_dir/last.ckpt" ]] ||
        { echo "Resume requires the original GPU count and a readable last.ckpt." >&2; exit 1; }
    ckpt_arg="trainer.ckpt_path=$run_dir/last.ckpt"
fi
warmup=$(( steps / 10 ))
stamp=$(date +%Y%m%d-%H%M%S)
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv
"$python" -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node="$gpu_count" tools/train.py \
    data=posttrain_m5_phase21 model=posttrain_m5_4090_lora trainer=ddp_4090_bf16 \
    "model.params.pretrained=$checkpoint" "model.params.model.vlm_config_path=$vlm" \
    model.params.model.action_layout=nero_joint_sb model.params.model.kto_weight=0.2 model.params.model.kto_beta=2.0 \
    "trainer.max_steps=$steps" "trainer.accumulate_grad_batches=$accumulation" "trainer.save_interval=$interval" \
    "trainer.scheduler.params.num_warmup_steps=$warmup" \
    "trainer.default_root_dir=$workspace/out" trainer.exp_name=phase21 "$ckpt_arg" \
    2>&1 | tee "$workspace/$mode-$stamp.log"
