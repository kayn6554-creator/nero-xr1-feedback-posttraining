#!/usr/bin/env bash
set -eo pipefail
cd /data/hep/panhe/xr1_posttrain
export CUDA_VISIBLE_DEVICES=0,3,4,5
export RESOURCE_GPU=4 WORLD_SIZE=1
export XR1_PYTHON=.venv/bin/python
export XR1_BASE_VLM=/data/hep/panhe/Qwen3-VL-4B-Instruct
export WANDB_MODE=offline HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export XR1_DISABLE_CHECKPOINTS=0
export XR1_SAVE_TOP_K=-1

bash scripts/train.sh \
  data=posttrain_m5_phase2_kto \
  model=posttrain_m5_4090_lora \
  trainer=ddp_4090_bf16 \
  model.params.pretrained=/data/hep/panhe/models/m5-posttrain-phase1/merged.ckpt \
  model.params.model.kto_weight=0.2 \
  model.params.model.kto_beta=2.0 \
  trainer.max_steps=1000 \
  trainer.save_interval=500 \
  trainer.exp_name=m5-posttrain-phase2-kto
