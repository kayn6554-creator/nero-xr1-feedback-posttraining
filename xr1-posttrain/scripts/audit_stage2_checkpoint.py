#!/usr/bin/env python3
"""Audit XR-1 Stage 1/2 model shards without reading optimizer shards."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys

import torch

XR1_DIR = Path(__file__).resolve().parents[1]
if str(XR1_DIR) not in sys.path:
    sys.path.insert(0, str(XR1_DIR))

from mibot.models.VLA.xr1 import xr1
from mibot.models.runner.base_runner import BaseRunner


DEFAULT_STAGE1 = "/data_open/wzh_dataset/XR-1-24500/epoch0-step24500.ckpt"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=DEFAULT_STAGE1)
    parser.add_argument("--base-vlm", required=True)
    parser.add_argument("--kind", choices=("stage1", "stage2"), default="stage1")
    parser.add_argument(
        "--load-values",
        action="store_true",
        help="also perform a strict CPU value load (requires roughly 12 GiB RAM)",
    )
    return parser.parse_args()


def model_kwargs(base_vlm):
    return {
        "action_layout": "piper_joint",
        "freq_excluded_dims": [],
        "ffn_gradient_checkpointing": True,
        "async_train": True,
        "training_repeat": 4,
        "model_dtype": "float16",
        "attn_implementation": "sdpa",
        "vlm_config_path": base_vlm,
        "skip_vlm_init": True,
        "reset_action_boundaries": False,
        "stage2": True,
        "vlm_lora": {
            "enabled": True,
            "load_before_checkpoint": True,
            "r": 16,
            "alpha": 32,
            "dropout": 0.05,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        },
        "ae_lora": {
            "enabled": True,
            "r": 16,
            "alpha": 32,
            "dropout": 0.05,
            "target_modules": ["qkv_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        },
        "stage2_full_trainable_modules": [],
    }


def build_expected(base_vlm, kind, meta):
    previous_validation = torch.distributions.Distribution._validate_args
    if meta:
        torch.distributions.Distribution.set_default_validate_args(False)
    try:
        context = torch.device("meta") if meta else torch.device("cpu")
        with context:
            model = xr1(**model_kwargs(base_vlm))
            model.prepare_for_checkpoint_load()
            if kind == "stage2":
                model.prepare_posttrain_adaptation()
    finally:
        torch.distributions.Distribution.set_default_validate_args(previous_validation)
    return model


def strip_runner_prefix(state):
    bad = [name for name in state if not name.startswith("model.")]
    if bad:
        raise RuntimeError(f"checkpoint contains non-runner model keys: {bad[:10]}")
    return {name.removeprefix("model."): value for name, value in state.items()}


def compare_structure(model, state):
    expected = model.state_dict()
    missing = sorted(set(expected) - set(state))
    unexpected = sorted(set(state) - set(expected))
    common = expected.keys() & state.keys()
    shape_mismatch = sorted(
        name for name in common if tuple(expected[name].shape) != tuple(state[name].shape)
    )
    dtype_mismatch = sorted(name for name in common if expected[name].dtype != state[name].dtype)
    print(
        "structure:",
        f"expected={len(expected)} actual={len(state)}",
        f"missing={len(missing)} unexpected={len(unexpected)}",
        f"shape_mismatch={len(shape_mismatch)} dtype_mismatch={len(dtype_mismatch)}",
    )
    if missing or unexpected or shape_mismatch or dtype_mismatch:
        raise RuntimeError(
            "checkpoint structure mismatch: "
            f"missing={missing[:10]}, unexpected={unexpected[:10]}, "
            f"shape={shape_mismatch[:10]}, dtype={dtype_mismatch[:10]}"
        )


def main():
    args = parse_args()
    path = BaseRunner.resolve_model_state_path(args.checkpoint)
    checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    state = BaseRunner.extract_model_state_dict(checkpoint, path)
    direct_state = strip_runner_prefix(state)
    dtype_counts = Counter(str(value.dtype) for value in state.values())
    vlm_lora = sum(
        value.numel() for name, value in state.items() if ".vlm." in name and ".lora_" in name
    )
    ae_lora = sum(
        value.numel() for name, value in state.items() if ".dit." in name and ".lora_" in name
    )
    print(f"model shard: {path} ({path.stat().st_size:,} bytes)")
    print(f"top-level keys: {list(checkpoint)}")
    print(
        f"state tensors={len(state)} numel={sum(value.numel() for value in state.values()):,} "
        f"dtypes={dict(dtype_counts)} vlm_lora={vlm_lora:,} ae_lora={ae_lora:,}"
    )
    if args.kind == "stage1" and ae_lora:
        raise RuntimeError("Stage 1 checkpoint unexpectedly contains AE LoRA")
    if args.kind == "stage2" and not ae_lora:
        raise RuntimeError("Stage 2 checkpoint contains no AE LoRA")

    structural_model = build_expected(args.base_vlm, args.kind, meta=True)
    compare_structure(structural_model, direct_state)
    del structural_model

    if args.load_values:
        value_model = build_expected(args.base_vlm, args.kind, meta=False)
        info = value_model.load_state_dict(direct_state, strict=True)
        print(f"strict CPU value load: {info}")
        if args.kind == "stage1":
            value_model.prepare_posttrain_adaptation()
        print(f"Stage 2 parameter statistics: {value_model.parameter_statistics()}")


if __name__ == "__main__":
    main()
