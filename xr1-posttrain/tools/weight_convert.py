# Copyright (C) 2026 Xiaomi Corporation.
import argparse
from pathlib import Path

import torch
from transformers import AutoModel


def convert(model_path, output_dir, output_filename, dtype="float16", attn_implementation="sdpa"):
    model_dtype = getattr(torch, dtype)
    model = AutoModel.from_pretrained(
        model_path,
        trust_remote_code=True,
        attn_implementation=attn_implementation,
        dtype=model_dtype,
    ).cpu()
    state_dict = {f"model.{name}": tensor for name, tensor in model.state_dict().items()}

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / output_filename
    torch.save({"module": state_dict}, output_path)
    print(f"Saved checkpoint to {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--output_dir", default="pretrained_ckpt")
    parser.add_argument("--output_filename", default="model_states.pt")
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float16")
    parser.add_argument("--attn-implementation", default="sdpa")
    args = parser.parse_args()
    convert(
        args.model_path, args.output_dir, args.output_filename,
        args.dtype, args.attn_implementation,
    )


if __name__ == "__main__":
    main()
