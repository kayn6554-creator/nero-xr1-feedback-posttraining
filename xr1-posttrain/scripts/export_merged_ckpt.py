import argparse
import shutil
from pathlib import Path
import torch
from mmengine import Config
from mibot.models import MIMODEL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir", required=True)
    ap.add_argument("--ckpt", default="last.ckpt")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--base-model-dir", default="/data/hep/panhe/models/m5-stepflag")
    args = ap.parse_args()

    train_dir = Path(args.train_dir)
    out_dir = Path(args.out_dir)
    base_dir = Path(args.base_model_dir)
    ckpt_file = train_dir / args.ckpt
    assert ckpt_file.is_file(), f"找不到 {ckpt_file}"

    print(f"1. 读取训练配置: {train_dir / 'config.py'}")
    cfg = Config.fromfile(str(train_dir / "config.py"))
    model = MIMODEL.build(cfg.model.params.model)
    model.prepare_posttrain_adaptation()

    print(f"2. 加载训练权重: {ckpt_file}")
    sd = torch.load(ckpt_file, map_location="cpu", weights_only=False)["state_dict"]
    stripped = {k[6:]: v for k, v in sd.items() if k.startswith("model.")}
    model.load_state_dict(stripped, strict=True)

    print("3. 合并 VLM LoRA & DiT LoRA 到基座权重...")
    if hasattr(model.vlm, "merge_and_unload"):
        model.vlm = model.vlm.merge_and_unload()
    if hasattr(model.dit, "merge_and_unload"):
        model.dit = model.dit.merge_and_unload()

    merged_sd = {f"model.{k}": v.detach().cpu() for k, v in model.state_dict().items()}

    ref_pt = base_dir / "epoch3-step4026.ckpt/checkpoint/mp_rank_00_model_states.pt"
    if ref_pt.exists():
        ref_keys = set(torch.load(ref_pt, map_location="cpu", weights_only=False)["module"].keys())
        cur_keys = set(merged_sd.keys())
        assert cur_keys == ref_keys, f"键名不一致! 缺少={ref_keys - cur_keys}, 多出={cur_keys - ref_keys}"
        print("[OK] 合并后所有参数键名与原版 m5-stepflag 100% 一致！")

    ckpt_tag = "merged.ckpt"
    save_pt = out_dir / ckpt_tag / "checkpoint/mp_rank_00_model_states.pt"
    save_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"module": merged_sd}, save_pt)

    for fname in ("config.py", "config.yaml"):
        shutil.copy2(base_dir / fname, out_dir / fname)
    print(f"[DONE] 已导出为原生 M5 格式: {out_dir} (checkpoint={ckpt_tag})")


if __name__ == "__main__":
    main()
