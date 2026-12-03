#!/usr/bin/env python3
"""Build the Phase 2.1 data config and smoke-test the real 113 loader."""
import argparse
from collections import Counter
from copy import deepcopy
import json
import os
from pathlib import Path

import yaml


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text())


def new_files(export, role):
    return sorted((export / "train" / role).glob("*.json"))


def check_manifest(export, report, role, files):
    assigned = {}
    for item in report["episode_splits"]:
        key = (item["dataset"], item["episode_index"])
        check(key not in assigned, f"duplicate episode assignments: {key}")
        assigned[key] = (item["split"], item["digest"])
    expected = sum(item[f"{role}_windows"] for item in report["episode_splits"] if item["split"] == "train")
    check(len(files) == expected, f"{role} window count differs from completed report: {len(files)} vs {expected}")

    counts = Counter()
    for path in files:
        trajectory = read_json(path)
        source = trajectory["source"]
        key = (source["dataset"], source["episode_index"])
        check(assigned.get(key) == ("train", source["episode_digest"]), f"unexpected training assignment: {path}")
        steps, fail = source["step_index"], source["failure_step"]
        n = trajectory["num_frames"]
        check(len(steps) == n == trajectory["effective_steps"] and trajectory["valid_frames"] == [0] and 8 <= n <= 30,
              f"unexpected time window: {path}")
        negative = role == "negative"
        check(trajectory["is_negative"] is negative, f"label mismatch: {path}")
        check(all(s == fail if negative else s < fail for s in steps), f"window overlaps incompatible labels: {path}")
        check(1 <= trajectory["sample_repeat"] <= 4 and 0 < trajectory["sample_weight"] <= 1, f"invalid sample weight/repeat: {path}")
        for camera in ("front", "wrist"):
            image, = trajectory["images"][camera]
            file = Path(image["path"]).resolve()
            check(file.is_relative_to(export / "media") and file.is_file() and image["start"] == 0,
                  f"invalid RGB anchor: {path}: {file}")
        counts[source["evidence"]] += trajectory["sample_repeat"]
    return counts


def loader_smoke(params, files, base_paths):
    from mibot.data.collate.custom_collate import CustomCollate
    from mibot.data.datasets.json_dataset import JsonDataset

    old_neg = next(Path(base_paths[-1]).rglob("*.json"))
    old_pos = next(Path(base_paths[-2]).rglob("*.json"))
    picked = [old_pos, old_neg]
    picked.extend(group[0] for group in files if group)
    probe = deepcopy(params)
    probe["train_datasets"]["paths"] = [str(x) for x in picked]
    probe["max_steps"] = 2
    dataset = JsonDataset(probe)
    seen = {}
    for idx, sample in enumerate(dataset.samples):
        seen.setdefault(Path(sample["file"]), idx)
    batch = []
    for path in picked:
        item = dataset[seen[path]]
        raw = read_json(path)
        n = int(raw["effective_steps"])
        check(bool(item["is_negative"]) == raw["is_negative"], f"loader did not honor is_negative: {path}")
        check(float(item["sample_weight"]) > 0, f"loader returned an invalid weight: {path}")
        check(item["vlm_action_actual_length"] == n, f"loader ignored effective_steps: {path}")
        mask = item["action_mask"]
        check(tuple(mask.shape) == (30, 60) and bool(mask[:n, :9].all())
              and not bool(mask[n:].any()) and not bool(mask[:, 9:].any()), f"unexpected M5 action mask: {path}")
        batch.append(item)
    collated = CustomCollate()(batch)
    check(collated["is_negative"].tolist() == [read_json(path)["is_negative"] for path in picked],
          "CustomCollate did not propagate failure labels")
    print(f"Decoded and collated {len(batch)} real JSON samples on the 113 loader.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("rollout", "prefix", "prefix-negative"), required=True)
    parser.add_argument("--teleop", type=Path)
    parser.add_argument("--base-data", required=True, type=Path)
    parser.add_argument("--batch-size", required=True, type=int)
    args = parser.parse_args()
    base = yaml.safe_load(Path("configs/data/posttrain_m5_phase2_kto.yaml").read_text())
    params = base["data"]["params"]
    spec = params["train_datasets"]
    check(spec["action_layout"] == "nero_joint_sb" and spec["action_length"] == 30
          and params["finite_epoch"] and spec["step_prompt"] and spec["gripper_absolute"],
          "unexpected Phase 2 baseline data configuration")
    check(args.batch_size > 0, "batch size must be positive")
    spec["batch_size"] = args.batch_size
    old_paths = [Path(x) for x in spec["paths"]]
    check([x.name for x in old_paths[-2:]] == ["rollout_pos", "rollout_neg"]
          and len(old_paths) == 10, "baseline must include eight human roots and original rollout pools")
    base_paths = [str(args.base_data.resolve() / p.parent.name / p.name) if p.parent.name == "human"
                  else str(args.base_data.resolve() / p.name) for p in old_paths]
    for path in base_paths:
        check(Path(path).is_dir() and next(Path(path).rglob("*.json"), None) is not None, f"missing baseline data: {path}")
    spec["paths"] = list(base_paths)
    files = []
    if args.variant != "rollout":
        check(args.teleop is not None, "--teleop is required")
        export = args.teleop.resolve()
        report = read_json(export / "report.json")
        check(report["video"]["rgb_files_decoded"] > 0, "export was not RGB verified")
        for role in (["prefix", "negative"] if args.variant == "prefix-negative" else ["prefix"]):
            group = new_files(export, role)
            check(group, f"missing training {role} windows in {export}")
            counts = check_manifest(export, report, role, group)
            print(f"{len(group)} teleop {role} JSON windows; repeated anchors by evidence: {dict(counts)}")
            files.append(group)
            spec["paths"].append(str(export / "train" / role))

    loader_smoke(params, files, base_paths)
    path = Path("configs/data/posttrain_m5_phase21.yaml")
    with path.open("x") as stream:
        stream.write("# @package _global_\n")
        yaml.safe_dump(base, stream, sort_keys=False)
    print(f"{args.variant}: {path.resolve()}")


if __name__ == "__main__":
    os.environ.setdefault("XR1_DEVICE_TYPE", "cuda")
    main()
