#!/usr/bin/env python3
"""Validate converted four-step teleoperation chunks on the training machine."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        default="/data/hep/panhe/datasets/xr1_posttrain_phase21_teleop_fail",
    )
    args = parser.parse_args()
    root = Path(args.root).expanduser().resolve()
    manifest_path = root / "manifest_teleop_fail.json"
    if not manifest_path.is_file():
        raise SystemExit(f"missing conversion manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    expected = set()
    for dataset in manifest.get("datasets", []):
        for episode in dataset.get("accepted", []):
            for segment in episode.get("segments", []):
                expected.add((
                    dataset["dataset"],
                    int(episode["episode"]),
                    int(segment["step"]),
                    str(segment["role"]),
                ))

    actual = set()
    counts = Counter()
    errors = []
    for folder, should_be_negative in (
        ("teleop_fail_positive", False),
        ("teleop_fail_negative", True),
    ):
        data_dir = root / "data" / folder
        if not data_dir.is_dir():
            errors.append(f"missing directory: {data_dir}")
            continue
        for path in sorted(data_dir.glob("*.json")):
            try:
                item = json.loads(path.read_text(encoding="utf-8"))
                n = int(item["num_frames"])
                source = item["source"]
                fail_type = int(source["fail_type"])
                step = int(source["segment_step"])
                role = str(source["segment_role"])
                negative = bool(item["is_negative"])
                if negative != should_be_negative:
                    raise ValueError("is_negative does not match containing directory")
                if not 1 <= fail_type <= 4 or not 1 <= step <= 4:
                    raise ValueError("fail_type/segment_step is outside 1..4")
                if negative and (role != "failed_step" or step != fail_type):
                    raise ValueError("negative chunk is not the annotated failed Step")
                if not negative and (role != "safe_prefix" or step >= fail_type):
                    raise ValueError("positive chunk is not a completed pre-failure Step")

                steps = [int(x) for x in source["step_index"]]
                if len(steps) != n or not steps or set(steps) != {step}:
                    raise ValueError("source.step_index must match frames and remain constant per Step chunk")
                for group, key in (
                    (item["actions"], "arm_joint"),
                    (item["actions"], "gripper_pos"),
                    (item["proprios"], "arm_joint"),
                    (item["proprios"], "gripper_pos"),
                ):
                    if len(group[key]) != n:
                        raise ValueError(f"{key} length does not match num_frames")
                if negative and abs(float(item.get("sample_weight", 1.0)) - 1.0) > 1e-6:
                    raise ValueError("negative sample_weight must be exactly 1.0 for fixed KTO denominator")

                for camera in ("front", "wrist"):
                    entries = item.get("images", {}).get(camera, [])
                    if not entries:
                        raise ValueError(f"missing {camera} image/video reference")
                    video = Path(entries[0]["path"])
                    if not video.is_file():
                        raise FileNotFoundError(f"missing {camera} video: {video}")
                    if int(entries[0]["start"]) < 0:
                        raise ValueError(f"negative {camera} video start frame")

                key = (
                    str(source["dataset"]),
                    int(source["episode_index"]),
                    step,
                    role,
                )
                if key in actual:
                    raise ValueError(f"duplicate episode/step segment: {key}")
                actual.add(key)
                counts[f"F{fail_type}"] += 1
                counts["negative_segments" if negative else "safe_prefix_segments"] += 1
                counts["negative_frames" if negative else "safe_prefix_frames"] += n
            except Exception as exc:
                errors.append(f"{path}: {exc}")

    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing:
        errors.append(f"manifest segments missing on disk: {missing[:10]}")
    if extra:
        errors.append(f"unexpected segments not in manifest: {extra[:10]}")

    result = {
        "root": str(root),
        "manifest_mode": manifest.get("mode"),
        "expected_segments": len(expected),
        "actual_segments": len(actual),
        "counts": dict(counts),
        "errors": errors,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(2)
    if counts["negative_segments"] <= 0:
        raise SystemExit("no negative teleoperation failed-Step chunks were found")
    print("Phase 2.1 teleoperation data validation passed.")


if __name__ == "__main__":
    main()
