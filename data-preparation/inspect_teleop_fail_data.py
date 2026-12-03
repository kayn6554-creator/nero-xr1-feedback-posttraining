#!/usr/bin/env python3
"""Read-only inventory of the dedicated four-step teleoperation failure datasets.

The collector records F1..F4 in report/summary.json:
  F1 grasp failure
  F2 transfer/localization failure
  F3 task execution failure
  F4 reset/return failure

No dataset files are modified.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def inspect_dataset(root: Path) -> dict:
    info_path = root / "meta" / "info.json"
    summary_path = root / "report" / "summary.json"
    if not info_path.exists():
        return {"dataset": root.name, "status": "missing meta/info.json"}
    if not summary_path.exists():
        return {"dataset": root.name, "status": "missing report/summary.json"}

    info = read_json(info_path)
    summary = read_json(summary_path)
    items = summary.get("items", [])
    counts = {str(k): 0 for k in range(1, 5)}
    valid_counts = {str(k): 0 for k in range(1, 5)}
    issue_counts = 0
    missing_fail_type = 0
    for item in items:
        fail_type = str(item.get("fail_type", 0))
        if fail_type not in counts:
            missing_fail_type += 1
            continue
        counts[fail_type] += 1
        if not item.get("issues"):
            valid_counts[fail_type] += 1
        else:
            issue_counts += 1

    features = info.get("features", {})
    return {
        "dataset": root.name,
        "status": "ok",
        "fps": info.get("fps"),
        "episodes": len(items),
        "failure_episodes": sum(counts.values()),
        "F1_grasp_failure": counts["1"],
        "F2_transfer_localization_failure": counts["2"],
        "F3_task_execution_failure": counts["3"],
        "F4_reset_failure": counts["4"],
        "valid_no_issue_by_F": valid_counts,
        "episodes_with_issues": issue_counts,
        "missing_or_invalid_fail_type": missing_fail_type,
        "has_step_index": "step_index" in features,
        "has_front_video": "observation.images.front" in features,
        "has_wrist_video": "observation.images.wrist" in features,
        "has_state": "observation.state" in features,
        "has_action": "action" in features,
        "fail_definitions": summary.get("fail", {}).get("definitions", {}),
        "source_root": str(root),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        default="/data/panhe/lerobot_data",
        help="LeRobot dataset root (default: /data/panhe/lerobot_data)",
    )
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=None,
        help="Optional exact dataset names; default discovers nero_*fail* directories",
    )
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    args = parser.parse_args()

    base = Path(args.root).expanduser().resolve()
    if not base.is_dir():
        raise SystemExit(f"dataset root does not exist: {base}")

    if args.datasets:
        roots = [base / name for name in args.datasets]
    else:
        roots = sorted(
            path for path in base.iterdir()
            if path.is_dir() and "fail" in path.name.lower() and path.name.startswith("nero_")
        )

    results = [inspect_dataset(root) for root in roots]
    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return

    if not results:
        print(f"No nero_*fail* dataset directories found under {base}")
        return

    header = (
        "DATASET", "EP", "F1", "F2", "F3", "F4", "VALID", "ISSUES",
        "step_index", "front", "wrist", "status",
    )
    print(" | ".join(header))
    print("-" * 150)
    for row in results:
        if row.get("status") != "ok":
            print(f"{row['dataset']} | {row['status']}")
            continue
        valid = sum(row["valid_no_issue_by_F"].values())
        print(
            f"{row['dataset']} | {row['episodes']} | "
            f"{row['F1_grasp_failure']} | {row['F2_transfer_localization_failure']} | "
            f"{row['F3_task_execution_failure']} | {row['F4_reset_failure']} | "
            f"{valid} | {row['episodes_with_issues']} | "
            f"{row['has_step_index']} | {row['has_front_video']} | "
            f"{row['has_wrist_video']} | {row['status']}"
        )
    print("\nF1=抓取失败；F2=转移/定位失败；F3=任务执行失败；F4=复位/返回失败")
    print("只有 report 中有有效 fail_type、step_index 和相机视频的 episode 才能进入转换。")


if __name__ == "__main__":
    main()
