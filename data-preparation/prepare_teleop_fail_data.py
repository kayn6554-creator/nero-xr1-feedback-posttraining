#!/usr/bin/env python3
"""Convert NERO's dedicated four-step teleoperation failure datasets.

The collector records one F1..F4 label per failed episode and stores step_index
on every frame. We split each episode at the recorded step boundaries:
  - completed steps before Fk -> positive/safe-prefix chunks
  - the failing step Fk       -> negative chunk
  - no frames after Fk are expected or fabricated

This is deliberately step-level credit assignment. It does not pretend to
know the exact bad frame or joint when the collector only labels the failed
step. Default mode is dry-run; pass --write to create files.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


DEFAULT_ROOT = Path("/data/panhe/lerobot_data")
DEFAULT_OUT = Path("/data/panhe/xr1_posttrain_phase21_teleop_fail")
DEFAULT_TARGET = Path("/data/hep/panhe/datasets/xr1_posttrain_phase21_teleop_fail")
CAMERAS = ("front", "wrist")
TASK_KEYS = ("weigh", "temp", "wind", "noise", "soil", "ircup", "irobj", "tds", "ph", "stemp")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def split_step_segments(step_index, fail_type: int):
    """Return (step, start, end_exclusive, is_negative) for a validated Fk episode."""
    steps = np.asarray(step_index, dtype=np.int64).reshape(-1)
    fail_type = int(fail_type)
    if fail_type not in (1, 2, 3, 4):
        raise ValueError(f"fail_type must be 1..4, got {fail_type}")
    if steps.size == 0:
        raise ValueError("episode has no step_index frames")
    if np.any(steps < 1) or np.any(steps > 4):
        raise ValueError(f"step_index values must be 1..4, got {sorted(set(steps.tolist()))}")
    if np.any(np.diff(steps) < 0):
        raise ValueError("step_index must be monotonic; this episode has a step regression")
    observed = list(dict.fromkeys(int(value) for value in steps.tolist()))
    expected = list(range(1, fail_type + 1))
    if observed != expected:
        raise ValueError(
            f"F{fail_type} must contain ordered steps {expected}, observed {observed}"
        )
    if int(steps[-1]) != fail_type:
        raise ValueError(
            f"last recorded step must equal failure step F{fail_type}, got {int(steps[-1])}"
        )

    segments = []
    start = 0
    for step in expected:
        end = start + 1
        while end < len(steps) and int(steps[end]) == step:
            end += 1
        segments.append((step, start, end, step == fail_type))
        start = end
    if start != len(steps):
        raise ValueError("unassigned frames remain after step segmentation")
    return segments


def load_report_items(root: Path) -> tuple[dict, dict[int, dict]]:
    summary_path = root / "report" / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"missing {summary_path}; rebuild the collector report first")
    summary = read_json(summary_path)
    result = {
        int(item["episode"]): dict(item)
        for item in summary.get("items", [])
        if "episode" in item
    }
    views = root / "report" / "episodes"
    if views.is_dir():
        for path in sorted(views.glob("view_*.json")):
            view = read_json(path)
            if "episode" in view:
                result[int(view["episode"])] = dict(view)
    return summary, result


def load_parquet_rows(root: Path):
    episode_files = sorted((root / "meta" / "episodes").rglob("*.parquet"))
    data_files = sorted((root / "data").rglob("*.parquet"))
    if not episode_files or not data_files:
        raise FileNotFoundError(f"missing LeRobot parquet files under {root}")
    episodes = [
        episode
        for path in episode_files
        for episode in pq.read_table(path).to_pylist()
    ]
    rows = [
        row
        for path in data_files
        for row in pq.read_table(path).to_pylist()
    ]
    episodes.sort(key=lambda item: int(item["episode_index"]))
    rows.sort(key=lambda item: int(item["index"]))
    return episodes, rows


def episode_rows(ep: dict, rows: list[dict], episode_index: int) -> list[dict]:
    start = ep.get("dataset_from_index")
    end = ep.get("dataset_to_index")
    if start is not None and end is not None:
        selected = rows[int(start):int(end)]
    else:
        selected = [
            row for row in rows
            if int(row.get("episode_index", -1)) == int(episode_index)
        ]
    expected = int(ep.get("length", len(selected)))
    if len(selected) != expected:
        raise ValueError(
            f"episode {episode_index}: expected {expected} rows, found {len(selected)}"
        )
    return selected


def image_metadata(root: Path, info: dict, ep: dict, dataset_name: str, target_root: Path):
    template = info.get("video_path")
    if not template:
        raise ValueError("meta/info.json has no video_path template")
    images = {}
    sources = {}
    for camera in CAMERAS:
        key = "observation.images." + camera
        stem = "videos/" + key + "/"
        required = [stem + "chunk_index", stem + "file_index", stem + "from_timestamp"]
        if any(name not in ep for name in required):
            raise ValueError(f"episode metadata is missing video fields for {camera}")
        rel = Path(dataset_name) / template.format(
            video_key=key,
            chunk_index=int(ep[stem + "chunk_index"]),
            file_index=int(ep[stem + "file_index"]),
        )
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"unsafe video path generated from metadata: {rel}")
        src = root.parent / rel
        if not src.is_file():
            raise FileNotFoundError(f"missing {camera} video: {src}")
        start = round(float(ep[stem + "from_timestamp"]) * float(info.get("fps", 10)))
        images[camera] = {
            "relative_path": rel,
            "target_path": str(target_root / "media" / rel),
            "episode_start": int(start),
        }
        sources[camera] = src
    return images, sources


def build_instruction(task_texts: list[str]):
    return {
        "general": [{
            "images": ["images.front", "images.wrist"],
            "conversations": [
                {"from": "human", "value": "<image>\n<image>\n" + task_text},
                {"from": "gpt", "value": ""},
            ],
        } for task_text in task_texts]
    }


def convert_dataset(
    dataset_root: Path,
    out_root: Path,
    target_root: Path,
    allow_issues: bool,
    write: bool,
    safe_prefix_weight: float,
):
    dataset_name = dataset_root.name
    if not any(dataset_name.startswith("nero_" + key) for key in TASK_KEYS):
        raise ValueError(f"{dataset_name}: no matching NERO step prompt mapping in nero_steps.py")
    info = read_json(dataset_root / "meta" / "info.json")
    fps = float(info.get("fps", 10))
    if abs(fps - 10.0) > 1e-6:
        raise ValueError(
            f"{dataset_name}: expected 10 Hz data for the M5 action horizon, got {fps} Hz"
        )
    features = info.get("features", {})
    required_features = {"step_index", "observation.state", "action"}
    missing = required_features - set(features)
    if missing:
        raise ValueError(f"{dataset_name}: missing required features {sorted(missing)}")
    for camera in CAMERAS:
        if "observation.images." + camera not in features:
            raise ValueError(f"{dataset_name}: missing observation.images.{camera}")

    summary, reports = load_report_items(dataset_root)
    if not summary.get("fail"):
        raise ValueError(f"{dataset_name}: report summary does not identify a failure dataset")
    episodes, rows = load_parquet_rows(dataset_root)

    accepted = []
    rejected = []
    copied_videos = set()
    counts = Counter()
    json_records = []

    for ep in episodes:
        episode_index = int(ep["episode_index"])
        report = reports.get(episode_index)
        if report is None:
            rejected.append({"episode": episode_index, "reason": "missing report episode"})
            continue
        if report.get("result") != "failure":
            rejected.append({
                "episode": episode_index,
                "reason": f"result is {report.get('result')!r}, not failure",
            })
            continue
        fail_type = int(report.get("fail_type") or 0)
        if fail_type not in (1, 2, 3, 4):
            rejected.append({"episode": episode_index, "reason": "missing/invalid F1-F4 fail_type"})
            continue
        issues = list(report.get("issues") or [])
        if issues and not allow_issues:
            rejected.append({
                "episode": episode_index,
                "reason": "report issues: " + "；".join(str(x) for x in issues),
            })
            continue

        try:
            d = episode_rows(ep, rows, episode_index)
            if not d:
                raise ValueError("episode contains no frames")
            state = np.asarray([row["observation.state"] for row in d], dtype=np.float32)
            action = np.asarray([row["action"] for row in d], dtype=np.float32)
            step_index = np.asarray([
                int(np.asarray(row["step_index"]).reshape(-1)[0]) for row in d
            ], dtype=np.int64)
            if state.ndim != 2 or state.shape[1] < 8:
                raise ValueError(f"observation.state must have >=8 dims, got {state.shape}")
            if action.ndim != 2 or action.shape[1] < 8:
                raise ValueError(f"action must have >=8 dims, got {action.shape}")
            if not (np.isfinite(state).all() and np.isfinite(action).all()):
                raise ValueError("non-finite state/action values")
            segments = split_step_segments(step_index, fail_type)
            images_meta, video_sources = image_metadata(
                dataset_root, info, ep, dataset_name, target_root
            )
            tasks = ep.get("tasks") or []
            if isinstance(tasks, str):
                tasks = [tasks]
            task_texts = [str(task).strip() for task in tasks if str(task).strip()]
            if not task_texts:
                fallback_task = str(report.get("task") or "").strip()
                if fallback_task:
                    task_texts = [fallback_task]
            if not task_texts:
                raise ValueError("episode has no task instruction")

            episode_records = []
            for step, start, end, is_negative in segments:
                n = end - start
                if n <= 0:
                    raise ValueError(f"step {step} is empty")
                role = "failed_step" if is_negative else "safe_prefix"
                images = {}
                for camera in CAMERAS:
                    meta = images_meta[camera]
                    rel = meta["relative_path"]
                    target_video = meta["target_path"]
                    images[camera] = [{
                        "path": target_video,
                        "start": int(meta["episode_start"] + start),
                    }]
                    source_video = video_sources[camera]
                    if source_video not in copied_videos:
                        copied_videos.add(source_video)
                        if write:
                            destination = out_root / "media" / rel
                            destination.parent.mkdir(parents=True, exist_ok=True)
                            if not destination.exists():
                                shutil.copy2(source_video, destination)

                segment_steps = step_index[start:end].astype(int).tolist()
                trajectory = {
                    "time": f"{dataset_name}/episode_{episode_index:06d}/step_{step}_{role}",
                    "num_frames": int(n),
                    "fps": float(info.get("fps", 10)),
                    "trajectory_type": "ongoing" if is_negative else "success",
                    "sample_weight": 1.0 if is_negative else float(safe_prefix_weight),
                    "sample_repeat": 1,
                    "is_negative": bool(is_negative),
                    "instruction": build_instruction(task_texts),
                    "images": images,
                    "proprios": {
                        "arm_joint": state[start:end, :7].tolist(),
                        "gripper_pos": state[start:end, 7:8].tolist(),
                    },
                    "actions": {
                        "arm_joint": action[start:end, :7].tolist(),
                        "gripper_pos": action[start:end, 7:8].tolist(),
                    },
                    "source": {
                        "dataset": dataset_name,
                        "episode_index": episode_index,
                        "teleop_failure": True,
                        "fail_type": fail_type,
                        "fail_kind": str(
                            summary.get("fail", {}).get("types", {}).get(str(fail_type), f"F{fail_type}")
                        ),
                        "fail_definition": str(
                            summary.get("fail", {}).get("definitions", {}).get(str(fail_type), "")
                        ),
                        "failure_step": fail_type,
                        "segment_step": step,
                        "segment_role": role,
                        "segment_frame_start": int(start),
                        "segment_frame_end": int(end),
                        "step_index": segment_steps,
                        "report_issues": issues,
                    },
                }
                output_dir = (
                    out_root / "data" / "teleop_fail_negative"
                    if is_negative
                    else out_root / "data" / "teleop_fail_positive"
                )
                output_name = f"{dataset_name}_ep{episode_index:06d}_step{step}_{role}.json"
                json_records.append((trajectory, output_dir / output_name, output_dir))
                counts[f"F{fail_type}"] += 1
                counts["negative_segments" if is_negative else "safe_prefix_segments"] += 1
                counts["negative_frames" if is_negative else "safe_prefix_frames"] += n
                episode_records.append({
                    "step": step,
                    "start": int(start),
                    "end_exclusive": int(end),
                    "role": role,
                    "frames": int(n),
                })

            accepted.append({
                "dataset": dataset_name,
                "episode": episode_index,
                "fail_type": fail_type,
                "fail_kind": summary.get("fail", {}).get("types", {}).get(str(fail_type), f"F{fail_type}"),
                "issues": issues,
                "frames": len(d),
                "segments": episode_records,
            })
        except Exception as exc:
            rejected.append({"episode": episode_index, "reason": str(exc)})

    if write:
        (out_root / "data" / "teleop_fail_positive").mkdir(parents=True, exist_ok=True)
        (out_root / "data" / "teleop_fail_negative").mkdir(parents=True, exist_ok=True)
        for trajectory, path, _ in json_records:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(trajectory, ensure_ascii=False, separators=(",", ":")),
                encoding="utf-8",
            )

    return {
        "dataset": dataset_name,
        "source_root": str(dataset_root),
        "episodes_seen": len(episodes),
        "episodes_accepted": len(accepted),
        "episodes_rejected": len(rejected),
        "accepted": accepted,
        "rejected": rejected,
        "segments": dict(counts),
        "json_files_planned": len(json_records),
        "videos_planned": len(copied_videos),
    }, copied_videos


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--target-root", default=str(DEFAULT_TARGET))
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Exact LeRobot failure dataset names, e.g. nero_weigh_fail_v1 nero_temp_fail_v1",
    )
    parser.add_argument(
        "--allow-issues",
        action="store_true",
        help="Include episodes whose report has quality issues; use only after manual review",
    )
    parser.add_argument(
        "--safe-prefix-weight",
        type=float,
        default=0.8,
        help="Positive sample weight for completed steps before Fk (default 0.8)",
    )
    parser.add_argument("--write", action="store_true", help="Actually copy videos and write JSON")
    args = parser.parse_args()

    root = Path(args.root).expanduser().resolve()
    out_root = Path(args.out).expanduser().resolve()
    target_root = Path(args.target_root).expanduser()
    if not root.is_dir():
        raise SystemExit(f"LeRobot root does not exist: {root}")
    if not math.isfinite(args.safe_prefix_weight) or args.safe_prefix_weight <= 0:
        raise SystemExit("--safe-prefix-weight must be finite and >0")

    names = args.datasets
    if not names:
        env_names = os.environ.get("NERO_FAIL_DATASETS", "").strip()
        names = [name.strip() for name in env_names.split(",") if name.strip()]
    if not names:
        raise SystemExit(
            "Specify --datasets explicitly (or NERO_FAIL_DATASETS). "
            "Do not automatically train on every historical fail dataset."
        )

    if args.write and out_root.exists() and any(out_root.iterdir()):
        raise SystemExit(
            f"output directory is not empty: {out_root}; choose a new versioned output path"
        )

    all_results = []
    all_videos = set()
    for name in names:
        dataset_root = root / name
        if not dataset_root.is_dir():
            all_results.append({
                "dataset": name,
                "error": f"dataset directory does not exist: {dataset_root}",
            })
            continue
        try:
            result, videos = convert_dataset(
                dataset_root=dataset_root,
                out_root=out_root,
                target_root=target_root,
                allow_issues=args.allow_issues,
                write=args.write,
                safe_prefix_weight=args.safe_prefix_weight,
            )
            all_results.append(result)
            all_videos.update(videos)
        except Exception as exc:
            all_results.append({"dataset": name, "error": str(exc)})

    manifest = {
        "schema_version": 1,
        "mode": "write" if args.write else "dry_run",
        "source_root": str(root),
        "output_root": str(out_root),
        "target_root_on_113": str(target_root),
        "safe_prefix_weight": float(args.safe_prefix_weight),
        "negative_sample_weight": 1.0,
        "policy": (
            "For Fk, steps 1..k-1 become positive safe-prefix segments; "
            "only step k becomes a negative segment. No frame-level failure "
            "attribution is fabricated."
        ),
        "datasets": all_results,
        "videos_total": len(all_videos),
    }
    if args.write:
        out_root.mkdir(parents=True, exist_ok=True)
        (out_root / "manifest_teleop_fail.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    if any("error" in item for item in all_results):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
