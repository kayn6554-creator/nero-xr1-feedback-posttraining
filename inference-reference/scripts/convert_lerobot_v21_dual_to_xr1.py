#!/usr/bin/env python3
"""Build XR-1 JSON indices from dual-Piper LeRobot v2.1 datasets.

The source dataset is immutable: parquet and videos are audited and referenced
in place.  Piper gripper positions are converted from physical travel to the
0..1 convention used by the Stage 1 checkpoint; arm joints remain radians.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import tempfile

import imageio.v2 as imageio
import numpy as np
import pyarrow.parquet as pq


PROMPT_PREFIX = (
    "The following observations are captured from multiple views.\n"
    "# Ego View\n<image>\n"
    "# Left-Wrist View\n<image>\n"
    "# Right-Wrist View\n<image>\n"
    "Generate robot actions for the task:\n"
)
XR1_CAMERA_KEYS = ("ego", "wrist_left", "wrist_right")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--dst", required=True)
    parser.add_argument("--max-episodes-per-source", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--skip-video-decode",
        action="store_true",
        help="Check video paths but do not decode every frame.",
    )
    return parser.parse_args()


def jsonl(path: Path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def episode_path(root: Path, info: dict, template_key: str, episode_index: int, **extra):
    relative = info[template_key].format(
        episode_index=episode_index,
        episode_chunk=episode_index // int(info["chunks_size"]),
        **extra,
    )
    path = (root / relative).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def decode_video(path: Path, expected_frames: int):
    count = 0
    reader = imageio.get_reader(path, "ffmpeg")
    try:
        for _ in reader:
            count += 1
    finally:
        reader.close()
    if count != expected_frames:
        raise ValueError(f"{path}: decoded {count} frames, expected {expected_frames}")


def validate_manifest_entry(item: dict):
    required = {"path", "robot_type", "gripper_open", "camera_map", "instruction_map"}
    missing = sorted(required - set(item))
    if missing:
        raise ValueError(f"manifest entry is missing {missing}: {item.get('path', '<unknown>')}")
    if item["robot_type"] != "piper_dual":
        raise ValueError(f"{item['path']}: robot_type must be 'piper_dual'")
    if float(item["gripper_open"]) <= 0:
        raise ValueError(f"{item['path']}: gripper_open must be positive")
    camera_map = item["camera_map"]
    if set(camera_map) != set(XR1_CAMERA_KEYS):
        raise ValueError(
            f"{item['path']}: camera_map keys must be {list(XR1_CAMERA_KEYS)}, "
            f"got {sorted(camera_map)}"
        )
    overrides = item.get("instruction_map_by_parent_full_episode", {})
    if not isinstance(overrides, dict):
        raise ValueError(
            f"{item['path']}: instruction_map_by_parent_full_episode must be an object"
        )
    for parent, mapping in overrides.items():
        try:
            parent_index = int(parent)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{item['path']}: invalid parent_full_episode override {parent!r}"
            ) from exc
        if parent_index < 0 or not isinstance(mapping, dict):
            raise ValueError(
                f"{item['path']}: invalid instruction override for parent {parent!r}"
            )


def validate_info(root: Path, item: dict):
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    if info.get("codebase_version") != "v2.1":
        raise ValueError(f"{root}: expected LeRobot v2.1")
    if info.get("robot_type") != item["robot_type"]:
        raise ValueError(
            f"{root}: robot_type={info.get('robot_type')!r}, "
            f"expected {item['robot_type']!r}"
        )
    if float(info.get("fps", 0)) != 10.0:
        raise ValueError(f"{root}: expected 10 Hz")
    for key in ("observation.state", "action"):
        feature = info.get("features", {}).get(key, {})
        if feature.get("dtype") != "float32" or feature.get("shape") != [14]:
            raise ValueError(f"{root}: unexpected {key} feature: {feature}")
    missing = [
        source_key
        for source_key in item["camera_map"].values()
        if source_key not in info.get("features", {})
    ]
    if missing:
        raise ValueError(f"{root}: missing cameras {missing}")
    return info


def conversion_metadata(root: Path):
    path = root / "conversion_report.json"
    if not path.is_file():
        return {}
    report = json.loads(path.read_text(encoding="utf-8"))
    return {
        int(row["output_episode"]): row
        for row in report.get("episode_mapping", [])
    }


def normalize_grippers(values: np.ndarray, gripper_open: float, context: str):
    values = np.asarray(values, dtype=np.float32).copy()
    grippers = values[:, [6, 13]]
    lower = -0.06 * gripper_open
    upper = 1.05 * gripper_open
    minimum = float(grippers.min())
    maximum = float(grippers.max())
    if minimum < lower or maximum > upper:
        raise ValueError(
            f"{context}: raw gripper range [{minimum}, {maximum}] is outside "
            f"[{lower}, {upper}] for gripper_open={gripper_open}"
        )
    values[:, [6, 13]] = np.clip(grippers / gripper_open, 0.0, 1.0)
    return values


def canonical_instruction(item: dict, original: str, parent_full_episode: int | None):
    if original in set(item.get("exclude_instructions", [])):
        return None
    mapping = dict(item["instruction_map"])
    if parent_full_episode is not None:
        mapping.update(
            item.get("instruction_map_by_parent_full_episode", {}).get(
                str(parent_full_episode), {}
            )
        )
    if original not in mapping:
        raise ValueError(
            f"{item['path']}: instruction has no canonical mapping: {original!r}"
        )
    canonical = str(mapping[original]).strip()
    if not canonical:
        raise ValueError(f"{item['path']}: empty canonical instruction for {original!r}")
    return canonical


def audit_episode(
    root: Path,
    info: dict,
    item: dict,
    row: dict,
    task_by_index: dict,
    decode_videos: bool,
    source_info: dict,
):
    index = int(row["episode_index"])
    length = int(row["length"])
    tasks = row.get("tasks", [])
    if length <= 0 or len(tasks) != 1 or not str(tasks[0]).strip():
        raise ValueError(f"{root}: episode {index} must have frames and exactly one prompt")
    original_instruction = str(tasks[0])
    instruction = canonical_instruction(
        item,
        original_instruction,
        source_info["parent_full_episode"],
    )
    if instruction is None:
        return None

    parquet = episode_path(root, info, "data_path", index)
    table = pq.read_table(
        parquet,
        columns=["observation.state", "action", "episode_index", "frame_index", "task_index"],
    )
    state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
    action = np.asarray(table["action"].to_pylist(), dtype=np.float32)
    episode_indices = np.asarray(table["episode_index"].to_pylist(), dtype=np.int64)
    frame_indices = np.asarray(table["frame_index"].to_pylist(), dtype=np.int64)
    task_indices = np.asarray(table["task_index"].to_pylist(), dtype=np.int64)
    if state.shape != (length, 14) or action.shape != (length, 14):
        raise ValueError(f"{parquet}: state/action shapes are {state.shape}/{action.shape}")
    if not np.isfinite(state).all() or not np.isfinite(action).all():
        raise ValueError(f"{parquet}: state/action contains NaN or Inf")
    if not np.all(episode_indices == index):
        raise ValueError(f"{parquet}: episode_index column does not equal {index}")
    if not np.array_equal(frame_indices, np.arange(length)):
        raise ValueError(f"{parquet}: frame_index is not contiguous from zero")
    unique_tasks = np.unique(task_indices)
    if len(unique_tasks) != 1 or task_by_index.get(int(unique_tasks[0])) != original_instruction:
        raise ValueError(
            f"{parquet}: task_index does not resolve to episode prompt {original_instruction!r}"
        )
    next_error = (
        float(np.abs(action[:-1] - state[1:]).max(initial=0)) if length > 1 else 0.0
    )
    if next_error > 1e-6:
        raise ValueError(f"{parquet}: action[t] != state[t+1], max error={next_error}")

    gripper_open = float(item["gripper_open"])
    state = normalize_grippers(state, gripper_open, str(parquet))
    action = normalize_grippers(action, gripper_open, str(parquet))
    videos = {
        xr1_key: episode_path(
            root,
            info,
            "video_path",
            index,
            video_key=source_key,
        )
        for xr1_key, source_key in item["camera_map"].items()
    }
    if decode_videos:
        for path in videos.values():
            decode_video(path, length)
    return instruction, state, action, videos


def zeros(length: int, width: int):
    return np.zeros((length, width), dtype=np.float32).tolist()


def payload(
    prompt: str,
    state: np.ndarray,
    action: np.ndarray,
    videos: dict,
    source: dict,
):
    length = len(state)
    zeros3 = zeros(length, 3)
    identity = np.broadcast_to(
        np.eye(3, dtype=np.float32).reshape(1, 9), (length, 9)
    ).tolist()
    return {
        "trajectory_type": "success",
        "time": "lerobot-v2.1-piper-dual",
        "num_frames": length,
        "source": source,
        "instruction": {
            "general": [{
                "images": [
                    "observations.ego",
                    "observations.wrist_left",
                    "observations.wrist_right",
                ],
                "conversations": [
                    {"from": "human", "value": PROMPT_PREFIX + prompt},
                    {"from": "gpt", "value": ""},
                ],
            }]
        },
        "observations": {
            key: [{"path": str(videos[key]), "start": 0, "crop_bbox": None}]
            for key in XR1_CAMERA_KEYS
        },
        "proprios": {
            "left_ee_pos": zeros3,
            "left_ee_rotm": identity,
            "left_arm_joint": state[:, :6].tolist(),
            "left_gripper_pos": state[:, 6:7].tolist(),
            "right_ee_pos": zeros3,
            "right_ee_rotm": identity,
            "right_arm_joint": state[:, 7:13].tolist(),
            "right_gripper_pos": state[:, 13:14].tolist(),
            "waist_pos": zeros(length, 1),
        },
        "actions": {
            "left_ee_pos": zeros3,
            "left_ee_rotm": identity,
            "left_arm_joint": action[:, :6].tolist(),
            "left_gripper_pos": action[:, 6:7].tolist(),
            "right_ee_pos": zeros3,
            "right_ee_rotm": identity,
            "right_arm_joint": action[:, 7:13].tolist(),
            "right_gripper_pos": action[:, 13:14].tolist(),
            "waist_pos": zeros(length, 1),
            "base_vel": zeros3,
        },
    }


def source_fields(root: Path, row: dict, metadata: dict):
    index = int(row["episode_index"])
    relation = metadata.get(index, {})
    collection = str(relation.get("source_collection", "unknown"))
    source_episode = int(relation.get("source_episode", index))
    parent = relation.get("parent_full_episode")
    if parent is None and collection == "full":
        parent = source_episode
    return {
        "dataset": root.name,
        "lerobot_episode_index": index,
        "source_episode": source_episode,
        "parent_full_episode": None if parent is None else int(parent),
        "collection": collection,
    }


def main():
    args = parse_args()
    manifest_path = Path(args.manifest).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = [item for item in manifest.get("datasets", []) if item.get("enabled")]
    if not entries:
        raise SystemExit("manifest selects no datasets")
    for item in entries:
        validate_manifest_entry(item)

    audited = []
    total_frames = 0
    total_skipped = 0
    for item in entries:
        root = Path(item["path"]).resolve()
        info = validate_info(root, item)
        task_by_index = {
            int(task["task_index"]): str(task["task"])
            for task in jsonl(root / "meta/tasks.jsonl")
        }
        rows = jsonl(root / "meta/episodes.jsonl")
        if args.max_episodes_per_source > 0:
            rows = rows[: args.max_episodes_per_source]
        relations = conversion_metadata(root)
        source = []
        for row in rows:
            source_info = source_fields(root, row, relations)
            audited_episode = audit_episode(
                root,
                info,
                item,
                row,
                task_by_index,
                not args.skip_video_decode,
                source_info,
            )
            if audited_episode is None:
                total_skipped += 1
                continue
            source.append((row, *audited_episode, source_info))
        frames = sum(int(row["length"]) for row, *_ in source)
        total_frames += frames
        audited.append((root, item, source))
        print(
            f"[dual-v21] {root.name}: episodes={len(source)}, "
            f"frames={frames}, excluded={len(rows) - len(source)}"
        )
    print(
        f"[dual-v21] total: episodes={sum(len(source) for _, _, source in audited)}, "
        f"frames={total_frames}, excluded={total_skipped}"
    )
    if args.dry_run:
        return

    destination = Path(args.dst).resolve()
    if destination.exists():
        raise SystemExit(f"destination already exists; refusing to overwrite: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{destination.name}-tmp-", dir=destination.parent))
    report = {
        "manifest": str(manifest_path),
        "format": "LeRobot v2.1 dual-Piper references",
        "sources": [],
    }
    output_index = 0
    try:
        for root, item, source in audited:
            source_report = {
                "path": str(root),
                "gripper_open": float(item["gripper_open"]),
                "episodes": len(source),
                "frames": 0,
            }
            for row, prompt, state, action, videos, source_info in source:
                chunk = temporary / "data" / f"chunk-{output_index // 1000:04d}"
                chunk.mkdir(parents=True, exist_ok=True)
                output = payload(prompt, state, action, videos, source_info)
                (chunk / f"episode_{output_index:07d}.json").write_text(
                    json.dumps(output, ensure_ascii=False), encoding="utf-8"
                )
                source_report["frames"] += int(row["length"])
                output_index += 1
            report["sources"].append(source_report)
        report.update(
            total_episodes=output_index,
            total_frames=total_frames,
            excluded_episodes=total_skipped,
        )
        (temporary / "conversion_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temporary.replace(destination)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    print(f"[dual-v21] wrote {destination}")


if __name__ == "__main__":
    main()
