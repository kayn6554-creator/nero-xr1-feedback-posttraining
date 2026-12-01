#!/usr/bin/env python3
"""Build XR-1 JSON indices from the two audited Piper LeRobot v2.1 datasets.

The converter does not copy or transcode parquet/video data. It validates the
14-D [left_7, zero_right_7] records and the three per-episode videos, then
writes small XR-1 JSON trajectories containing absolute joint targets. The
XR-1 piper_joint loader performs future_action-current_state, preserving its
delta-joint training semantics.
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


CAMERAS = (
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
)
PROMPT_PREFIX = (
    "The following observations are captured from multiple views.\n"
    "# Ego View\n<image>\n"
    "# Left-Wrist View\n<image>\n"
    "# Right-Wrist View\n<image>\n"
    "Generate robot actions for the task:\n"
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--dst", required=True)
    parser.add_argument("--max-episodes-per-source", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--skip-video-decode",
        action="store_true",
        help="Only check video paths. The default decodes every frame and verifies black right wrist.",
    )
    return parser.parse_args()


def jsonl(path: Path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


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


def decode_video(path: Path, expected_frames: int, require_black: bool):
    count = 0
    maximum = 0
    reader = imageio.get_reader(path, "ffmpeg")
    try:
        for frame in reader:
            count += 1
            if require_black:
                maximum = max(maximum, int(frame.max()))
    finally:
        reader.close()
    if count != expected_frames:
        raise ValueError(f"{path}: decoded {count} frames, expected {expected_frames}")
    if require_black and maximum != 0:
        raise ValueError(f"{path}: right-wrist maximum pixel is {maximum}, expected 0")


def validate_info(root: Path):
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    if info.get("codebase_version") != "v2.1" or info.get("robot_type") != "piper_single":
        raise ValueError(f"{root}: expected LeRobot v2.1 piper_single")
    if float(info.get("fps", 0)) != 10.0:
        raise ValueError(f"{root}: expected 10 Hz")
    for key in ("observation.state", "action"):
        feature = info.get("features", {}).get(key, {})
        if feature.get("dtype") != "float32" or feature.get("shape") != [14]:
            raise ValueError(f"{root}: unexpected {key} feature: {feature}")
    missing = [key for key in CAMERAS if key not in info.get("features", {})]
    if missing:
        raise ValueError(f"{root}: missing cameras {missing}")
    return info


def audit_episode(root: Path, info: dict, row: dict, decode_videos: bool):
    index = int(row["episode_index"])
    length = int(row["length"])
    tasks = row.get("tasks", [])
    if len(tasks) != 1 or not str(tasks[0]).strip():
        raise ValueError(f"{root}: episode {index} must have exactly one prompt")
    parquet = episode_path(root, info, "data_path", index)
    table = pq.read_table(parquet, columns=["observation.state", "action"])
    state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
    action = np.asarray(table["action"].to_pylist(), dtype=np.float32)
    if state.shape != (length, 14) or action.shape != (length, 14):
        raise ValueError(f"{parquet}: state/action shapes are {state.shape}/{action.shape}")
    if not np.isfinite(state).all() or not np.isfinite(action).all():
        raise ValueError(f"{parquet}: state/action contains NaN or Inf")
    right_max = max(
        float(np.abs(state[:, 7:]).max(initial=0)),
        float(np.abs(action[:, 7:]).max(initial=0)),
    )
    if right_max != 0.0:
        raise ValueError(f"{parquet}: right state/action max abs is {right_max}, expected 0")
    gripper = np.concatenate((state[:, [6, 13]], action[:, [6, 13]]))
    if float(gripper.min()) < 0.0 or float(gripper.max()) > 1.0:
        raise ValueError(f"{parquet}: gripper is outside [0,1]")
    next_error = (
        float(np.abs(action[:-1] - state[1:]).max(initial=0)) if length > 1 else 0.0
    )
    if next_error > 1e-6:
        raise ValueError(f"{parquet}: action[t] != state[t+1], max error={next_error}")

    videos = {
        key: episode_path(root, info, "video_path", index, video_key=key) for key in CAMERAS
    }
    if decode_videos:
        for key, path in videos.items():
            decode_video(path, length, require_black=key.endswith("cam_right_wrist"))
    return str(tasks[0]), state, action, videos


def zeros(length: int, width: int):
    return np.zeros((length, width), dtype=np.float32).tolist()


def payload(prompt: str, state: np.ndarray, action: np.ndarray, videos: dict):
    length = len(state)
    zeros3 = zeros(length, 3)
    identity = np.broadcast_to(np.eye(3, dtype=np.float32).reshape(1, 9), (length, 9)).tolist()
    return {
        "trajectory_type": "success",
        "time": "lerobot-v2.1",
        "num_frames": length,
        "instruction": {
            "general": [{
                "images": ["observations.ego", "observations.wrist_left", "observations.wrist_right"],
                "conversations": [
                    {"from": "human", "value": PROMPT_PREFIX + prompt},
                    {"from": "gpt", "value": ""},
                ],
            }]
        },
        "observations": {
            "ego": [{"path": str(videos[CAMERAS[0]]), "start": 0, "crop_bbox": None}],
            "wrist_left": [{"path": str(videos[CAMERAS[1]]), "start": 0, "crop_bbox": None}],
            "wrist_right": [{"path": str(videos[CAMERAS[2]]), "start": 0, "crop_bbox": None}],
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


def main():
    args = parse_args()
    manifest_path = Path(args.manifest).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = [item for item in manifest.get("datasets", []) if item.get("enabled")]
    if not entries:
        raise SystemExit("manifest selects no datasets")
    for item in entries:
        if item.get("arm") != "left":
            raise SystemExit(f"{item.get('path')}: audited v2.1 data must declare arm='left'")

    audited = []
    total_frames = 0
    for item in entries:
        root = Path(item["path"]).resolve()
        info = validate_info(root)
        rows = jsonl(root / "meta/episodes.jsonl")
        if args.max_episodes_per_source > 0:
            rows = rows[: args.max_episodes_per_source]
        source = []
        for row in rows:
            source.append((row, *audit_episode(root, info, row, not args.skip_video_decode)))
        frames = sum(int(row["length"]) for row, *_ in source)
        total_frames += frames
        audited.append((root, source))
        print(f"[stage2-v21] {root.name}: episodes={len(source)}, frames={frames}")
    print(f"[stage2-v21] total: episodes={sum(len(x) for _, x in audited)}, frames={total_frames}")
    if args.dry_run:
        return

    destination = Path(args.dst).resolve()
    if destination.exists():
        raise SystemExit(f"destination already exists; refusing to overwrite: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{destination.name}-tmp-", dir=destination.parent))
    report = {"manifest": str(manifest_path), "format": "LeRobot v2.1 references", "sources": []}
    output_index = 0
    try:
        for root, source in audited:
            source_report = {"path": str(root), "episodes": len(source), "frames": 0}
            for row, prompt, state, action, videos in source:
                chunk = temporary / "data" / f"chunk-{output_index // 1000:04d}"
                chunk.mkdir(parents=True, exist_ok=True)
                (chunk / f"episode_{output_index:07d}.json").write_text(
                    json.dumps(payload(prompt, state, action, videos), ensure_ascii=False),
                    encoding="utf-8",
                )
                source_report["frames"] += int(row["length"])
                output_index += 1
            report["sources"].append(source_report)
        report.update(total_episodes=output_index, total_frames=total_frames)
        (temporary / "conversion_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temporary.replace(destination)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    print(f"[stage2-v21] wrote {destination}")


if __name__ == "__main__":
    main()
