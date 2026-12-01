#!/usr/bin/env python3
"""Convert explicitly selected single-Piper LeRobot v3 datasets to XR-1 JSON.

The source videos remain read-only and are referenced by absolute path. A
black missing-wrist video is generated per source video file because each
recording contains only car and one wrist camera. Normalization statistics are
computed separately by process_data.py --stats-only from this output.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import tempfile

import imageio.v2 as imageio
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


EXPECTED_NAMES = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "gripper"]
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
    parser.add_argument("--gripper-open", type=float, default=0.07)
    parser.add_argument("--max-episodes-per-source", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def read_tables(paths):
    tables = [pq.read_table(path) for path in sorted(paths)]
    if not tables:
        raise ValueError("no parquet files found")
    return tables[0] if len(tables) == 1 else pa.concat_tables(tables, promote_options="default")


def validate_source(root: Path, gripper_open: float):
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    if info.get("codebase_version") != "v3.0" or info.get("robot_type") != "piper_single":
        raise ValueError(f"{root}: expected LeRobot v3.0 piper_single")
    if float(info.get("fps", 0)) != 10.0:
        raise ValueError(f"{root}: expected 10 Hz, got {info.get('fps')}")
    for key in ("observation.state", "action"):
        feature = info.get("features", {}).get(key, {})
        if feature.get("shape") != [7] or feature.get("names") != EXPECTED_NAMES:
            raise ValueError(f"{root}: unexpected {key} feature: {feature}")
    cameras = set(info.get("features", {}))
    expected_cameras = {"observation.images.cam_car", "observation.images.cam_arm"}
    if not expected_cameras.issubset(cameras):
        raise ValueError(f"{root}: missing cameras {sorted(expected_cameras - cameras)}")

    data = read_tables((root / "data").rglob("*.parquet"))
    episodes = read_tables((root / "meta/episodes").rglob("*.parquet"))
    state = np.asarray(data["observation.state"].to_pylist(), dtype=np.float32)
    action = np.asarray(data["action"].to_pylist(), dtype=np.float32)
    if state.shape != action.shape or state.shape[1:] != (7,):
        raise ValueError(f"{root}: state/action shapes differ: {state.shape}, {action.shape}")
    if not np.isfinite(state).all() or not np.isfinite(action).all():
        raise ValueError(f"{root}: state/action contains NaN or Inf")
    raw_gripper = np.concatenate([state[:, 6], action[:, 6]])
    # The recordings contain sub-millimetre zero-point noise; values are
    # clipped after scaling. A 5% lower / 10% upper window still catches a
    # wrong unit or an already-normalized [0, 1] source.
    if raw_gripper.min() < -gripper_open * 0.05 or raw_gripper.max() > gripper_open * 1.1:
        raise ValueError(
            f"{root}: gripper range [{raw_gripper.min()}, {raw_gripper.max()}] "
            f"is incompatible with --gripper-open={gripper_open}"
        )
    return info, data, episodes, state, action


def source_video(info, root: Path, video_key: str, chunk: int, file_index: int):
    relative = info["video_path"].format(
        video_key=video_key, chunk_index=chunk, file_index=file_index
    )
    path = (root / relative).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def validate_episodes(root, info, rows, state, action):
    fps = float(info["fps"])
    for row in rows:
        start = int(row["dataset_from_index"])
        stop = int(row["dataset_to_index"])
        length = int(row["length"])
        if stop - start != length:
            raise ValueError(f"{root}: inconsistent episode bounds for {row['episode_index']}")
        error = (
            float(np.max(np.abs(action[start : stop - 1] - state[start + 1 : stop])))
            if length > 1 else 0.0
        )
        if error > 1e-6:
            raise ValueError(f"{root}: episode {row['episode_index']} next-state error={error}")
        for video_key in ("observation.images.cam_car", "observation.images.cam_arm"):
            prefix = f"videos/{video_key}"
            chunk = int(row[f"{prefix}/chunk_index"])
            file_index = int(row[f"{prefix}/file_index"])
            begin = float(row[f"{prefix}/from_timestamp"])
            end = float(row[f"{prefix}/to_timestamp"])
            duration_frames = int(round((end - begin) * fps))
            if duration_frames != length:
                raise ValueError(
                    f"{root}: episode {row['episode_index']} {video_key} "
                    f"covers {duration_frames} frames, expected {length}"
                )
            source_video(info, root, video_key, chunk, file_index)


def write_black_video(path: Path, frame_count: int, height: int, width: int, fps: float):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(path, fps=fps, codec="libx264", macro_block_size=16)
    black = np.zeros((height, width, 3), dtype=np.uint8)
    try:
        for _ in range(frame_count):
            writer.append_data(black)
    finally:
        writer.close()


def empty_pose_arrays(length: int):
    zeros3 = np.zeros((length, 3), dtype=np.float32).tolist()
    identity = np.broadcast_to(np.eye(3, dtype=np.float32).reshape(1, 9), (length, 9)).tolist()
    return zeros3, identity


def episode_json(
    instruction,
    length,
    ego,
    wrist,
    black,
    ego_start,
    wrist_start,
    black_start,
    arm_side,
    source_state,
    source_action,
):
    zeros6 = np.zeros((length, 6), dtype=np.float32).tolist()
    zeros1 = np.zeros((length, 1), dtype=np.float32).tolist()
    zeros3, identity = empty_pose_arrays(length)
    if arm_side not in {"left", "right"}:
        raise ValueError(f"arm_side must be left or right, got {arm_side!r}")
    source_joint_state = source_state[:, :6].tolist()
    source_gripper_state = source_state[:, 6:7].tolist()
    source_joint_action = source_action[:, :6].tolist()
    source_gripper_action = source_action[:, 6:7].tolist()
    is_left = arm_side == "left"
    left_joint_state = source_joint_state if is_left else zeros6
    left_gripper_state = source_gripper_state if is_left else zeros1
    right_joint_state = zeros6 if is_left else source_joint_state
    right_gripper_state = zeros1 if is_left else source_gripper_state
    left_joint_action = source_joint_action if is_left else zeros6
    left_gripper_action = source_gripper_action if is_left else zeros1
    right_joint_action = zeros6 if is_left else source_joint_action
    right_gripper_action = zeros1 if is_left else source_gripper_action
    left_wrist_path = wrist if is_left else black
    right_wrist_path = black if is_left else wrist
    left_wrist_start = wrist_start if is_left else black_start
    right_wrist_start = black_start if is_left else wrist_start
    return {
        "trajectory_type": "success",
        "time": "lerobot-v3",
        "num_frames": length,
        "instruction": {
            "general": [
                {
                    "images": [
                        "observations.ego",
                        "observations.wrist_left",
                        "observations.wrist_right",
                    ],
                    "conversations": [
                        {"from": "human", "value": PROMPT_PREFIX + instruction},
                        {"from": "gpt", "value": ""},
                    ],
                }
            ]
        },
        "observations": {
            "ego": [{"path": str(ego), "start": ego_start, "crop_bbox": None}],
            "wrist_left": [{"path": str(left_wrist_path), "start": left_wrist_start, "crop_bbox": None}],
            "wrist_right": [{"path": str(right_wrist_path), "start": right_wrist_start, "crop_bbox": None}],
        },
        "proprios": {
            "left_ee_pos": zeros3,
            "left_ee_rotm": identity,
            "left_arm_joint": left_joint_state,
            "left_gripper_pos": left_gripper_state,
            "right_ee_pos": zeros3,
            "right_ee_rotm": identity,
            "right_arm_joint": right_joint_state,
            "right_gripper_pos": right_gripper_state,
            "waist_pos": zeros1,
        },
        "actions": {
            "left_ee_pos": zeros3,
            "left_ee_rotm": identity,
            "left_arm_joint": left_joint_action,
            "left_gripper_pos": left_gripper_action,
            "right_ee_pos": zeros3,
            "right_ee_rotm": identity,
            "right_arm_joint": right_joint_action,
            "right_gripper_pos": right_gripper_action,
            "waist_pos": zeros1,
            "base_vel": zeros3,
        },
    }


def main():
    args = parse_args()
    if args.gripper_open <= 0:
        raise SystemExit("--gripper-open must be positive")
    manifest_path = Path(args.manifest).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    selected = [entry for entry in manifest.get("datasets", []) if entry.get("enabled")]
    if not selected:
        raise SystemExit("manifest selects no datasets; enable at least one explicitly")

    audited = []
    total_episodes = total_frames = 0
    for entry in selected:
        root = Path(entry["path"]).resolve()
        arm_side = str(entry.get("arm", "")).strip()
        if arm_side not in {"left", "right"}:
            raise SystemExit(f"{root}: set arm to exactly 'left' or 'right'")
        instruction = str(entry.get("instruction", "")).strip()
        if not instruction or instruction.startswith("REPLACE WITH"):
            raise SystemExit(f"{root}: provide the exact natural-language instruction")
        info, data, episodes, state, action = validate_source(root, args.gripper_open)
        rows = episodes.to_pylist()
        if args.max_episodes_per_source > 0:
            rows = rows[: args.max_episodes_per_source]
        audited.append((entry, root, info, data, rows, state, action))
        total_episodes += len(rows)
        validate_episodes(root, info, rows, state, action)
        total_frames += sum(int(row["length"]) for row in rows)
        print(
            f"[stage2-data] {root.name}: episodes={len(rows)}, "
            f"frames={sum(int(row['length']) for row in rows)}, fps={info['fps']}"
        )
    print(f"[stage2-data] selected total: episodes={total_episodes}, frames={total_frames}")
    if args.dry_run:
        return

    destination = Path(args.dst).resolve()
    if destination.exists():
        raise SystemExit(f"destination already exists; refusing to overwrite: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{destination.name}-tmp-", dir=destination.parent))
    report = {"manifest": str(manifest_path), "gripper_open": args.gripper_open, "sources": []}
    output_index = 0
    try:
        for entry, root, info, data, rows, state, action in audited:
            fps = float(info["fps"])
            height, width, _ = info["features"]["observation.images.cam_car"]["shape"]
            black_files = {}
            source_report = {
                "path": str(root),
                "instruction": entry["instruction"],
                "arm": entry["arm"],
                "episodes": 0,
                "frames": 0,
            }
            for row in rows:
                start_index = int(row["dataset_from_index"])
                stop_index = int(row["dataset_to_index"])
                length = int(row["length"])
                if stop_index - start_index != length:
                    raise ValueError(f"{root}: inconsistent episode bounds for {row['episode_index']}")
                source_state = state[start_index:stop_index].copy()
                source_action = action[start_index:stop_index].copy()
                error = (
                    float(np.max(np.abs(source_action[:-1] - source_state[1:])))
                    if length > 1 else 0.0
                )
                if error > 1e-6:
                    raise ValueError(f"{root}: episode {row['episode_index']} next-state error={error}")
                source_state[:, 6] = np.clip(
                    source_state[:, 6] / args.gripper_open, 0.0, 1.0
                )
                source_action[:, 6] = np.clip(
                    source_action[:, 6] / args.gripper_open, 0.0, 1.0
                )

                camera = {}
                for short_name, video_key in (
                    ("ego", "observation.images.cam_car"),
                    ("wrist", "observation.images.cam_arm"),
                ):
                    prefix = f"videos/{video_key}"
                    chunk = int(row[f"{prefix}/chunk_index"])
                    file_index = int(row[f"{prefix}/file_index"])
                    from_timestamp = float(row[f"{prefix}/from_timestamp"])
                    to_timestamp = float(row[f"{prefix}/to_timestamp"])
                    duration_frames = int(round((to_timestamp - from_timestamp) * fps))
                    if duration_frames != length:
                        raise ValueError(
                            f"{root}: episode {row['episode_index']} {video_key} "
                            f"covers {duration_frames} frames, expected {length}"
                        )
                    camera[short_name] = {
                        "path": source_video(info, root, video_key, chunk, file_index),
                        "start": int(round(from_timestamp * fps)),
                        "chunk": chunk,
                        "file_index": file_index,
                    }

                # The synthetic missing-wrist stream follows the ego stream's
                # file and timing. The real wrist stream retains its own
                # independently audited index and is mapped by manifest arm.
                chunk = camera["ego"]["chunk"]
                file_index = camera["ego"]["file_index"]
                start_frame = camera["ego"]["start"]
                key = (chunk, file_index)
                black_name = (
                    f"{root.name}-chunk{chunk:03d}-file{file_index:03d}-missing-wrist-black.mp4"
                )
                black = destination / "videos" / black_name
                black_files[key] = max(black_files.get(key, 0), start_frame + length)

                chunk_dir = temporary / "data" / f"chunk-{output_index // 1000:04d}"
                chunk_dir.mkdir(parents=True, exist_ok=True)
                payload = episode_json(
                    entry["instruction"],
                    length,
                    camera["ego"]["path"],
                    camera["wrist"]["path"],
                    black,
                    camera["ego"]["start"],
                    camera["wrist"]["start"],
                    start_frame,
                    entry["arm"],
                    source_state,
                    source_action,
                )
                (chunk_dir / f"episode_{output_index:07d}.json").write_text(
                    json.dumps(payload, ensure_ascii=False), encoding="utf-8"
                )
                output_index += 1
                source_report["episodes"] += 1
                source_report["frames"] += length
            for (chunk, file_index), frames in black_files.items():
                black = temporary / "videos" / (
                    f"{root.name}-chunk{chunk:03d}-file{file_index:03d}-missing-wrist-black.mp4"
                )
                write_black_video(black, frames, height, width, fps)
            report["sources"].append(source_report)
        report["total_episodes"] = total_episodes
        report["total_frames"] = total_frames
        (temporary / "conversion_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temporary.replace(destination)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    print(f"[stage2-data] wrote {destination}")


if __name__ == "__main__":
    main()
