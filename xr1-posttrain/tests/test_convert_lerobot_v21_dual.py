import json
from pathlib import Path
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from scripts import convert_lerobot_v21_dual_to_xr1 as converter


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )


def make_dataset(root: Path):
    camera_keys = (
        "observation.images.cam_head",
        "observation.images.cam_left",
        "observation.images.cam_right",
    )
    features = {
        "observation.state": {"dtype": "float32", "shape": [14]},
        "action": {"dtype": "float32", "shape": [14]},
    }
    features.update({key: {"dtype": "video", "shape": [2, 3, 3]} for key in camera_keys})
    info = {
        "codebase_version": "v2.1",
        "robot_type": "piper_dual",
        "fps": 10,
        "chunks_size": 1000,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": features,
    }
    (root / "meta").mkdir(parents=True)
    (root / "meta/info.json").write_text(json.dumps(info), encoding="utf-8")
    write_jsonl(root / "meta/tasks.jsonl", [{"task": "raw_task", "task_index": 0}])
    write_jsonl(
        root / "meta/episodes.jsonl",
        [{"episode_index": 0, "length": 2, "tasks": ["raw_task"]}],
    )
    state = np.zeros((2, 14), dtype=np.float32)
    state[:, 0] = [0.1, 0.2]
    state[:, 7] = [0.3, 0.4]
    state[:, 6] = [-0.004, 0.04]
    state[:, 13] = [0.08, 0.02]
    action = np.vstack((state[1], state[1]))
    table = pa.table(
        {
            "observation.state": state.tolist(),
            "action": action.tolist(),
            "episode_index": [0, 0],
            "frame_index": [0, 1],
            "task_index": [0, 0],
        }
    )
    parquet = root / "data/chunk-000/episode_000000.parquet"
    parquet.parent.mkdir(parents=True)
    pq.write_table(table, parquet)
    for camera in camera_keys:
        video = root / f"videos/chunk-000/{camera}/episode_000000.mp4"
        video.parent.mkdir(parents=True)
        video.touch()
    (root / "conversion_report.json").write_text(
        json.dumps(
            {
                "episode_mapping": [{
                    "output_episode": 0,
                    "source_episode": 7,
                    "parent_full_episode": 7,
                    "source_collection": "task_1",
                }]
            }
        ),
        encoding="utf-8",
    )


def test_normalize_grippers_keeps_joints_and_clips_collection_tolerance():
    values = np.arange(28, dtype=np.float32).reshape(2, 14)
    values[:, 6] = [-0.004, 0.04]
    values[:, 13] = [0.08, 0.084]
    output = converter.normalize_grippers(values, 0.08, "test")

    np.testing.assert_allclose(output[:, 0:6], values[:, 0:6])
    np.testing.assert_allclose(output[:, 7:13], values[:, 7:13])
    np.testing.assert_allclose(output[:, 6], [0.0, 0.5])
    np.testing.assert_allclose(output[:, 13], [1.0, 1.0])


def test_converter_writes_dual_arm_payload_and_canonical_instruction(tmp_path, monkeypatch):
    source = tmp_path / "dual"
    make_dataset(source)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "datasets": [{
                    "enabled": True,
                    "path": str(source),
                    "robot_type": "piper_dual",
                    "gripper_open": 0.08,
                    "camera_map": {
                        "ego": "observation.images.cam_head",
                        "wrist_left": "observation.images.cam_left",
                        "wrist_right": "observation.images.cam_right",
                    },
                    "instruction_map": {"raw_task": "Default test instruction."},
                    "instruction_map_by_parent_full_episode": {
                        "7": {"raw_task": "Use both arms for the test task."}
                    },
                    "exclude_instructions": [],
                }]
            }
        ),
        encoding="utf-8",
    )
    destination = tmp_path / "xr1"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "convert_lerobot_v21_dual_to_xr1.py",
            "--manifest",
            str(manifest),
            "--dst",
            str(destination),
            "--skip-video-decode",
        ],
    )

    converter.main()

    output = json.loads(
        (destination / "data/chunk-0000/episode_0000000.json").read_text(
            encoding="utf-8"
        )
    )
    prompt = output["instruction"]["general"][0]["conversations"][0]["value"]
    assert prompt.endswith("Use both arms for the test task.")
    assert output["proprios"]["left_gripper_pos"] == [[0.0], [0.5]]
    assert output["proprios"]["right_gripper_pos"] == [[1.0], [0.25]]
    np.testing.assert_allclose(
        output["proprios"]["right_arm_joint"],
        [[0.3, 0.0, 0.0, 0.0, 0.0, 0.0], [0.4, 0.0, 0.0, 0.0, 0.0, 0.0]],
    )
    assert output["source"] == {
        "dataset": "dual",
        "lerobot_episode_index": 0,
        "source_episode": 7,
        "parent_full_episode": 7,
        "collection": "task_1",
    }
