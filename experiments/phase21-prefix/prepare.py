#!/usr/bin/env python3
"""Export stage-labeled NERO teleoperation from the 102 archive to XR-1 JSON."""
import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

FPS = 10
HORIZON = 30
MIN_WINDOW = 8
CAMERAS = ("front", "wrist")
PROMPTS = {
    "weigh": "pick up the object and place it on the scale",
    "temp": "pick up the thermometer and measure the water temperature in the container",
    "wind": "pick up the anemometer and measure the wind speed",
}
EXCLUDED = {
    **{f"nero_{task}_fail_v1": "historical_m5_prefix_source" for task in PROMPTS},
    "nero_weigh_fail_nero_button": "collection_intent_requires_review",
    "nero_wind_fail_xr": "no_recorded_episodes",
}
JOINTS = [f"joint{i}.pos" for i in range(1, 8)] + ["gripper.pos"]
ROW_COLUMNS = [
    "index", "episode_index", "frame_index", "step_index", "action", "observation.state",
]


@dataclass
class Episode:
    dataset: str
    task: str
    episode_id: int
    fail_step: int
    steps: list
    states: list
    actions: list
    media: dict
    digest: str


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def load_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    keys = [(r["dataset"], int(r["episode_index"])) for r in rows]
    require(len(set(keys)) == len(keys), f"duplicate episode keys in {path}")
    return dict(zip(keys, rows))


def integer(value):
    if isinstance(value, list) and len(value) == 1:
        value = value[0]
    require(type(value) is int or isinstance(value, str) and value.isdecimal(), f"invalid integer {value!r}")
    return int(value)


def episode_tables(root):
    import pyarrow.parquet as pq

    indexed = {}
    for path in sorted((root / "meta/episodes").rglob("*.parquet")):
        for row in pq.ParquetFile(path).read().to_pylist():
            key = integer(row["episode_index"])
            require(key not in indexed, f"duplicate episode metadata {root.name}/{key}")
            indexed[key] = row
    require(indexed, f"{root}: missing episode metadata")
    frames = defaultdict(list)
    for path in sorted((root / "data").rglob("*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(columns=ROW_COLUMNS):
            for row in batch.to_pylist():
                frames[integer(row["episode_index"])].append(row)
    require(frames, f"{root}: missing data Parquet")
    return indexed, frames


def media_location(root, info, ep, cam):
    key = f"observation.images.{cam}"
    prefix = f"videos/{key}/"
    path = (root / info["video_path"].format(
        video_key=key, chunk_index=integer(ep[prefix + "chunk_index"]),
        file_index=integer(ep[prefix + "file_index"]),
    )).resolve()
    require(path.is_relative_to(root.resolve()) and path.is_file(), f"missing camera file {path}")
    start = float(ep[prefix + "from_timestamp"]) * FPS
    end = float(ep[prefix + "to_timestamp"]) * FPS
    require(math.isfinite(start) and math.isfinite(end) and start >= 0, f"invalid media timestamps {path}")
    require(abs(start - round(start)) < 1e-3 and abs(end - round(end)) < 1e-3, f"off-grid media timestamps {path}")
    require(round(end) - round(start) == integer(ep["length"]), f"video span differs from episode length: {path}")
    return path, round(start), round(end)


def validate_episode(name, task, eid, row, ep, frames, label, media):
    require(not row["待复核"].strip(), "archive_review: " + row["待复核"])
    fail = int(re.fullmatch(r"F([1-4])", row["结果"]).group(1))
    require(integer(label) == fail, "archive and independent label disagree")
    require(str(ep.get("episode_success")).strip().lower() in {"failure", "false", "0"}, "episode metadata has no failure outcome")
    tasks = ep["tasks"]
    require(isinstance(tasks, list) and tasks and all(
        isinstance(t, str) and " ".join(t.split()) == PROMPTS[task] for t in tasks
    ), f"unexpected recorded task prompt: {tasks!r}")
    frames = sorted(frames, key=lambda f: integer(f["frame_index"]))
    n = len(frames)
    start = integer(ep["dataset_from_index"])
    require(n > 0 and n == integer(ep["length"]) == integer(row["帧数"]), "episode frame counts disagree")
    require(start >= 0 and integer(ep["dataset_to_index"]) == start + n, "invalid global episode span")
    require(all(integer(f["frame_index"]) == i and integer(f["index"]) == start + i for i, f in enumerate(frames)),
            "frame indices are not contiguous")
    steps = [integer(f["step_index"]) for f in frames]
    observed = [steps[0]] + [after for before, after in zip(steps, steps[1:]) if before != after]
    require(observed == list(range(1, fail + 1)), "step sequence does not reach the labeled failure continuously")
    states = [f["observation.state"] for f in frames]
    actions = [f["action"] for f in frames]
    for vector in states + actions:
        require(len(vector) == 8 and all(math.isfinite(v) for v in vector), "invalid joint or gripper vector")
        require(-1e-5 <= vector[7] <= 0.10001, "gripper outside recorded range")
    digest = hashlib.sha256(json.dumps([task, steps, states, actions]).encode()).hexdigest()
    return Episode(name, task, eid, fail, steps, states, actions, media, digest)


def inventory(archive):
    rows = load_csv(archive / "episodes.csv")
    by_dataset = defaultdict(list)
    for (name, eid), row in rows.items():
        require(re.fullmatch(r"nero_(weigh|temp|wind)_fail_[a-z0-9_]+", name), f"unsupported archive dataset {name!r}")
        by_dataset[name].append((eid, row))

    eligible, rejected, excluded, expected_ends = [], [], {}, {}
    fingerprints = set()
    for name, entries in sorted(by_dataset.items()):
        if name in EXCLUDED:
            excluded[name] = {"episode_rows": len(entries), "reason": EXCLUDED[name]}
            continue
        root = archive / name
        task = name.split("_")[1]
        info = read_json(root / "meta/info.json")
        require(info["fps"] == FPS and info["robot_type"] == "nero_follower", f"unexpected robot/FPS in {name}")
        for key in ("action", "observation.state"):
            require(info["features"][key]["names"] == JOINTS, f"unexpected field order in {name}/{key}")
        labels = read_json(archive / "_labels" / f"{name}.json")["failure_types"]
        metadata, frames = episode_tables(root)
        require(set(frames) <= {eid for eid, _ in entries}, f"{name}: data contains episodes absent from the archive index")
        intervals = defaultdict(list)
        bad_media = {}
        episode_media = {}
        for eid, ep in sorted(metadata.items()):
            try:
                media = {cam: media_location(root, info, ep, cam) for cam in CAMERAS}
                require(media["front"][0] != media["wrist"][0], "the two RGB streams resolve to the same file")
            except (KeyError, ValueError, TypeError) as error:
                bad_media[eid] = str(error)
                continue
            for path, start, end in media.values():
                intervals[path].append((start, end))
            episode_media[eid] = media
        for path, spans in intervals.items():
            spans.sort()
            require(all(prev_end <= next_start for (_, prev_end), (next_start, _) in zip(spans, spans[1:])),
                    f"overlapping episode video spans: {path}")
            expected_ends[path] = spans[-1][1]
        for eid, row in sorted(entries):
            try:
                require(row["结果"] in {"F1", "F2", "F3", "F4"}, "no confirmed failure category")
                require(eid not in bad_media, bad_media.get(eid))
                require(eid in episode_media, "missing episode media metadata")
                episode = validate_episode(name, task, eid, row, metadata[eid], frames[eid],
                                           labels[str(eid)], episode_media[eid])
                require(episode.digest not in fingerprints, "duplicate task/step/state/action trajectory")
                fingerprints.add(episode.digest)
                eligible.append(episode)
            except (KeyError, ValueError, TypeError) as error:
                rejected.append({"dataset": name, "episode_index": eid, "reason": str(error)})
    return eligible, rejected, excluded, expected_ends, len(rows)


def partition(episodes, seed, cap):
    groups = defaultdict(list)
    for ep in episodes:
        groups[ep.task, ep.fail_step].append(ep)
    for group in sorted(groups):
        items = sorted(groups[group], key=lambda e: hashlib.sha256(
            f"{seed}:{e.dataset}:{e.episode_id}".encode()).digest())
        held_out = min(len(items) - 1, max(1, round(len(items) * 0.2))) if len(items) >= 5 else 0
        for split, subset in (("heldout", items[:held_out]), ("train", items[held_out:held_out + cap])):
            for episode in subset:
                yield split, episode


def spaced(starts, limit):
    if len(starts) <= limit:
        return starts
    return [starts[(i * (len(starts) - 1)) // (limit - 1)] for i in range(limit)]


def windows(episode, reviewed, weak):
    steps = episode.steps
    fail_start = steps.index(episode.fail_step)
    for stage in range(1, episode.fail_step):
        start = steps.index(stage)
        stage_end = steps.index(stage + 1)
        anchors = range(start, min(stage_end, fail_start - MIN_WINDOW + 1))
        for anchor in spaced(anchors, 6):
            yield "prefix", anchor, min(anchor + HORIZON, fail_start), "preceding_completed_steps"
    if reviewed is not None:
        start, end = int(reviewed["start_frame"]), int(reviewed["end_frame_exclusive"])
        require(reviewed["note"].strip(), "reviewed interval requires an annotation note")
        require(fail_start <= start < end <= len(steps) and end - start >= MIN_WINDOW,
                f"invalid reviewed negative interval [{start},{end}) in {episode.dataset}/{episode.episode_id}")
        for anchor in spaced(range(start, end - MIN_WINDOW + 1, 12), 3):
            yield "negative", anchor, min(anchor + HORIZON, end), "reviewed_interval"
    elif weak:
        for anchor in spaced(range(fail_start, len(steps) - MIN_WINDOW + 1, 12), 3):
            yield "negative", anchor, min(anchor + 12, len(steps)), "stage_only_weak"


def samples_for(episode, split, reviewed, weak):
    for role, first, end, evidence in windows(episode, reviewed, weak):
        uid = f"{episode.dataset}_ep{episode.episode_id:06d}_{role}_{first:06d}"
        yield {
            "split": split, "role": role, "id": uid, "evidence": evidence,
            "episode": episode, "first": first, "end": end,
        }


def export_video(job):
    path, expected_frames, frames, output = job
    probe = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=nb_read_frames,avg_frame_rate,width,height", "-of", "json", str(path),
    ])
    stream, = json.loads(probe)["streams"]
    require(int(stream["nb_read_frames"]) == expected_frames and Fraction(stream["avg_frame_rate"]) == FPS,
            f"{path}: decoded video length/FPS does not match episode metadata: {stream}; expected {expected_frames} frames")
    with TemporaryDirectory(prefix="decode-", dir=output) as temp:
        temp = Path(temp)
        select_path = temp / "select.txt"
        select_path.write_text("select='" + "+".join(f"eq(n,{i})" for i in frames) + "'")
        subprocess.run([
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-xerror", "-threads", "1",
            "-filter_threads", "1", "-i", str(path), "-map", "0:v:0", "-filter_script:v", str(select_path),
            "-an", "-vsync", "0", "-q:v", "2", "-threads:v", "1", str(temp / "%08d.jpg"),
        ], check=True)
        extracted = sorted(temp.glob("*.jpg"))
        require(len(extracted) == len(frames), f"frame extraction incomplete: {path}")
        for index, picked in zip(frames, extracted):
            picked.rename(output / frames[index])


def materialize(staging, output, data, expected_ends, workers):
    from concurrent.futures import ThreadPoolExecutor

    requested = defaultdict(dict)
    for sample in data:
        episode = sample["episode"]
        first, end = sample["first"], sample["end"]
        role, uid, evidence = sample["role"], sample["id"], sample["evidence"]
        images = {}
        for cam, (video, vstart, _) in episode.media.items():
            digest = hashlib.sha256(str(video).encode()).hexdigest()[:20]
            frame = vstart + first
            name = requested[video].setdefault(frame, f"{digest}_{frame:08d}.jpg")
            images[cam] = [{"path": str(output / "media" / name), "start": 0}]
        negative = role == "negative"
        state, action = episode.states[first:end], episode.actions[first:end]
        trajectory = {
            "time": uid, "num_frames": end - first, "effective_steps": end - first, "fps": FPS,
            "trajectory_type": "ongoing", "valid_frames": [0], "is_negative": negative,
            "sample_repeat": 1 if sample["split"] == "heldout" else (4 if negative else 3),
            "sample_weight": {"preceding_completed_steps": 0.8, "reviewed_interval": 0.75, "stage_only_weak": 0.35}[evidence],
            "instruction": {"general": [{"images": ["images.front", "images.wrist"], "conversations": [
                {"from": "human", "value": "<image>\n<image>\n" + PROMPTS[episode.task]},
                {"from": "gpt", "value": ""},
            ]}]},
            "images": images,
            "proprios": {"arm_joint": [x[:7] for x in state], "gripper_pos": [x[7:] for x in state]},
            "actions": {"arm_joint": [x[:7] for x in action], "gripper_pos": [x[7:] for x in action]},
            "source": {
                "dataset": episode.dataset, "episode_index": episode.episode_id, "step_index": episode.steps[first:end],
                "failure_step": episode.fail_step, "window_start": first, "window_end_exclusive": end,
                "evidence": evidence, "episode_digest": episode.digest, "split": sample["split"],
            },
        }
        folder = staging / sample["split"] / role
        folder.mkdir(parents=True, exist_ok=True)
        write_json(folder / f"{uid}.json", trajectory)
    media = staging / "media"
    media.mkdir()
    jobs = [(video, expected_ends[video], dict(sorted(frames.items())), media) for video, frames in requested.items()]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(export_video, jobs):
            pass
    return {"rgb_files_decoded": len(jobs), "rgb_anchor_images": sum(len(job[2]) for job in jobs)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--audit-only", action="store_true", help="check Parquet and episode linkage; skip RGB decoding")
    parser.add_argument("--reviewed-intervals", type=Path)
    parser.add_argument("--weak-stage-negatives", action="store_true", help="allow a separate weak-label ablation")
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--cap-per-task-stage", type=int, default=45)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    require(args.audit_only or args.output is not None, "--output is required for export")
    require(args.cap_per_task_stage > 0 and args.workers > 0, "cap and workers must be positive")
    episodes, rejected, excluded, expected_ends, archive_count = inventory(args.archive.resolve())
    reviewed = load_csv(args.reviewed_intervals) if args.reviewed_intervals else {}
    episode_keys = {(e.dataset, e.episode_id) for e in episodes}
    require(set(reviewed) <= episode_keys, f"review rows refer to ineligible episodes: {sorted(set(reviewed) - episode_keys)}")
    data, splits = [], []
    for split, episode in partition(episodes, args.seed, args.cap_per_task_stage):
        annotation = reviewed.get((episode.dataset, episode.episode_id))
        samples = list(samples_for(episode, split, annotation, args.weak_stage_negatives))
        data.extend(samples)
        splits.append({
            "dataset": episode.dataset, "episode_index": episode.episode_id, "task": episode.task,
            "failure_step": episode.fail_step, "split": split, "digest": episode.digest,
            "prefix_windows": sum(x["role"] == "prefix" for x in samples),
            "negative_windows": sum(x["role"] == "negative" for x in samples),
        })
    counts = Counter(f'{x["split"]}/{x["role"]}/{x["episode"].task}/F{x["episode"].fail_step}/{x["evidence"]}' for x in data)
    report = {
        "archive_rows": archive_count, "archive_csv_sha256": hashlib.sha256((args.archive / "episodes.csv").read_bytes()).hexdigest(),
        "reviewed_intervals_sha256": hashlib.sha256(args.reviewed_intervals.read_bytes()).hexdigest() if args.reviewed_intervals else None,
        "eligible_episodes": len(episodes), "rejected": rejected, "excluded_datasets": excluded,
        "assigned_episodes": len(splits), "episode_splits": splits, "windows_by_group": dict(sorted(counts.items())),
        "seed": args.seed, "cap_per_task_stage": args.cap_per_task_stage, "weak_stage_negatives": args.weak_stage_negatives,
    }
    if args.audit_only:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return
    require(any(x["split"] == "train" and x["role"] == "prefix" for x in data), "no training prefixes passed validation")
    require(all(shutil.which(s) for s in ("ffmpeg", "ffprobe")), "ffmpeg and ffprobe are required for RGB export")
    output = args.output.absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    require(not output.exists() and not output.is_symlink(), f"output already exists: {output}")
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
        staging = Path(temp) / "export"
        staging.mkdir()
        report["video"] = materialize(staging, output, data, expected_ends, args.workers)
        write_json(staging / "report.json", report)
        output.mkdir()  # Atomic reservation prevents replacing a concurrently-created output.
        for item in staging.iterdir():
            if item.name != "report.json":
                item.rename(output / item.name)
        (staging / "report.json").rename(output / "report.json")  # Training requires this completion marker.
    print(f"{output}: {len(splits)} assigned episodes, {len(data)} windows, {len(rejected)} quarantined episode rows")


if __name__ == "__main__":
    main()
