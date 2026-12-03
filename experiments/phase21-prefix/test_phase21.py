"""Synthetic 102 archive round-trip and four-rank CPU objective checks."""
from contextlib import contextmanager
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

from flow_feedback import physical_error_delta, reduce_feedback, reference_forward
from prepare import JOINTS, PROMPTS


def test_worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=4)
    try:
        layer = torch.nn.Linear(1, 1, bias=False)
        layer.weight.data.fill_(0.27)
        policy = DistributedDataParallel(layer)
        samples = [[], [1.0], [2.0, 3.0], []][rank]
        weights = torch.tensor([[], [0.25], [1.0, 0.7], []][rank])
        deltas = policy(torch.tensor(samples).reshape(-1, 1)).flatten()
        loss, metrics = reduce_feedback(deltas, weights, 2.0, 1)
        loss.backward()
        ref_weight = torch.tensor(0.27, requires_grad=True)
        ref_weights = torch.tensor([0.25, 1.0, 0.7])
        single = (torch.sigmoid(-2 * ref_weight * torch.tensor([1.0, 2.0, 3.0])) * ref_weights).sum() / ref_weights.sum()
        single.backward()
        torch.testing.assert_close(loss, single)
        torch.testing.assert_close(layer.weight.grad.flatten()[0], ref_weight.grad)
        assert metrics["kto_negative_count"].item() == 3
        assert metrics["kto_active_ranks"].item() == 2

        policy.zero_grad(set_to_none=True)
        empty = policy(torch.empty(0, 1)).flatten()
        loss, metrics = reduce_feedback(empty, torch.empty(0), 2.0, 1)
        loss.backward()
        assert loss.item() == layer.weight.grad.item() == metrics["kto_negative_count"].item() == 0
    finally:
        dist.destroy_process_group()


class ToyAdapter(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(2.0), requires_grad=False)
        self.adapter = torch.nn.Parameter(torch.tensor(1.0))
        self.dropout = torch.nn.Dropout()
        self.enabled = True

    @contextmanager
    def disable_adapter(self):
        self.enabled = False
        try:
            yield
        finally:
            self.enabled = True

    def forward(self):
        return self.weight + (self.adapter if self.enabled else 0)


class FeedbackTests(unittest.TestCase):
    def test_four_rank_gradient_algebra(self):
        values = torch.tensor([1.0, 2.0, 3.0])
        weights = torch.tensor([0.25, 1.0, 0.7])
        combined = torch.tensor(0.27, requires_grad=True)
        delta = combined * values
        numerator = (torch.sigmoid(-2 * delta) * weights).sum()
        normalizer = weights.sum()
        expected = numerator / normalizer
        expected.backward()
        stats = torch.stack((numerator.detach(), normalizer, (delta.detach() * weights).sum(),
                             torch.tensor(3.0), torch.tensor(2.0)))
        gradients = []
        with patch.object(dist, "is_initialized", return_value=True), patch.object(dist, "get_world_size", return_value=4):
            for span in (slice(0, 0), slice(0, 1), slice(1, 3), slice(3, 3)):
                parameter = torch.tensor(0.27, requires_grad=True)
                with patch.object(dist, "all_reduce", side_effect=lambda tensor, **_: tensor.copy_(stats)):
                    loss, metrics = reduce_feedback(parameter * values[span], weights[span], 2.0, 1)
                loss.backward()
                torch.testing.assert_close(loss, expected)
                self.assertEqual(metrics["kto_negative_count"].item(), 3)
                gradients.append(parameter.grad)
        torch.testing.assert_close(torch.stack(gradients).mean(), combined.grad)

    @unittest.skipUnless(os.environ.get("NERO_RUN_GLOO_TEST") == "1", "requires a local Gloo socket")
    def test_four_rank_weighted_mean(self):
        with TemporaryDirectory() as temp:
            mp.spawn(test_worker, args=(str(Path(temp) / "gloo"),), nprocs=4, join=True)

    def test_mask_and_gradient(self):
        pred = torch.full((2, 3, 60), 0.25, requires_grad=True)
        target = torch.zeros_like(pred)
        reference = torch.full_like(pred, 0.5, requires_grad=True)
        mask = torch.ones_like(pred)
        mask[0, -1] = 0
        mask[1] = 0
        delta, valid = physical_error_delta(pred, reference, target, mask)
        loss, _ = reduce_feedback(delta, valid.float(), 2.0, 1)
        loss.backward()
        self.assertLess(pred.grad[0, 0, 0].item(), 0)
        self.assertEqual(pred.grad[..., 8:].abs().sum().item(), 0)
        self.assertEqual(pred.grad[0, -1].abs().sum().item(), 0)
        self.assertEqual(pred.grad[1].abs().sum().item(), 0)
        self.assertIsNone(reference.grad)

    def test_reference_disables_adapter_restores_modes_and_freezes_base(self):
        model = ToyAdapter().train()
        model.dropout.eval()
        initial_weight = model.weight.detach().clone()
        with reference_forward(model):
            output = model()
            self.assertEqual(output.item(), 2.0)
            self.assertFalse(output.requires_grad)
            self.assertFalse(model.training)
        self.assertTrue(model.training)
        self.assertFalse(model.dropout.training)
        self.assertEqual(model().item(), 3.0)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        model().backward()
        optimizer.step()
        torch.testing.assert_close(model.weight, initial_weight)
        self.assertIsNone(model.weight.grad)
        with self.assertRaises(RuntimeError):
            with reference_forward(torch.nn.Linear(1, 1)):
                pass


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires ffmpeg/ffprobe")
class ArchiveTests(unittest.TestCase):
    def test_f3_roundtrip_with_episode_holdout_and_reviewed_interval(self):
        with TemporaryDirectory() as temp:
            archive = Path(temp) / "raw"
            output = Path(temp) / "export"
            dataset = "nero_temp_fail_xr_test_2"
            root = archive / dataset
            (archive / "_labels").mkdir(parents=True)
            (root / "meta/episodes").mkdir(parents=True)
            (root / "data").mkdir()
            (root / "meta/info.json").write_text(json.dumps({
                "fps": 10, "robot_type": "nero_follower",
                "features": {key: {"names": JOINTS} for key in ("action", "observation.state")},
                "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
            }))
            (archive / "_labels" / f"{dataset}.json").write_text(json.dumps({
                "failure_types": {str(i): 3 for i in range(6)},
            }))
            metadata, frames, archive_rows = [], [], []
            for episode in range(6):
                start = episode * 36
                ep = {
                    "episode_index": episode, "length": 36, "tasks": [PROMPTS["temp"]],
                    "dataset_from_index": start, "dataset_to_index": start + 36, "episode_success": "failure",
                }
                for cam in ("front", "wrist"):
                    stem = f"videos/observation.images.{cam}/"
                    ep.update({stem + "chunk_index": 0, stem + "file_index": 0,
                               stem + "from_timestamp": start / 10, stem + "to_timestamp": (start + 36) / 10})
                metadata.append(ep)
                archive_rows.append({
                    "dataset": dataset, "episode_index": episode, "结果": "F3", "帧数": 36,
                    "待复核": "" if episode < 5 else "synthetic conflict",
                })
                for frame in range(36):
                    vector = [episode / 100 + frame / 1000] * 7 + [0.03]
                    frames.append({"index": start + frame, "episode_index": episode, "frame_index": frame,
                                   "step_index": 1 + frame // 12, "observation.state": vector, "action": vector})
            pq.write_table(pa.Table.from_pylist(frames), root / "data/00.parquet")
            pq.write_table(pa.Table.from_pylist(metadata), root / "meta/episodes/00.parquet")
            with (archive / "episodes.csv").open("w", newline="", encoding="utf-8-sig") as file:
                writer = csv.DictWriter(file, fieldnames=list(archive_rows[0]))
                writer.writeheader()
                writer.writerows(archive_rows)
            for cam in ("front", "wrist"):
                video = root / f"videos/observation.images.{cam}/chunk-000/file-000.mp4"
                video.parent.mkdir(parents=True)
                subprocess.run([
                    "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=64x48:rate=10",
                    "-frames:v", str(len(frames)), "-c:v", "libx264", "-threads", "1", str(video),
                ], check=True)
            annotations = Path(temp) / "intervals.csv"
            annotations.write_text(f"dataset,episode_index,start_frame,end_frame_exclusive,note\n{dataset},0,25,35,reviewed\n")
            subprocess.run([
                sys.executable, str(Path(__file__).with_name("prepare.py")), "--archive", str(archive),
                "--output", str(output), "--reviewed-intervals", str(annotations), "--weak-stage-negatives",
            ], check=True)
            report = json.loads((output / "report.json").read_text())
            self.assertEqual(report["eligible_episodes"], 5)
            self.assertEqual(len(report["rejected"]), 1)
            self.assertEqual(sum(item["split"] == "heldout" for item in report["episode_splits"]), 1)
            checked_negative = False
            for path in output.glob("*/*/*.json"):
                trajectory = json.loads(path.read_text())
                source = trajectory["source"]
                self.assertEqual(len(source["step_index"]), trajectory["effective_steps"])
                self.assertEqual(source["split"], path.parent.parent.name)
                for camera in ("front", "wrist"):
                    self.assertTrue(Path(trajectory["images"][camera][0]["path"]).is_file())
                if trajectory["is_negative"]:
                    self.assertEqual(set(source["step_index"]), {3})
                    self.assertGreaterEqual(source["window_start"], 24)
                    if source["episode_index"] == 0:
                        self.assertEqual(source["window_start"], 25)
                        self.assertEqual(source["window_end_exclusive"], 35)
                        checked_negative = True
                else:
                    self.assertLessEqual(source["window_end_exclusive"], 24)
                    self.assertNotIn(3, source["step_index"])
            self.assertTrue(checked_negative)


if __name__ == "__main__":
    unittest.main()
