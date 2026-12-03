"""Phase 2.1 data module with one negative anchor per global microbatch.

The original DistributedSampler shuffles all anchors independently. With only
about 4% negative anchors, many global microbatches contain no negative sample,
and the optimizer's gradient-accumulation window sees a highly variable
negative denominator.

This sampler creates each global microbatch with exactly one negative anchor
and fills the remaining slots with positive anchors. The negative rank rotates
between microbatches, so with 4 ranks and accumulate_grad_batches=4 each rank
receives one negative microbatch per optimizer step. Negative sample weights
must be constant (the converter and existing rollout negatives both use 1.0),
which makes the KTO denominator constant across the accumulation window.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.utils.data import ConcatDataset, DataLoader, DistributedSampler

from mmengine import DATASETS

from mibot.data.datamodule.base_datamodule import BaseDataModule


def _read_trajectory(dataset: Any, path: str) -> dict:
    reader = getattr(dataset, "_read_json", None)
    if callable(reader):
        return reader(path)
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _dwell_config(dataset: Any):
    value = getattr(dataset, "dwell_keep", None)
    if value:
        return value
    params = getattr(dataset, "params", None)
    if params is not None:
        train_cfg = params.get("train_datasets", {})
        if hasattr(train_cfg, "get"):
            return train_cfg.get("dwell_keep")
        return getattr(train_cfg, "dwell_keep", None)
    return None


def _sample_weight(meta: dict, frame_index: int) -> float:
    per_frame = meta.get("sample_weights")
    if per_frame is not None:
        if frame_index >= len(per_frame):
            raise ValueError(
                f"sample_weights shorter than num_frames for {meta.get('time', '<unknown>')}"
            )
        return float(per_frame[frame_index])
    return float(meta.get("sample_weight", 1.0))


def collect_sample_labels(dataset: Any) -> tuple[list[int], list[int], list[float]]:
    """Reconstruct JsonDataset's sample ordering and label every anchor.

    The handoff does not vendor JsonDataset itself. Its checked-in source patch
    establishes the ordering: files in dataset.files; valid_frames or
    dwell-filtered frame indices; then the frame list repeated sample_repeat
    times. Prefer the live samples list when that implementation exposes it.
    """
    if isinstance(dataset, ConcatDataset):
        raise TypeError(
            "Phase21DataModule expects one JsonDataset, not ConcatDataset/replay_dataset"
        )

    records: list[tuple[str, int]] = []
    exposed = getattr(dataset, "samples", None)
    if exposed is None:
        exposed = getattr(dataset, "source_samples", None)

    if exposed is not None:
        for sample in exposed:
            if not isinstance(sample, dict):
                raise TypeError("JsonDataset samples must be dictionaries")
            path = str(sample.get("file", sample.get("path", "")))
            if not path:
                raise KeyError("sample is missing its trajectory file path")
            frame = int(sample.get("frame_index", sample.get("frame", -1)))
            if frame < 0:
                raise ValueError(f"invalid frame index in sample: {sample}")
            records.append((path, frame))
    else:
        files = getattr(dataset, "files", None)
        if not files:
            raise RuntimeError(
                "Cannot reconstruct JsonDataset anchors: expected dataset.samples "
                "or dataset.files"
            )
        dwell_enabled = bool(_dwell_config(dataset))
        dwell_filter = getattr(dataset, "_dwell_keep_mask", None)
        if dwell_enabled and not callable(dwell_filter):
            raise RuntimeError(
                "dwell_keep is configured but JsonDataset._dwell_keep_mask is unavailable"
            )
        for raw_path in files:
            path = str(raw_path)
            meta = _read_trajectory(dataset, path)
            count = int(meta["num_frames"])
            valid = meta.get("valid_frames")
            if valid is not None:
                frames = [int(index) for index in valid]
            else:
                keep = dwell_filter(path, count) if dwell_enabled else None
                frames = [
                    index for index in range(count)
                    if keep is None or bool(keep[index])
                ]
            repeat = int(meta.get("sample_repeat", 1))
            if repeat < 1:
                raise ValueError(f"sample_repeat must be >=1 in {path}")
            for _ in range(repeat):
                records.extend((path, frame) for frame in frames)

    if len(records) != len(dataset):
        raise RuntimeError(
            "Reconstructed Phase 2.1 anchor count does not match JsonDataset: "
            f"reconstructed={len(records)}, len(dataset)={len(dataset)}. "
            "Do not train until the live JsonDataset sample ordering is inspected."
        )

    cache: dict[str, dict] = {}
    positives: list[int] = []
    negatives: list[int] = []
    negative_weights: list[float] = []
    for index, (path, frame) in enumerate(records):
        meta = cache.get(path)
        if meta is None:
            meta = _read_trajectory(dataset, path)
            cache[path] = meta
        weight = _sample_weight(meta, frame)
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError(f"invalid sample weight {weight} at {path} frame {frame}")
        if bool(meta.get("is_negative", False)):
            negatives.append(index)
            negative_weights.append(weight)
        else:
            positives.append(index)

    if not positives:
        raise RuntimeError("Phase 2.1 training set contains no positive anchors")
    if not negatives:
        raise RuntimeError("Phase 2.1 training set contains no negative anchors")
    if max(negative_weights) - min(negative_weights) > 1e-6:
        raise ValueError(
            "Phase 2.1 balanced sampling requires a constant negative sample_weight "
            "so gradient accumulation has a fixed KTO denominator; "
            f"observed range [{min(negative_weights)}, {max(negative_weights)}]"
        )
    return positives, negatives, negative_weights


class GlobalNegativeBatchSampler(DistributedSampler):
    """DistributedSampler whose every synchronized global batch has K negatives."""

    def __init__(
        self,
        dataset,
        local_batch_size: int,
        negatives_per_global_batch: int = 1,
        num_replicas: int | None = None,
        rank: int | None = None,
        seed: int = 42,
    ):
        super().__init__(
            dataset,
            num_replicas=num_replicas,
            rank=rank,
            shuffle=True,
            seed=seed,
            drop_last=False,
        )
        self.local_batch_size = int(local_batch_size)
        self.negatives_per_global_batch = int(negatives_per_global_batch)
        self.global_batch_size = self.local_batch_size * self.num_replicas
        if self.local_batch_size < 2:
            raise ValueError("local_batch_size must be >=2")
        if not 1 <= self.negatives_per_global_batch < self.global_batch_size:
            raise ValueError("negatives_per_global_batch must be in [1, global_batch_size-1]")
        if self.negatives_per_global_batch > self.local_batch_size:
            raise ValueError("negative samples assigned to one rank cannot exceed local_batch_size")

        self.positive_indices, self.negative_indices, self.negative_weights = (
            collect_sample_labels(dataset)
        )
        positive_slots = self.global_batch_size - self.negatives_per_global_batch
        self.num_batches = max(
            math.ceil(len(self.positive_indices) / positive_slots),
            math.ceil(len(self.negative_indices) / self.negatives_per_global_batch),
        )
        if self.num_batches <= 0:
            raise RuntimeError("Phase 2.1 sampler has no batches")

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        pos_order = torch.tensor(self.positive_indices)[
            torch.randperm(len(self.positive_indices), generator=generator)
        ].tolist()
        neg_order = torch.tensor(self.negative_indices)[
            torch.randperm(len(self.negative_indices), generator=generator)
        ].tolist()

        pos_cursor = 0
        neg_cursor = 0
        local_output: list[int] = []
        for batch_index in range(self.num_batches):
            negative_rank = batch_index % self.num_replicas
            for rank_index in range(self.num_replicas):
                negative_count = (
                    self.negatives_per_global_batch if rank_index == negative_rank else 0
                )
                positive_count = self.local_batch_size - negative_count
                local_batch = []
                for _ in range(positive_count):
                    local_batch.append(pos_order[pos_cursor % len(pos_order)])
                    pos_cursor += 1
                for _ in range(negative_count):
                    local_batch.append(neg_order[neg_cursor % len(neg_order)])
                    neg_cursor += 1

                permutation = torch.randperm(len(local_batch), generator=generator).tolist()
                local_batch = [local_batch[index] for index in permutation]
                if rank_index == self.rank:
                    local_output.extend(local_batch)

        return iter(local_output)

    def __len__(self):
        return self.num_batches * self.local_batch_size


@DATASETS.register_module()
class Phase21DataModule(BaseDataModule):
    """BaseDataModule with global negative-balanced distributed microbatches."""

    def train_dataloader(self) -> DataLoader:
        if self.train_set is None:
            self.setup("fit")
        if isinstance(self.train_set, ConcatDataset):
            raise TypeError("Phase 2.1 does not support replay_dataset/ConcatDataset yet")

        sampler = GlobalNegativeBatchSampler(
            self.train_set,
            local_batch_size=self.batch_size,
            negatives_per_global_batch=int(
                self.params.train_datasets.get("negatives_per_global_batch", 1)
            ),
            seed=int(self.params.get("sampler_seed", 42)),
        )
        expected_world_size = int(
            self.params.train_datasets.get("expected_world_size", 4)
        )
        if sampler.num_replicas != expected_world_size:
            raise RuntimeError(
                f"Phase 2.1 expects world_size={expected_world_size}, "
                f"but sampler detected {sampler.num_replicas}. "
                "The 1/16 negative ratio and rank rotation were designed for four GPUs."
            )
        expected_accumulation = int(
            self.params.train_datasets.get("expected_accumulate_grad_batches", 4)
        )
        trainer = getattr(self, "trainer", None)
        actual_accumulation = getattr(trainer, "accumulate_grad_batches", None)
        if actual_accumulation is not None and actual_accumulation != expected_accumulation:
            raise RuntimeError(
                f"Phase 2.1 expects accumulate_grad_batches={expected_accumulation}, "
                f"but Trainer uses {actual_accumulation}"
            )
        workers = int(os.environ.get("XR1_NUM_WORKERS", 8))
        rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        if rank == 0:
            print(
                "[Phase2.1 sampler] "
                f"positive={len(sampler.positive_indices)} "
                f"negative={len(sampler.negative_indices)} "
                f"global_batch={sampler.global_batch_size} "
                f"negative_per_global_batch={sampler.negatives_per_global_batch} "
                f"microbatches_per_epoch={sampler.num_batches}",
                flush=True,
            )

        kwargs = dict(
            dataset=self.train_set,
            batch_size=self.batch_size,
            sampler=sampler,
            drop_last=True,
            num_workers=workers,
            collate_fn=self.collate_fn,
            pin_memory=True,
        )
        if workers > 0:
            kwargs.update(prefetch_factor=4, persistent_workers=True)
        return DataLoader(**kwargs)
