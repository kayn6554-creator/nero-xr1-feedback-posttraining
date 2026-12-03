import json

import pytest

from mibot.data.datamodule.phase21_datamodule import GlobalNegativeBatchSampler


class FakeJsonDataset:
    def __init__(self, files):
        self.files = [str(path) for path in files]
        self.params = {"train_datasets": {}}
        self._length = 0
        for path in self.files:
            meta = json.loads(open(path, encoding="utf-8").read())
            frames = meta.get("valid_frames")
            count = len(frames) if frames is not None else int(meta["num_frames"])
            self._length += count * int(meta.get("sample_repeat", 1))

    def __len__(self):
        return self._length


def write_meta(path, num_frames, is_negative, sample_weight=1.0, sample_weights=None):
    meta = {
        "num_frames": num_frames,
        "is_negative": is_negative,
        "sample_weight": sample_weight,
        "sample_repeat": 1,
    }
    if sample_weights is not None:
        meta["sample_weights"] = sample_weights
    path.write_text(json.dumps(meta), encoding="utf-8")


def test_every_global_microbatch_has_one_negative_and_rotates_rank(tmp_path):
    positive = tmp_path / "positive.json"
    negative = tmp_path / "negative.json"
    write_meta(positive, 64, False, sample_weight=1.0)
    write_meta(negative, 8, True, sample_weight=1.0)
    dataset = FakeJsonDataset([positive, negative])

    samplers = [
        GlobalNegativeBatchSampler(
            dataset,
            local_batch_size=4,
            negatives_per_global_batch=1,
            num_replicas=4,
            rank=rank,
            seed=123,
        )
        for rank in range(4)
    ]
    rank_indices = [list(iter(sampler)) for sampler in samplers]
    num_batches = samplers[0].num_batches
    negative_set = set(samplers[0].negative_indices)

    assert all(len(indices) == num_batches * 4 for indices in rank_indices)
    negative_ranks = []
    for batch_index in range(num_batches):
        counts = []
        for rank in range(4):
            local = rank_indices[rank][batch_index * 4:(batch_index + 1) * 4]
            counts.append(sum(index in negative_set for index in local))
        assert sum(counts) == 1
        negative_rank = counts.index(1)
        negative_ranks.append(negative_rank)
        assert counts == [1 if rank == negative_rank else 0 for rank in range(4)]
    assert negative_ranks == [batch_index % 4 for batch_index in range(num_batches)]


def test_sampler_rejects_nonuniform_negative_sample_weights(tmp_path):
    positive = tmp_path / "positive.json"
    negative = tmp_path / "negative.json"
    write_meta(positive, 16, False)
    write_meta(negative, 2, True, sample_weights=[1.0, 0.8])
    dataset = FakeJsonDataset([positive, negative])

    with pytest.raises(ValueError, match="constant negative sample_weight"):
        GlobalNegativeBatchSampler(
            dataset,
            local_batch_size=4,
            negatives_per_global_batch=1,
            num_replicas=4,
            rank=0,
        )
