# Copyright (C) 2026 Xiaomi Corporation.
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from mibot.data.datasets.json_dataset import JsonDataset
from mibot.models.VLA.xr1 import xr1
from mibot.models.VLM.qwen3vl import replace_token_embeddings
from mibot.models.runner.base_runner import summarize_diagnostic_batch
from mibot.utils.io import (
    build_action_mask,
    compose_piper_joint_action,
    recover_piper_joint_action,
)


def test_random_mask_prefix_matches_legacy_slice_without_mutating_input():
    model = xr1.__new__(xr1)
    model.prefix_mask_prob = 0.5
    mask = torch.ones(2, 14, 14, dtype=torch.int32)
    original = mask.clone()
    prefix_length = 6
    state_length = 3
    keep_last = 2
    action_start = 1 + state_length
    prefix_end = action_start + prefix_length - keep_last
    suffix_start = action_start + prefix_length

    torch.manual_seed(7)
    random_mask = torch.rand(prefix_length - keep_last) < model.prefix_mask_prob
    expected = mask.clone()
    expected[:, suffix_start:, action_start:prefix_end] *= (~random_mask).int()

    torch.manual_seed(7)
    actual = model._random_mask_prefix(
        mask,
        prefix_length=prefix_length,
        state_length=state_length,
        keep_last=keep_last,
    )

    assert torch.equal(actual, expected)
    assert torch.equal(mask, original)


def test_flow_loss_with_empty_mask_is_finite():
    model = xr1.__new__(xr1)
    model.freq_excluded_dims = [17, 18, 19]
    pred = torch.randn(4, 24, 60, requires_grad=True)
    target = torch.randn_like(pred)
    mask = torch.zeros_like(pred, dtype=torch.int32)

    loss_mse, loss_freq = model.compute_flow_loss(pred, target, mask, torch.ones_like(pred))

    assert loss_mse.item() == 0.0
    assert loss_freq.item() == 0.0
    assert torch.isfinite(loss_mse + loss_freq)
    (loss_mse + loss_freq).backward()
    assert pred.grad is not None


def test_replace_token_embeddings_matches_masked_scatter_forward_and_backward():
    original = torch.randn(1, 7, 5, requires_grad=True)
    replacements = torch.randn(2, 5, requires_grad=True)
    token_mask = torch.tensor([[False, True, False, False, True, False, False]])

    expanded_mask = token_mask.unsqueeze(-1).expand_as(original)
    expected = original.masked_scatter(expanded_mask, replacements)
    actual = replace_token_embeddings(original, token_mask, replacements)
    assert torch.equal(actual, expected)

    upstream = torch.randn_like(actual)
    expected.backward(upstream, retain_graph=True)
    original_grad = original.grad.clone()
    replacement_grad = replacements.grad.clone()
    original.grad = None
    replacements.grad = None
    actual.backward(upstream)

    assert torch.equal(original.grad, original_grad)
    assert torch.equal(replacements.grad, replacement_grad)


def test_replace_token_embeddings_rejects_count_mismatch():
    original = torch.randn(1, 7, 5)
    replacements = torch.randn(2, 5)
    token_mask = torch.tensor([[False, True, False, False, False, False, False]])

    with pytest.raises(ValueError, match="Token/replacement count mismatch"):
        replace_token_embeddings(original, token_mask, replacements)


def test_diagnostic_batch_summary_keeps_metadata_without_tensor_storage():
    batch = {
        "_diagnostic_sample": {
            "dataset_index": torch.tensor([12, 34]),
            "file": ["episode-1.json", "episode-2.json"],
            "frame_index": torch.tensor([56, 78]),
        },
        "input_ids": torch.zeros(1, 5165, dtype=torch.long),
        "action_segments": torch.tensor([[0, 2500], [2500, 5165]]),
    }

    summary = summarize_diagnostic_batch(batch, batch_idx=9)

    assert summary["batch_idx"] == 9
    assert summary["samples"]["dataset_index"] == [12, 34]
    assert summary["tensors"]["input_ids"]["shape"] == [1, 5165]
    assert "values" not in summary["tensors"]["input_ids"]
    assert summary["tensors"]["action_segments"]["values"] == [
        [0, 2500],
        [2500, 5165],
    ]


def test_failure_diagnostics_are_written_as_rank_local_json(tmp_path):
    from tools.train import save_failure_diagnostics

    trainer = SimpleNamespace(global_rank=3, global_step=5584)
    model = SimpleNamespace(_last_diagnostic_batch={"batch_idx": 5084})
    try:
        raise RuntimeError("shape mismatch")
    except RuntimeError as error:
        save_failure_diagnostics(str(tmp_path), trainer, model, error)

    files = list((tmp_path / "diagnostics").glob("failure-step5584-rank3-*.json"))
    assert len(files) == 1
    payload = json.loads(files[0].read_text(encoding="utf-8"))
    assert payload["global_step"] == 5584
    assert payload["rank"] == 3
    assert payload["exception_message"] == "shape mismatch"
    assert payload["last_batch"] == {"batch_idx": 5084}
    assert "RuntimeError: shape mismatch" in payload["traceback"]


def test_global_step_progress_uses_max_steps_even_with_unknown_dataloader_length():
    from tools.train import GlobalStepTQDMProgressBar

    progress = GlobalStepTQDMProgressBar()
    progress._trainer = SimpleNamespace(
        max_steps=24500,
        max_epochs=1000,
        num_training_batches=float("inf"),
    )

    assert progress.total_train_batches == 24500


def test_global_step_progress_initializes_from_resumed_step_without_epoch_start():
    from tools.train import GlobalStepTQDMProgressBar

    trainer = SimpleNamespace(
        global_step=15000,
        max_steps=24500,
        max_epochs=1000,
        num_training_batches=float("inf"),
    )
    progress = GlobalStepTQDMProgressBar()
    progress._trainer = trainer
    bar = MagicMock()
    progress.train_progress_bar = bar

    progress._reset_to_global_step(trainer)

    bar.reset.assert_called_once_with(total=24500)
    assert bar.initial == 15000
    assert bar.n == 15000
    bar.set_description.assert_called_once_with("Training")


def test_flow_loss_without_full_horizon_has_zero_frequency_loss():
    model = xr1.__new__(xr1)
    model.freq_excluded_dims = [17, 18, 19]
    pred = torch.randn(4, 30, 60, requires_grad=True)
    target = torch.randn_like(pred)
    mask = torch.zeros_like(pred, dtype=torch.int32)
    mask[:, :5] = 1

    loss_mse, loss_freq = model.compute_flow_loss(pred, target, mask, torch.ones_like(pred))

    assert torch.isfinite(loss_mse)
    assert loss_freq.item() == 0.0
    (loss_mse + loss_freq).backward()
    assert pred.grad is not None


def test_invalid_trajectory_masks_only_real_steps():
    dataset = JsonDataset.__new__(JsonDataset)
    dataset.action_length = 30

    mask = dataset._mask({"trajectory_type": "invalid"}, steps=3)

    np.testing.assert_array_equal(mask[:3], np.ones(3, dtype=np.int32))
    np.testing.assert_array_equal(mask[3:], np.zeros(27, dtype=np.int32))


def test_piper_joint_layout_uses_only_fourteen_action_slots():
    mask = build_action_mask(30, action_layout="piper_joint")

    assert mask.shape == (30, 60)
    assert mask.sum() == 30 * 14
    np.testing.assert_array_equal(mask[:, 0:7], 1)
    np.testing.assert_array_equal(mask[:, 8:15], 1)
    np.testing.assert_array_equal(mask[:, 7], 0)
    np.testing.assert_array_equal(mask[:, 15:], 0)


def test_piper_joint_delta_round_trip():
    length = 3
    left_joint = np.full((length, 6), 0.1, dtype=np.float32)
    right_joint = np.full((length, 6), -0.2, dtype=np.float32)
    left_gripper = np.full((length, 1), 0.3, dtype=np.float32)
    right_gripper = np.full((length, 1), -0.4, dtype=np.float32)
    action = compose_piper_joint_action(
        left_joint,
        left_gripper,
        right_joint,
        right_gripper,
        action_length=length,
    )
    state = {
        "left_arm_joint": np.arange(6, dtype=np.float32),
        "right_arm_joint": np.arange(6, dtype=np.float32) + 10,
        "left_gripper_pos": np.array([0.5], dtype=np.float32),
        "right_gripper_pos": np.array([0.6], dtype=np.float32),
    }

    targets = recover_piper_joint_action(action, state)

    np.testing.assert_allclose(
        targets["left_arm_joint"],
        np.broadcast_to(state["left_arm_joint"] + 0.1, (length, 6)),
    )
    np.testing.assert_allclose(
        targets["right_arm_joint"],
        np.broadcast_to(state["right_arm_joint"] - 0.2, (length, 6)),
    )
    np.testing.assert_allclose(targets["left_gripper_pos"], np.full((length, 1), 0.8))
    np.testing.assert_allclose(targets["right_gripper_pos"], np.full((length, 1), 0.2))


def test_step_bounded_samples_are_deterministic_and_not_a_sorted_prefix():
    dataset = JsonDataset.__new__(JsonDataset)
    dataset.files = ["a.json", "b.json"]
    dataset.max_samples = 3
    dataset.finite_epoch = False
    dataset._read_json = lambda _: {"num_frames": 4}

    first = dataset._samples()
    second = dataset._samples()

    assert first == second
    assert first != [
        {"file": "a.json", "frame_index": 0},
        {"file": "a.json", "frame_index": 1},
        {"file": "a.json", "frame_index": 2},
    ]
