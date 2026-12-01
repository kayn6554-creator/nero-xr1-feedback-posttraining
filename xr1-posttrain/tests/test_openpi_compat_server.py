# Copyright (C) 2026 Xiaomi Corporation.
import msgpack
import numpy as np
import pytest

from scripts.serve_openpi_policy import Packer, image_to_pil, piper_delta_to_absolute, unpackb


def test_openpi_msgpack_numpy_round_trip():
    payload = {
        "state": np.arange(14, dtype=np.float32),
        "images": {"cam_high": np.zeros((3, 8, 12), dtype=np.uint8)},
        "prompt": "pick the cube",
    }

    restored = unpackb(Packer().pack(payload))

    np.testing.assert_array_equal(restored["state"], payload["state"])
    np.testing.assert_array_equal(restored["images"]["cam_high"], payload["images"]["cam_high"])
    assert restored["prompt"] == payload["prompt"]


def test_openpi_msgpack_encoding_matches_reference_schema():
    value = np.arange(6, dtype=np.float32).reshape(2, 3)
    raw = msgpack.unpackb(Packer().pack({"value": value}))

    encoded = raw["value"]
    assert encoded[b"__ndarray__"] is True
    assert encoded[b"dtype"] == value.dtype.str
    assert tuple(encoded[b"shape"]) == value.shape
    assert encoded[b"data"] == value.tobytes()


def test_piper_delta_is_added_to_request_state_without_cumsum():
    state = np.arange(14, dtype=np.float32)
    delta = np.zeros((3, 60), dtype=np.float32)
    delta[0, :7] = 1.0
    delta[1, :7] = 2.0
    delta[2, :7] = 3.0
    delta[:, 8:15] = np.array([10, 20, 30, 40, 50, 60, 70], dtype=np.float32)

    actions = piper_delta_to_absolute(delta, state)

    assert actions.shape == (3, 14)
    np.testing.assert_array_equal(actions[0, :7], state[:7] + 1.0)
    np.testing.assert_array_equal(actions[1, :7], state[:7] + 2.0)
    np.testing.assert_array_equal(actions[2, :7], state[:7] + 3.0)
    expected_right = state[None, 7:] + np.array(
        [10, 20, 30, 40, 50, 60, 70], dtype=np.float32
    )
    np.testing.assert_array_equal(
        actions[:, 7:], np.broadcast_to(expected_right, (3, 7))
    )
    assert actions[1, 0] != actions[0, 0] + delta[1, 0]


def test_image_to_pil_accepts_openpi_chw_rgb_without_swapping_channels():
    image = np.zeros((3, 5, 7), dtype=np.uint8)
    image[0] = 11
    image[1] = 22
    image[2] = 33

    restored = np.asarray(image_to_pil(image, "cam_high"))

    assert restored.shape == (5, 7, 3)
    np.testing.assert_array_equal(restored[0, 0], [11, 22, 33])


def test_image_to_pil_rejects_non_uint8():
    with pytest.raises(ValueError, match="dtype uint8"):
        image_to_pil(np.zeros((3, 5, 7), dtype=np.float32), "cam_high")
