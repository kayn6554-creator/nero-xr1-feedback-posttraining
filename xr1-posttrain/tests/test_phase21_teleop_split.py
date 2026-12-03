import importlib.util
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[2] / "data-preparation" / "prepare_teleop_fail_data.py"
SPEC = importlib.util.spec_from_file_location("prepare_teleop_fail_data", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


@pytest.mark.parametrize(
    "fail_type,steps,expected",
    [
        (1, [1, 1, 1], [(1, 0, 3, True)]),
        (2, [1, 1, 2, 2], [(1, 0, 2, False), (2, 2, 4, True)]),
        (3, [1, 2, 2, 3, 3], [(1, 0, 1, False), (2, 1, 3, False), (3, 3, 5, True)]),
        (4, [1, 2, 3, 3, 4], [(1, 0, 1, False), (2, 1, 2, False), (3, 2, 4, False), (4, 4, 5, True)]),
    ],
)
def test_failure_step_is_negative_and_completed_prefix_is_positive(fail_type, steps, expected):
    assert MODULE.split_step_segments(steps, fail_type) == expected


@pytest.mark.parametrize(
    "steps,fail_type",
    [
        ([1, 3], 3),
        ([1, 2, 1], 2),
        ([1, 2, 3, 4], 3),
        ([0, 1], 1),
    ],
)
def test_invalid_or_post_failure_steps_are_rejected(steps, fail_type):
    with pytest.raises(ValueError):
        MODULE.split_step_segments(steps, fail_type)
