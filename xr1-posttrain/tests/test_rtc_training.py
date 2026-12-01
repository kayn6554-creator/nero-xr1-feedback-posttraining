from unittest.mock import patch

import pytest

from mibot.models.VLA.xr1 import xr1


def model(**kwargs):
    # Test the actual constructor/sampler without loading the 5B model or weights.
    with patch.object(xr1, '_build_model', return_value=None):
        return xr1(**kwargs)


def test_rtc6_config_samples_future_prefix_up_to_six():
    m = model(async_train=True, async_prefix_max=6)
    with patch('random.random', return_value=0.), patch('random.randint', return_value=6) as draw:
        assert m._sample_training_prefix_length() == 6
        draw.assert_called_once_with(1, 6)


def test_unconditioned_samples_are_kept_for_initial_bootstrap():
    m = model(async_train=True, async_prefix_max=6)
    with patch('random.random', return_value=.9), patch('random.randint') as draw:
        assert m._sample_training_prefix_length() == 0
        draw.assert_not_called()


def test_sync_training_does_not_sample_a_prefix():
    m = model(async_train=False)
    with patch('random.random') as draw:
        assert m._sample_training_prefix_length() == 0
        draw.assert_not_called()


@pytest.mark.parametrize('value', [0, -1, 30, 1.5, True])
def test_bad_prefix_limit_is_rejected_before_model_loading(value):
    with pytest.raises(ValueError, match='async_prefix_max'):
        model(async_prefix_max=value)
