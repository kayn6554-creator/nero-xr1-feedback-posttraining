import numpy as np
import pytest
import torch

from scripts.serve_openpi_policy import (
    XR1OpenPIPolicy, piper_absolute_to_normalized_prefix, piper_delta_to_absolute,
)
from mibot.utils.io import ACTION_EPS


def test_absolute_prefix_is_reanchored_to_current_request_state_and_stats():
    old_state = np.arange(14, dtype=np.float32)
    current = old_state + .7
    targets = old_state[None] + np.arange(5, dtype=np.float32)[:, None] * .1
    mean = np.full((30, 60), .2, dtype=np.float32)
    std = np.full((30, 60), 2., dtype=np.float32)
    normalized = piper_absolute_to_normalized_prefix(targets, current, mean, std)
    delta = normalized * (std[:5] + ACTION_EPS) + mean[:5]
    np.testing.assert_allclose(piper_delta_to_absolute(delta, current), targets, atol=1e-6)
    np.testing.assert_allclose(delta[:, :7], targets[:, :7] - current[:7], atol=1e-6)


@pytest.mark.parametrize('prefix', [np.zeros((15, 14)), np.zeros((5, 7)), np.full((5,14), np.nan)])
def test_invalid_or_out_of_training_range_prefix_is_rejected(prefix):
    with pytest.raises(ValueError):
        piper_absolute_to_normalized_prefix(prefix, np.zeros(14), np.zeros((30,60)), np.ones((30,60)))


class EchoModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.p = torch.nn.Parameter(torch.zeros(1, dtype=torch.bfloat16))
        self.seen = None

    def generate(self, batch):
        self.seen = batch
        return batch['action'].clone()


def policy():
    p = XR1OpenPIPolicy.__new__(XR1OpenPIPolicy)
    p.device = torch.device('cpu')
    p.model = EchoModel()
    p.mean, p.std = torch.zeros(30,60), torch.ones(30,60)
    p.q01, p.q99 = torch.zeros(1,60), torch.ones(1,60)
    p.state_valid = p.q99 > p.q01
    p.action_mask = torch.zeros(30,60)
    p.action_mask[:, :7] = 1
    p.action_mask[:, 8:15] = 1
    state = np.arange(14, dtype=np.float32) / 10
    p._prepare = lambda obs: ({'input_ids': torch.ones((1,1),dtype=torch.long),
                              'state': torch.zeros((1,1,60))}, state)
    return p


def test_infer_passes_prefix_into_native_generate_and_preserves_exact_targets():
    p = policy()
    prefix = np.arange(70, dtype=np.float32).reshape(5,14) / 31
    result = p.infer({'rtc_prefix': prefix})
    assert p.model.seen['prefix_length'] == 5
    assert torch.count_nonzero(p.model.seen['action'][0, :5]) > 0
    assert result['rtc_prefix_length'] == 5
    np.testing.assert_array_equal(result['actions'][:5], prefix)


def test_old_request_without_rtc_keeps_existing_response_contract():
    p = policy()
    result = p.infer({})
    assert set(result) == {'actions'}
    assert 'prefix_length' not in p.model.seen


def test_empty_prefix_bootstraps_with_acknowledgement():
    p = policy()
    result = p.infer({'rtc_prefix': np.empty((0,14),dtype=np.float32)})
    assert result['rtc_prefix_length'] == 0
    assert result['actions'].shape == (30,14)
