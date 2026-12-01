import pytest
from scripts.plan_json_epochs import calculate


@pytest.mark.parametrize('frames,batch,steps', [(192172,8,6006),(608920,8,19030),(203566,10,5090)])
def test_known_finite_epoch_plans_include_distributed_and_partial_batch_rounding(frames,batch,steps):
    assert calculate(frames,8,batch,1,2)['max_steps'] == steps


def test_accumulation_flushes_partial_last_optimizer_batch():
    result=calculate(65,8,2,2,2)
    assert result['samples_per_rank']==9
    assert result['batches_per_epoch']==5
    assert result['steps_per_epoch']==3
    assert result['max_steps']==6


def test_empty_corpus_is_rejected():
    with pytest.raises(ValueError):
        calculate(0,8,10,1,2)
