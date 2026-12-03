import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from mibot.utils.phase21_loss import distributed_weighted_mean, require_disable_adapter


def _ddp_worker(rank, world_size, init_file):
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    parameter = torch.tensor(0.7, dtype=torch.float32, requires_grad=True)
    if rank == 0:
        numerator = (parameter - 1.0).pow(2) * 1.0
        denominator = torch.tensor(1.0)
    else:
        numerator = (parameter - 3.0).pow(2) * 3.0
        denominator = torch.tensor(3.0)

    local_loss, global_denominator = distributed_weighted_mean(
        numerator, denominator, parameter
    )
    local_loss.backward()
    ddp_gradient = parameter.grad.detach().clone()
    dist.all_reduce(ddp_gradient, op=dist.ReduceOp.SUM)
    ddp_gradient /= world_size

    reference_parameter = torch.tensor(0.7, dtype=torch.float32, requires_grad=True)
    reference_loss = (
        (reference_parameter - 1.0).pow(2) * 1.0
        + (reference_parameter - 3.0).pow(2) * 3.0
    ) / 4.0
    reference_gradient = torch.autograd.grad(reference_loss, reference_parameter)[0]

    assert torch.allclose(global_denominator, torch.tensor(4.0), atol=1e-6)
    assert torch.allclose(ddp_gradient, reference_gradient, atol=1e-6)
    dist.destroy_process_group()


def test_ddp_weighted_mean_matches_single_process_global_batch(tmp_path):
    init_file = str(tmp_path / "gloo_init")
    mp.spawn(_ddp_worker, args=(2, init_file), nprocs=2, join=True)


def test_zero_global_denominator_returns_differentiable_zero():
    parameter = torch.tensor(2.0, requires_grad=True)
    local_loss, global_denominator = distributed_weighted_mean(
        parameter * 0.0,
        torch.tensor(0.0),
        parameter,
    )
    local_loss.backward()
    assert local_loss.item() == 0.0
    assert global_denominator.item() == 0.0
    assert parameter.grad.item() == 0.0


def test_reference_adapter_guard_fails_without_peft_api():
    class NoAdapter:
        pass

    try:
        require_disable_adapter(NoAdapter(), "test")
    except RuntimeError as exc:
        assert "disable_adapter" in str(exc)
    else:
        raise AssertionError("missing disable_adapter must fail")


def test_reference_adapter_guard_returns_context_manager():
    from contextlib import contextmanager

    class Adapter:
        @contextmanager
        def disable_adapter(self):
            yield

    with require_disable_adapter(Adapter(), "test"):
        pass
