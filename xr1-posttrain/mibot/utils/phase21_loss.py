"""Distributed loss helpers for NERO Phase 2.1.

The model computes a local weighted numerator on each rank. DDP averages
parameter gradients across ranks, so the local numerator must be multiplied by
world_size after dividing by the all-reduced global denominator. The resulting
DDP-averaged gradient is the gradient of the true global weighted mean.
"""
from __future__ import annotations

import torch
import torch.distributed as dist


def distributed_weighted_mean(
    local_numerator: torch.Tensor,
    local_denominator: torch.Tensor,
    zero_anchor: torch.Tensor,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a DDP-correct local loss and the global denominator.

    All ranks must call this function in the same order, including ranks whose
    local denominator is zero. local_numerator must remain connected to the
    local model graph; local_denominator is a non-differentiable sample weight.

    The returned loss is intended for ordinary DDP gradient averaging:
        local_loss = world_size * local_numerator / global_denominator

    After DDP averages gradients, this equals the gradient of:
        sum_r(local_numerator_r) / sum_r(local_denominator_r)
    """
    if local_numerator.ndim != 0:
        raise ValueError("local_numerator must be a scalar tensor")
    denominator = torch.as_tensor(
        local_denominator,
        device=local_numerator.device,
        dtype=torch.float32,
    ).detach().clone()
    if denominator.ndim != 0:
        raise ValueError("local_denominator must be scalar")

    world_size = 1
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(denominator, op=dist.ReduceOp.SUM)
        world_size = dist.get_world_size()

    zero = zero_anchor.sum() * 0.0
    scaled = local_numerator.float() * float(world_size) / denominator.clamp_min(eps)
    scaled = torch.where(denominator > 0, scaled, zero)
    return scaled, denominator


def require_disable_adapter(module: torch.nn.Module, name: str):
    """Return the PEFT disable_adapter context or fail loudly.

    A silent null-context fallback would make the policy and reference branches
    identical while still producing a numerically plausible loss.
    """
    disable = getattr(module, "disable_adapter", None)
    if not callable(disable):
        raise RuntimeError(
            f"Phase 2.1 requires {name}.disable_adapter(); "
            "reference-policy evaluation cannot be trusted without it"
        )
    context = disable()
    if not hasattr(context, "__enter__") or not hasattr(context, "__exit__"):
        raise RuntimeError(
            f"{name}.disable_adapter() did not return a context manager"
        )
    return context
