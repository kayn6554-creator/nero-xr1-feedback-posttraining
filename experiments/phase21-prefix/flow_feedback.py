"""Reference-relative physical action feedback for XR-1 Phase 2.1."""
from contextlib import contextmanager

import torch
from torch import distributed as dist

PHYSICAL_ACTION_DIMENSIONS = 8


@contextmanager
def reference_forward(module):
    disable = getattr(module, "disable_adapter", None)
    if not callable(disable):
        raise RuntimeError("Flow feedback reference requires a PEFT disable_adapter context")
    modes = [(child, child.training) for child in module.modules()]
    try:
        module.eval()
        with torch.no_grad(), disable():
            yield
    finally:
        for child, mode in modes:
            child.training = mode


def physical_error_delta(pred, reference, target, mask):
    physical = slice(0, PHYSICAL_ACTION_DIMENSIONS)
    mask = mask[..., physical].float()
    elements = mask.sum(dim=(1, 2))
    target = target[..., physical].float()
    policy_error = (pred[..., physical].float() - target).square()
    ref_error = (reference[..., physical].detach().float() - target).square()
    delta = ((policy_error - ref_error) * mask).sum(dim=(1, 2)) / elements.clamp_min(1)
    return delta, elements > 0


def reduce_feedback(delta, weights, beta, training_repeat):
    """Return a global weighted mean value and DDP-correct local gradient."""
    numerator = (torch.sigmoid(-beta * delta) * weights).sum()
    denominator = weights.sum()
    count = weights.gt(0).sum().float() / training_repeat
    stats = torch.stack((
        numerator.detach(), denominator.detach(), (delta.detach() * weights).sum().detach(),
        count, count.gt(0).float(),
    ))
    ranks = 1
    if dist.is_available() and dist.is_initialized():
        ranks = dist.get_world_size()
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    global_numerator, global_weight, global_delta, global_count, active_ranks = stats.unbind()
    normalizer = global_weight.clamp_min(1e-6)
    local_grad = ranks * numerator / normalizer
    global_loss = global_numerator / normalizer
    loss = global_loss + (local_grad - local_grad.detach())
    return loss, {
        "kto_negative_count": global_count,
        "kto_active_ranks": active_ranks,
        "kto_global_weight": global_weight / training_repeat,
        "kto_delta_error": global_delta / normalizer,
    }
