"""ID Balancing equations, independent of the training framework.

The implementation follows Algorithm 1 in Jin et al., *ID Balancing*
(arXiv:2609.39137v2). The caller owns count aggregation, state persistence,
and when the resulting bias becomes active.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from moe_bench.data.errors import BenchError

_INTEGER_DTYPES = {
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
}


@dataclass(frozen=True)
class IDUpdate:
    """One ID controller update and its auditable per-expert diagnostics."""

    bias: torch.Tensor
    error: torch.Tensor | None
    delta_error: torch.Tensor
    derivative_gate: torch.Tensor
    target_load: torch.Tensor
    update_applied: bool


def update_id_bias(
    counts: torch.Tensor,
    bias: torch.Tensor,
    previous_error: torch.Tensor,
    *,
    integral_gain: float,
    derivative_gain: float,
) -> IDUpdate:
    """Apply one ID Balancing update to globally aggregated assignment counts.

    Positive error denotes an underloaded expert and therefore increases its
    additive selection bias. ``counts`` must already represent the selected
    observation signal and comparison group; M6-R supplies pre-drop requests.
    """
    if (
        counts.ndim != 1
        or bias.shape != counts.shape
        or previous_error.shape != counts.shape
    ):
        raise BenchError("ID Balancing counts, bias, and previous_error must be equal-length vectors.")
    if counts.numel() < 1:
        raise BenchError("ID Balancing requires at least one expert.")
    if counts.dtype not in _INTEGER_DTYPES:
        raise BenchError("ID Balancing counts must use an integer tensor dtype.")
    if not bias.is_floating_point() or not previous_error.is_floating_point():
        raise BenchError("ID Balancing bias and previous_error must be floating-point tensors.")
    if counts.device != bias.device or previous_error.device != bias.device:
        raise BenchError("ID Balancing counts and state must be on the same device.")
    if bool((counts < 0).any()):
        raise BenchError("ID Balancing counts must be nonnegative.")
    if not torch.isfinite(bias).all() or not torch.isfinite(previous_error).all():
        raise BenchError("ID Balancing state must be finite.")
    gains = (integral_gain, derivative_gain)
    if any(
        type(gain) not in (int, float)
        or not math.isfinite(gain)
        or gain < 0
        for gain in gains
    ):
        raise BenchError("ID Balancing gains must be finite and nonnegative.")
    if integral_gain == 0 and derivative_gain == 0:
        raise BenchError("At least one ID Balancing gain must be positive.")

    total = counts.sum()
    if int(total.item()) == 0:
        zeros = torch.zeros_like(bias)
        return IDUpdate(
            bias=bias.clone(),
            # No observation means there is no current error and no new state.
            # The caller must preserve e_prev rather than replacing it.
            error=None,
            delta_error=zeros,
            derivative_gate=zeros.to(torch.bool),
            target_load=total.to(dtype=bias.dtype),
            update_applied=False,
        )

    target = total.to(dtype=torch.float64) / counts.numel()
    error = (target - counts.to(dtype=torch.float64)) / target
    error = error.to(dtype=bias.dtype)
    delta_error = error - previous_error
    derivative_gate = previous_error * delta_error > 0
    update = (
        integral_gain * error
        + derivative_gain * derivative_gate.to(bias.dtype) * delta_error
    )
    updated = bias + update
    updated = updated - updated.mean()
    return IDUpdate(
        bias=updated,
        error=error,
        delta_error=delta_error,
        derivative_gate=derivative_gate,
        target_load=target.to(dtype=bias.dtype),
        update_applied=True,
    )
