"""Kimi K3 Quantile Balancing with a pooled per-expert histogram.

The routing rule and histogram estimator follow Kimi K3 report v2,
Sections 2.3.3 and Appendix D. Cross-rank histogram reduction and persistent
bias ownership remain in the Megatron adapter.
"""

from __future__ import annotations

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
class QBEstimate:
    """Histogram quantile estimate and compact diagnostics."""

    bias: torch.Tensor
    target_load: torch.Tensor
    selected_bin: torch.Tensor
    count_before_bin: torch.Tensor
    selected_bin_count: torch.Tensor
    lower_bound: torch.Tensor
    bin_width: torch.Tensor


def _bounds(current_bias: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    bias = current_bias.to(dtype=torch.float32)
    return bias.min() - 1.0, bias.max() + 1.0


def routing_scores_and_histogram(
    logits: torch.Tensor,
    current_bias: torch.Tensor,
    *,
    top_k: int,
    bins: int,
    padding_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return Kimi Top-K indices, local margin histogram, and valid-token count.

    ``current_bias`` is added to sigmoid scores for selection. Mixture weights
    are deliberately computed by the caller from unbiased logits/scores. Each
    valid token contributes one required-bias value per expert to the histogram.
    """
    if logits.ndim != 2:
        raise BenchError(
            f"QB logits must have shape [tokens, experts], got {tuple(logits.shape)}."
        )
    if not logits.is_floating_point():
        raise BenchError("QB logits must be floating-point.")
    experts = logits.shape[-1]
    if current_bias.shape != (experts,):
        raise BenchError("QB bias shape must match the router expert dimension.")
    if not current_bias.is_floating_point() or not torch.isfinite(current_bias).all():
        raise BenchError("QB bias must be finite and floating-point.")
    if not torch.isfinite(logits).all():
        raise BenchError("QB logits must be finite.")
    if not (1 <= top_k < experts):
        raise BenchError("Kimi QB requires 1 <= top_k < num_experts.")
    if bins < 1:
        raise BenchError("QB histogram bin count must be positive.")
    if padding_mask is not None:
        if padding_mask.dtype != torch.bool or padding_mask.numel() != logits.shape[0]:
            raise BenchError(
                "QB padding mask must be boolean with one entry per flattened token."
            )

    scores = torch.sigmoid(logits.to(dtype=torch.float32))
    bias = current_bias.to(device=logits.device, dtype=torch.float32)
    biased_scores = scores + bias.unsqueeze(0)
    top_values, top_indices = torch.topk(biased_scores, k=top_k + 1, dim=-1)
    selected = top_indices[:, :top_k]
    cutoff = top_values[:, top_k]

    if padding_mask is None:
        valid = torch.ones(logits.shape[0], dtype=torch.bool, device=logits.device)
    else:
        valid = ~padding_mask.reshape(-1).to(device=logits.device, dtype=torch.bool)

    low, high = _bounds(bias)
    width = (high - low) / bins
    required_bias = cutoff.unsqueeze(-1) - scores
    bin_ids = torch.floor((required_bias - low) / width).to(torch.int64)
    bin_ids = bin_ids.clamp_(min=0, max=bins - 1)
    offsets = torch.arange(experts, device=logits.device, dtype=torch.int64) * bins
    flat_bins = (bin_ids + offsets).reshape(-1)
    weights = valid.unsqueeze(-1).expand(-1, experts).reshape(-1).to(torch.int64)
    histogram = torch.zeros(experts * bins, device=logits.device, dtype=torch.int64)
    histogram.scatter_add_(0, flat_bins, weights)
    histogram = histogram.view(experts, bins)
    token_count = valid.sum(dtype=torch.int64)
    return selected, histogram, token_count


def estimate_qb_bias(
    global_histogram: torch.Tensor,
    global_token_count: torch.Tensor,
    current_bias: torch.Tensor,
    *,
    top_k: int,
) -> QBEstimate:
    """Recover Kimi's per-expert target bias from globally pooled histograms."""
    if global_histogram.ndim != 2:
        raise BenchError("QB global histogram must have shape [experts, bins].")
    experts, bins = global_histogram.shape
    if current_bias.shape != (experts,):
        raise BenchError("QB current bias shape must match the histogram expert dimension.")
    if bins < 1:
        raise BenchError("QB histogram must have at least one bin.")
    if not current_bias.is_floating_point() or not torch.isfinite(current_bias).all():
        raise BenchError("QB current bias must be finite and floating-point.")
    if global_histogram.dtype not in _INTEGER_DTYPES:
        raise BenchError("QB histogram counts must use an integer tensor dtype.")
    if not (1 <= top_k < experts):
        raise BenchError("Kimi QB requires 1 <= top_k < num_experts.")
    if bool((global_histogram < 0).any()):
        raise BenchError("QB histogram counts must be nonnegative.")
    if global_token_count.dtype not in _INTEGER_DTYPES:
        raise BenchError("QB global token count must use an integer tensor dtype.")
    token_count = global_token_count.to(device=global_histogram.device, dtype=torch.int64)
    if token_count.numel() != 1 or int(token_count.item()) < 0:
        raise BenchError("QB global token count must be a nonnegative scalar.")

    bias = current_bias.to(device=global_histogram.device, dtype=torch.float32)
    if int(token_count.item()) == 0:
        zeros = torch.zeros(experts, dtype=torch.int64, device=global_histogram.device)
        return QBEstimate(
            bias=bias.clone(),
            target_load=bias.new_zeros(()),
            selected_bin=zeros,
            count_before_bin=zeros,
            selected_bin_count=zeros,
            lower_bound=bias.min() - 1.0,
            bin_width=bias.new_zeros(()),
        )
    row_totals = global_histogram.sum(dim=-1)
    if not torch.equal(row_totals, token_count.expand_as(row_totals)):
        raise BenchError(
            "Each QB expert histogram must contain exactly one entry per global valid token."
        )

    low, high = _bounds(bias)
    width = (high - low) / bins
    target = token_count.to(dtype=torch.float64) * top_k / experts
    rank = torch.ceil(target).to(dtype=torch.int64)
    cumulative = global_histogram.cumsum(dim=-1)
    selected_bin = torch.searchsorted(
        cumulative.contiguous(), rank.expand(experts, 1).contiguous()
    ).squeeze(-1)
    selected_bin = selected_bin.clamp_(max=bins - 1)
    cdf_before = torch.cat(
        [torch.zeros((experts, 1), device=cumulative.device, dtype=cumulative.dtype), cumulative[:, :-1]],
        dim=-1,
    ).gather(1, selected_bin.unsqueeze(-1)).squeeze(-1)
    selected_count = global_histogram.gather(1, selected_bin.unsqueeze(-1)).squeeze(-1)
    fraction = (
        (target - cdf_before.to(torch.float64)) / selected_count.clamp_min(1)
    ).clamp(0, 1)
    estimated = low + (selected_bin.to(torch.float32) + fraction.to(torch.float32)) * width
    estimated = estimated - estimated.mean()
    return QBEstimate(
        bias=estimated,
        target_load=target.to(dtype=torch.float32),
        selected_bin=selected_bin,
        count_before_bin=cdf_before,
        selected_bin_count=selected_count,
        lower_bound=low,
        bin_width=width,
    )
