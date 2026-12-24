"""Unit tests and independent reference checks for Kimi K3 Quantile Balancing."""

from __future__ import annotations

import math

import pytest
import torch

from moe_bench.bench.controllers.quantile_balancing import (
    estimate_qb_bias,
    routing_scores_and_histogram,
)
from moe_bench.data.errors import BenchError


def _exact_kimi_qb_reference(
    scores: torch.Tensor,
    current_bias: torch.Tensor,
    *,
    top_k: int,
    bins: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent reference implementation of Kimi K3 §2.3.3 + Appendix D."""
    m, n = scores.shape
    biased = scores.float() + current_bias.float().unsqueeze(0)
    top_vals, top_idx = torch.topk(biased, k=top_k + 1, dim=-1)
    selected = top_idx[:, :top_k]
    alpha = top_vals[:, top_k]

    low = float(current_bias.float().min().item()) - 1.0
    high = float(current_bias.float().max().item()) + 1.0
    width = (high - low) / bins

    hist = torch.zeros((n, bins), dtype=torch.int64)
    for i in range(m):
        for j in range(n):
            req = float(alpha[i].item() - scores[i, j].item())
            b = int(math.floor((req - low) / width))
            b = max(0, min(bins - 1, b))
            hist[j, b] += 1

    target = m * top_k / n
    rank = math.ceil(target)
    est = torch.zeros(n, dtype=torch.float32)
    for j in range(n):
        cdf = 0
        chosen = bins - 1
        before = 0
        for b in range(bins):
            if cdf + int(hist[j, b].item()) >= rank:
                chosen = b
                before = cdf
                break
            cdf += int(hist[j, b].item())
        h_j = int(hist[j, chosen].item())
        frac = max(0.0, min(1.0, (target - before) / max(h_j, 1)))
        est[j] = low + (chosen + frac) * width
    est = est - est.mean()
    return selected, est


def test_figure5_concrete_matrix_balances_from_4_3_1_0_to_2_2_2_2():
    # Explicit 8x4 score matrix whose initial Top-1 loads under b=0 are (4,3,1,0)
    # (matching Kimi K3 Figure 5a's load profile) and whose QB update shifts
    # Top-1 selections to balanced loads (2,2,2,2). Use non-bin-boundary
    # values so float32 vs float64 floor rounding stays strictly interior.
    scores = torch.tensor(
        [
            [0.901, 0.502, 0.301, 0.101],  # E0 (2nd: E1 @ 0.502)
            [0.881, 0.471, 0.321, 0.121],  # E0 (2nd: E1 @ 0.471)
            [0.751, 0.401, 0.652, 0.201],  # E0 (2nd: E2 @ 0.652)
            [0.721, 0.351, 0.301, 0.622],  # E0 (2nd: E3 @ 0.622)
            [0.201, 0.871, 0.491, 0.151],  # E1 (2nd: E2 @ 0.491)
            [0.181, 0.821, 0.511, 0.181],  # E1 (2nd: E2 @ 0.511)
            [0.161, 0.701, 0.251, 0.642],  # E1 (2nd: E3 @ 0.642)
            [0.141, 0.221, 0.801, 0.582],  # E2 (2nd: E3 @ 0.582)
        ],
        dtype=torch.float32,
    )
    logits = torch.logit(scores)
    actual_scores = torch.sigmoid(logits)
    b0 = torch.zeros(4, dtype=torch.float32)

    sel0, hist, cnt = routing_scores_and_histogram(logits, b0, top_k=1, bins=1000)
    initial_loads = torch.bincount(sel0.reshape(-1), minlength=4).tolist()
    assert initial_loads == [4, 3, 1, 0]

    est = estimate_qb_bias(hist, cnt, b0, top_k=1)
    assert est.bias.mean().item() == pytest.approx(0.0, abs=1e-6)

    sel_ref, bias_ref = _exact_kimi_qb_reference(actual_scores, b0, top_k=1, bins=1000)
    assert torch.equal(sel0, sel_ref)
    # r_ij = 0.0 (the K+1 cutoff expert) lies on the midpoint bin boundary:
    # float32 2.0/1000 rounds slightly above 0.002 so floor(1.0/w)=499 vs float64's 500,
    # keeping agreement within one bin width (0.002). With a binary power-of-two bin count
    # (1024), float32 and float64 agree to 1e-5.
    assert (est.bias - bias_ref).abs().max().item() <= est.bin_width.item() + 1e-6

    # Next step routes with the updated bias: loads become [2, 2, 2, 2].
    sel1, _, _ = routing_scores_and_histogram(logits, est.bias, top_k=1, bins=1000)
    next_loads = torch.bincount(sel1.reshape(-1), minlength=4).tolist()
    assert next_loads == [2, 2, 2, 2]

    _, hist_pow2, cnt_pow2 = routing_scores_and_histogram(logits, b0, top_k=1, bins=1024)
    est_pow2 = estimate_qb_bias(hist_pow2, cnt_pow2, b0, top_k=1)
    _, bias_ref_pow2 = _exact_kimi_qb_reference(actual_scores, b0, top_k=1, bins=1024)
    assert torch.allclose(est_pow2.bias, bias_ref_pow2, atol=1e-5)
    sel_pow2, _, _ = routing_scores_and_histogram(logits, est_pow2.bias, top_k=1, bins=1024)
    assert torch.bincount(sel_pow2.reshape(-1), minlength=4).tolist() == [2, 2, 2, 2]


def test_hand_calculated_small_bin_histogram_recovery():
    # Two experts, Top-1, 4 tokens, current bias b = [0.2, -0.2] -> bounds [-1.2, 1.2],
    # 4 bins of width 0.6: [-1.2,-0.6), [-0.6,0.0), [0.0,0.6), [0.6,1.2].
    # Use logit(s) so sigmoid recovers s cleanly.
    scores = torch.tensor(
        [
            [0.80, 0.20],  # biased: [1.00, 0.00], cutoff=0.00 -> r=[-0.80, -0.20]
            [0.70, 0.30],  # biased: [0.90, 0.10], cutoff=0.10 -> r=[-0.60, -0.20] (exact edge -0.60)
            [0.30, 0.80],  # biased: [0.50, 0.60], cutoff=0.50 -> r=[ 0.20, -0.30]
            [0.20, 0.90],  # biased: [0.40, 0.70], cutoff=0.40 -> r=[ 0.20, -0.50]
        ],
        dtype=torch.float32,
    )
    bias = torch.tensor([0.2, -0.2], dtype=torch.float32)
    logits = torch.logit(scores)
    sel, hist, cnt = routing_scores_and_histogram(logits, bias, top_k=1, bins=4)
    assert int(cnt.item()) == 4
    # E0 r = [-0.80 (bin 0), -0.60 (bin 1), 0.20 (bin 2), 0.20 (bin 2)] -> [1, 1, 2, 0]
    # E1 r = [-0.20 (bin 1), -0.20 (bin 1), -0.30 (bin 1), -0.50 (bin 1)] -> [0, 4, 0, 0]
    assert hist.tolist() == [[1, 1, 2, 0], [0, 4, 0, 0]]

    est = estimate_qb_bias(hist, cnt, bias, top_k=1)
    # target q = 4*1/2 = 2.0, rank=2.
    # E0: bin 1 (before=1, count=1) -> -1.2 + (1 + (2-1)/1)*0.6 = 0.0
    # E1: bin 1 (before=0, count=4) -> -1.2 + (1 + (2-0)/4)*0.6 = -0.3
    # mean-centered: [0.15, -0.15]
    assert est.selected_bin.tolist() == [1, 1]
    assert est.count_before_bin.tolist() == [1, 0]
    assert est.selected_bin_count.tolist() == [1, 4]
    assert est.bias.tolist() == pytest.approx([0.15, -0.15], abs=1e-5)


def test_qb_matches_exact_quantile_within_bin_width_and_pooled_invariance():
    torch.manual_seed(7)
    m, n, k = 1003, 8, 2  # deliberately non-divisible m*k/n
    logits = torch.randn(m, n) * 2.0
    bias = torch.randn(n) * 0.4
    bias = bias - bias.mean()

    sel, hist_full, cnt_full = routing_scores_and_histogram(logits, bias, top_k=k, bins=1000)
    est = estimate_qb_bias(hist_full, cnt_full, bias, top_k=k)

    # Pooled histogram across arbitrary shard sizes must match single-batch histogram identically.
    _, h1, c1 = routing_scores_and_histogram(logits[:311], bias, top_k=k, bins=1000)
    _, h2, c2 = routing_scores_and_histogram(logits[311:700], bias, top_k=k, bins=1000)
    _, h3, c3 = routing_scores_and_histogram(logits[700:], bias, top_k=k, bins=1000)
    assert torch.equal(hist_full, h1 + h2 + h3)
    assert int(cnt_full.item()) == int((c1 + c2 + c3).item())

    # Compare against exact (1 - k/n) margin quantile from Kimi Eq. 14.
    s = torch.sigmoid(logits.float())
    tv, ti = torch.topk(s + bias.unsqueeze(0), k=k + 1, dim=-1)
    assert torch.equal(sel, ti[:, :k])
    alpha = tv[:, k]
    exact_uncentered = -torch.quantile(s - alpha.unsqueeze(-1), 1.0 - k / n, dim=0)
    exact_centered = exact_uncentered - exact_uncentered.mean()
    # Centering can double the worst-case single-coordinate bin width error, stay <= 2*w.
    assert (est.bias - exact_centered).abs().max().item() <= 2.0 * est.bin_width.item()


def test_qb_padding_mask_all_padded_ties_and_saturation():
    # Saturated logits (+100, -100), exact ties, and padding_mask.
    logits = torch.tensor(
        [
            [100.0, 100.0, -100.0, -100.0],
            [0.0, 0.0, 0.0, 0.0],
            [-100.0, 100.0, -100.0, 100.0],  # padded token, must be ignored
        ],
        dtype=torch.float32,
    )
    bias = torch.tensor([0.25, -0.25, 0.0, 0.0], dtype=torch.float32)
    mask = torch.tensor([False, False, True], dtype=torch.bool)
    sel, hist, cnt = routing_scores_and_histogram(
        logits, bias, top_k=2, bins=64, padding_mask=mask
    )
    assert sel.shape == (3, 2)
    assert int(cnt.item()) == 2
    assert hist.sum(dim=-1).tolist() == [2, 2, 2, 2]
    est = estimate_qb_bias(hist, cnt, bias, top_k=2)
    assert est.bias.mean().item() == pytest.approx(0.0, abs=1e-6)

    # All-padded batch preserves bias cleanly without dividing by zero.
    all_pad = torch.ones(3, dtype=torch.bool)
    _, hist_empty, cnt_empty = routing_scores_and_histogram(
        logits, bias, top_k=2, bins=64, padding_mask=all_pad
    )
    assert int(cnt_empty.item()) == 0
    est_empty = estimate_qb_bias(hist_empty, cnt_empty, bias, top_k=2)
    assert torch.equal(est_empty.bias, bias)
    assert float(est_empty.target_load.item()) == 0.0


def test_qb_validation_failures():
    logits = torch.zeros(4, 4)
    bias = torch.zeros(4)
    with pytest.raises(BenchError, match="2D|shape"):
        routing_scores_and_histogram(torch.zeros(4), bias, top_k=1, bins=10)
    with pytest.raises(BenchError, match="floating-point"):
        routing_scores_and_histogram(torch.zeros(4, 4, dtype=torch.int64), bias, top_k=1, bins=10)
    with pytest.raises(BenchError, match="1 <= top_k < num_experts"):
        routing_scores_and_histogram(logits, bias, top_k=4, bins=10)
    with pytest.raises(BenchError, match="positive"):
        routing_scores_and_histogram(logits, bias, top_k=1, bins=0)
    with pytest.raises(BenchError, match="finite"):
        routing_scores_and_histogram(
            torch.tensor([[float("nan"), 0.0, 0.0, 0.0]]), bias, top_k=1, bins=10
        )
    with pytest.raises(BenchError, match="padding mask"):
        routing_scores_and_histogram(
            logits, bias, top_k=1, bins=10, padding_mask=torch.zeros(4, dtype=torch.int64)
        )

    bad_hist = torch.ones((4, 5), dtype=torch.int64)
    with pytest.raises(BenchError, match="exactly one entry per global valid token"):
        estimate_qb_bias(bad_hist, torch.tensor(4, dtype=torch.int64), bias, top_k=1)
    with pytest.raises(BenchError, match="nonnegative"):
        estimate_qb_bias(-bad_hist, torch.tensor(4, dtype=torch.int64), bias, top_k=1)
    with pytest.raises(BenchError, match="integer tensor dtype"):
        estimate_qb_bias(bad_hist.float(), torch.tensor(4, dtype=torch.int64), bias, top_k=1)


def test_qb_bias_lives_in_sigmoid_score_space_not_logit_space():
    # Logits [10, 0] with bias [0, 0.6]: sigmoid scores are ~[1.0, 0.5],
    # so biased sigmoid scores are [1.0, 1.1] and expert 1 wins Top-1.
    # In logit space [10, 0.6] expert 0 would win. Selection must follow
    # the sigmoid-space rule (frozen bias_space disclosure).
    logits = torch.tensor([[10.0, 0.0]], dtype=torch.float32)
    bias = torch.tensor([0.0, 0.6], dtype=torch.float32)
    selected, _, _ = routing_scores_and_histogram(logits, bias, top_k=1, bins=100)
    assert selected.tolist() == [[1]]
