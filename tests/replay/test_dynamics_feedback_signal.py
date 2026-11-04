"""feedback_signal: the arm's gauge-update input (P0 gap, Phase 1 audit).

Expected values are hand-computed from the documented definition
eps = counts/(K*T) - mu, never copied from a run's output.
"""

from __future__ import annotations

import numpy as np
import pytest

from moe_bench.data.errors import ReplayError
from moe_bench.replay.dynamics import feedback_signal


def test_requested_arm_uses_pre_drop_counts():
    # R = [4, 2, 0, 2], K=2, T=4 -> KT=8 -> R/KT = [0.5, 0.25, 0, 0.25].
    # mu uniform 0.25 -> eps = [0.25, 0.0, -0.25, 0.0].
    requested = np.array([4, 2, 0, 2], dtype=np.int64)
    admitted = np.array([2, 2, 0, 2], dtype=np.int64)
    mu = np.full(4, 0.25, dtype=np.float64)
    signal = feedback_signal(requested, admitted, top_k=2, tokens=4, mu=mu, arm="requested")
    assert np.allclose(signal, [0.25, 0.0, -0.25, 0.0])


def test_admitted_arm_uses_post_drop_counts():
    # Same inputs; admitted arm uses A: A/KT = [0.25, 0.25, 0, 0.25],
    # minus mu -> [0.0, 0.0, -0.25, 0.0]. Differs from requested on expert 0.
    requested = np.array([4, 2, 0, 2], dtype=np.int64)
    admitted = np.array([2, 2, 0, 2], dtype=np.int64)
    mu = np.full(4, 0.25, dtype=np.float64)
    signal = feedback_signal(requested, admitted, top_k=2, tokens=4, mu=mu, arm="admitted")
    assert np.allclose(signal, [0.0, 0.0, -0.25, 0.0])


def test_unknown_arm_raises():
    requested = np.array([2, 2], dtype=np.int64)
    admitted = np.array([2, 2], dtype=np.int64)
    mu = np.full(2, 0.5, dtype=np.float64)
    with pytest.raises(ReplayError, match="unknown replay arm"):
        feedback_signal(requested, admitted, top_k=1, tokens=4, mu=mu, arm="native")


def test_conservation_implies_zero_sum_signal():
    # When sum(R) = K*T (conservation) and mu is uniform, the requested
    # signal sums to 1 - sum(mu) = 0. A nonzero sum would mean mass leaked.
    requested = np.array([5, 3, 7, 1], dtype=np.int64)  # sums to 16 = K*T
    admitted = np.array([4, 3, 7, 1], dtype=np.int64)
    mu = np.full(4, 0.25, dtype=np.float64)
    signal = feedback_signal(requested, admitted, top_k=2, tokens=8, mu=mu, arm="requested")
    assert signal.sum() == pytest.approx(0.0)


def test_nonuniform_mu():
    # mu = [0.5, 0.5] over 2 experts; R = [6, 2], K=2, T=4 -> KT=8.
    # R/KT = [0.75, 0.25]; eps = [0.25, -0.25].
    requested = np.array([6, 2], dtype=np.int64)
    admitted = np.array([6, 2], dtype=np.int64)
    mu = np.array([0.5, 0.5], dtype=np.float64)
    signal = feedback_signal(requested, admitted, top_k=2, tokens=4, mu=mu, arm="requested")
    assert np.allclose(signal, [0.25, -0.25])
