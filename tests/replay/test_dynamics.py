"""Exact formal primitives: tie rule, gauge, admission, and the freeze
property that Theorem 1 predicts."""

from __future__ import annotations

import numpy as np
import pytest

from moe_bench.data.errors import ReplayError
from moe_bench.replay.dynamics import (
    canonical_admit,
    gauge_project,
    pressured_scores,
    pressure_step,
    realized_capacity_ratio,
    requested_counts,
    topk_mask,
    tv_distance,
    uniform_capacity,
)


def test_topk_tie_rule_lower_index_wins():
    scores = np.array([[1.0, 1.0, 0.5, 0.5]], dtype=np.float64)
    mask = topk_mask(scores, top_k=2)
    assert mask.tolist() == [[True, True, False, False]]


def test_topk_selects_exactly_k_per_row():
    rng = np.random.default_rng(3)
    scores = rng.normal(size=(17, 8))
    mask = topk_mask(scores, top_k=3)
    assert mask.sum(axis=1).tolist() == [3] * 17


def test_requested_counts_conserve_mass():
    rng = np.random.default_rng(5)
    mask = topk_mask(rng.normal(size=(20, 8)), top_k=2)
    counts = requested_counts(mask)
    assert int(counts.sum()) == 2 * 20


def test_canonical_admission_is_clipping():
    requested = np.array([10, 3, 7, 0], dtype=np.int64)
    capacity = np.array([5, 5, 7, 5], dtype=np.int64)
    admitted, rejected = canonical_admit(requested, capacity)
    assert admitted.tolist() == [5, 3, 7, 0]
    assert rejected.tolist() == [5, 0, 0, 0]


def test_gauge_projection_subtracts_minimum():
    z = np.array([1.0, 3.0, 2.0])
    assert np.array_equal(gauge_project(z), np.array([0.0, 2.0, 1.0]))
    # Invariance under common shifts is the defining gauge property.
    assert np.array_equal(gauge_project(z + 5.0), gauge_project(z))


def test_common_mode_feedback_cannot_move_relative_pressure():
    """Theorem 1, part 2, at the dynamics level: a constant feedback vector
    leaves the relative pressure exactly unchanged (delta = 0 -> freeze)."""
    q = np.array([0.0, 0.7, 0.2, 0.0, 1.1])
    for constant in (0.37, -0.21, 0.0):
        feedback = np.full(5, constant)
        q_next = pressure_step(q, feedback, eta=0.5, gamma=1.0, delta=0.0)
        assert np.array_equal(q_next, q)
    # With decay the relative state contracts by exactly (1 - delta).
    q_next = pressure_step(q, np.full(5, 0.9), eta=0.5, gamma=1.0, delta=0.25)
    assert np.allclose(q_next, 0.75 * q)


def test_pressure_step_rejects_invalid_parameters():
    q = np.zeros(4)
    with pytest.raises(ReplayError):
        pressure_step(q, q, eta=0.0, gamma=1.0, delta=0.0)
    with pytest.raises(ReplayError):
        pressure_step(q, q, eta=0.5, gamma=1.0, delta=1.0)


def test_uniform_capacity_and_realized_ratio():
    capacity = uniform_capacity(0.5, top_k=2, tokens=44, experts=8)
    assert capacity.tolist() == [5] * 8  # floor(0.5 * 88 / 8) = 5
    assert realized_capacity_ratio(capacity, 2, 44) == pytest.approx(40 / 88)


def test_tv_distance_matches_definition():
    counts = np.array([2, 2, 0, 0], dtype=np.int64)  # K*T = 4
    mu = np.full(4, 0.25)
    # deviation: [0.25, 0.25, -0.25, -0.25] -> TV = 0.5
    assert tv_distance(counts, 2, 2, mu) == pytest.approx(0.5)


def test_pressured_scores_subtract_pressure():
    affinity = np.zeros((1, 3))
    pressure = np.array([0.0, 1.0, 2.0])
    scores = pressured_scores(affinity, pressure, gamma=0.5)
    assert scores.tolist() == [[0.0, -0.5, -1.0]]
