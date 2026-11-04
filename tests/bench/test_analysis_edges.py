"""paired_effect / holm_adjust edges and bootstrap determinism (P1 gaps).

All expected values are hand-computed from the documented definitions:
paired effect = treatment - control per seed, mean over seeds, percentile
bootstrap interval; Holm step-down with running-max monotonicity.
"""

from __future__ import annotations

import pytest

from moe_bench.bench.analysis import holm_adjust, paired_effect


def test_paired_effect_single_seed():
    effect = paired_effect({17: 2.0}, {17: 2.5}, bootstrap_replicates=100, seed=7)
    assert effect["status"] == "ok"
    assert effect["n"] == 1
    assert effect["seeds"] == [17]
    assert effect["mean_effect"] == pytest.approx(-0.5)
    # n=1: sample std is undefined, so the code reports None (not NaN).
    assert effect["std_effect"] is None
    assert effect["per_seed_diffs"] == {"17": pytest.approx(-0.5)}


def test_paired_effect_no_common_seeds():
    effect = paired_effect({17: 1.0}, {23: 2.0}, bootstrap_replicates=100, seed=7)
    assert effect["status"] == "no_paired_seeds"
    assert effect["n"] == 0


def test_paired_effect_empty_inputs():
    effect = paired_effect({}, {}, bootstrap_replicates=100, seed=7)
    assert effect["status"] == "no_paired_seeds"


def test_paired_effect_unpaired_control_seeds_reported():
    effect = paired_effect(
        {17: 1.0}, {17: 2.0, 23: 3.0}, bootstrap_replicates=100, seed=7
    )
    assert effect["unpaired_control_seeds"] == [23]
    assert effect["unpaired_treatment_seeds"] == []


def test_paired_effect_negative_values():
    # NLLs are normally positive, but the function does not validate sign;
    # a negative mean difference must flow through unchanged.
    effect = paired_effect({17: -1.0}, {17: 1.0}, bootstrap_replicates=100, seed=7)
    assert effect["mean_effect"] == pytest.approx(-2.0)


def test_paired_effect_deterministic_for_same_seed():
    values_t = {17: 2.1, 23: 2.4, 42: 2.0}
    values_c = {17: 2.3, 23: 2.5, 42: 2.2}
    first = paired_effect(values_t, values_c, bootstrap_replicates=500, seed=11)
    second = paired_effect(values_t, values_c, bootstrap_replicates=500, seed=11)
    assert first["interval_95"] == second["interval_95"]
    assert first["mean_effect"] == second["mean_effect"]


def test_paired_effect_identical_diffs_collapse_interval():
    # Every seed has the same diff (0.5); every bootstrap replicate mean is
    # 0.5, so the interval must collapse exactly to [0.5, 0.5].
    values_t = {17: 2.5, 23: 2.5, 42: 2.5}
    values_c = {17: 2.0, 23: 2.0, 42: 2.0}
    effect = paired_effect(values_t, values_c, bootstrap_replicates=200, seed=3)
    assert effect["interval_95"] == [pytest.approx(0.5), pytest.approx(0.5)]


def test_holm_empty_and_single():
    assert holm_adjust([]) == []
    assert holm_adjust([0.05]) == [pytest.approx(0.05)]


def test_holm_step_down_hand_computed():
    # Sorted p: 0.01, 0.03, 0.04 (m=3).
    # rank0: min(1, 3*0.01)=0.03; rank1: min(1, 2*0.03)=0.06;
    # rank2: min(1, 1*0.04)=0.04 -> running max keeps 0.06.
    # Original order [0.01, 0.04, 0.03] -> [0.03, 0.06, 0.06].
    assert holm_adjust([0.01, 0.04, 0.03]) == [
        pytest.approx(0.03), pytest.approx(0.06), pytest.approx(0.06),
    ]


def test_holm_already_sorted_hand_computed():
    # rank0: 3*0.01=0.03; rank1: 2*0.02=0.04; rank2: 1*0.03=0.03 -> max 0.04.
    assert holm_adjust([0.01, 0.02, 0.03]) == [
        pytest.approx(0.03), pytest.approx(0.04), pytest.approx(0.04),
    ]


def test_holm_zero_and_one_boundaries():
    assert holm_adjust([0.0, 0.5]) == [pytest.approx(0.0), pytest.approx(0.5)]
    assert holm_adjust([1.0, 1.0]) == [pytest.approx(1.0), pytest.approx(1.0)]


def test_holm_adjusted_never_below_raw_and_monotone_in_sorted_order():
    raw = [0.20, 0.01, 0.15, 0.03]
    adjusted = holm_adjust(raw)
    for r, a in zip(raw, adjusted):
        assert a >= r
    order = sorted(range(len(raw)), key=lambda i: raw[i])
    sorted_adjusted = [adjusted[i] for i in order]
    assert sorted_adjusted == sorted(sorted_adjusted)
