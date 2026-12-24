"""Step 1 metric spec: definitions, window, inference, fail-closed edges."""

from __future__ import annotations

import math

import pytest

from moe_bench.bench.metrics import (
    balance_metrics,
    bias_divergence,
    drop_rate,
    exact_sign_permutation,
    holm_bonferroni,
    paired_bootstrap_ci,
    paired_t_test,
    saturation_fraction,
    student_t_cdf,
    summarize_run_metrics,
)
from moe_bench.bench.protocol import (
    EVALUATION_WINDOW,
    PRIMARY_OUTCOME,
    SECONDARY_OUTCOME,
    SUPPORTING_METRICS,
    ExperimentProtocol,
    default_protocol,
)
from moe_bench.data.errors import BenchError


def _row(step, layer, requested, admitted=None, capacity=None, bias=None):
    admitted = requested if admitted is None else admitted
    bias = [0.0] * len(requested) if bias is None else bias
    return {
        "step": step,
        "layer_id": layer,
        "requested_counts": requested,
        "admitted_counts": admitted,
        "capacity_counts": capacity,
        "bias_before": bias,
        "bias_after": bias,
    }


def test_uniform_counts_zero_metrics():
    m = balance_metrics([512] * 8)
    assert m == {
        "requested_tv": 0.0,
        "requested_max_vio": 0.0,
        "requested_min_vio": 0.0,
        "requested_cv": 0.0,
        "utr": 0.0,
        "der": 0.0,
    }


def test_saturated_skewed_requested_tv_positive_admitted_flat():
    requested = [1000] + [384] * 7
    admitted = [384] * 8
    assert balance_metrics(requested)["requested_tv"] > 0
    assert balance_metrics(admitted)["requested_tv"] == 0.0
    assert drop_rate(requested, admitted) == pytest.approx(
        1 - 3072 / sum(requested)
    )
    assert saturation_fraction(admitted, [384] * 8) == 1.0
    assert saturation_fraction(admitted, None) is None


def test_maxvio_minvio_cv_utr_der_known_values():
    # mean = 100; max 200 -> MaxVio 1.0; min 0 -> MinVio 1.0, DER/UTR 1/8.
    m = balance_metrics([200, 0, 100, 100, 100, 100, 100, 100])
    assert m["requested_max_vio"] == pytest.approx(1.0)
    assert m["requested_min_vio"] == pytest.approx(1.0)
    assert m["utr"] == pytest.approx(1 / 8)
    assert m["der"] == pytest.approx(1 / 8)
    assert m["requested_tv"] == pytest.approx(0.125)


def test_window_filtering_and_averaging():
    rows = [
        _row(step, layer, [512] * 8)
        for step in range(50, 102)
        for layer in range(2)
    ]
    summary = summarize_run_metrics(
        rows, window_start=51, window_end=100, expected_layers=2
    )
    assert summary["rows"] == 100
    assert summary["requested_tv"] == 0.0
    assert summary["saturation_fraction"] is None
    assert summary["drop_rate"] == 0.0


@pytest.mark.parametrize(
    "rows,kwargs,match",
    [
        ([], {}, "empty evaluation window"),
        ([_row(51, 0, [0] * 8)], {"require_full_window": False}, "zero"),
        ([_row(51, 0, [-1] + [512] * 7)], {"require_full_window": False}, "negative"),
        ([_row(51, 0, [float("nan")] + [512] * 7)], {"require_full_window": False}, "NaN"),
        ([_row(51, 0, [float("inf")] + [512] * 7)], {"require_full_window": False}, "NaN"),
        ([_row(51, 0, [1.5] + [512] * 7)], {"require_full_window": False}, "non-integer"),
        (
            [_row(51, 0, [512] * 8), _row(51, 0, [512] * 8)],
            {"require_full_window": False},
            "duplicate",
        ),
        (
            [_row(51, 0, [512] * 8), _row(52, 0, [512] * 4)],
            {"window_start": 51, "window_end": 52, "require_full_window": False},
            "mismatched expert",
        ),
        (
            [_row(51, 0, [512] * 8)],
            {"expected_layers": 2},
            "layers",
        ),
        (
            [_row(step, layer, [512] * 8) for step in (51, 53) for layer in range(2)],
            {"window_start": 51, "window_end": 53, "expected_layers": 2},
            "incomplete",
        ),
        (
            [{**_row(51, 0, [512] * 8), "requested_counts": None}],
            {"require_full_window": False},
            "required",
        ),
    ],
)
def test_summarize_fails_closed(rows, kwargs, match):
    kwargs.setdefault("window_start", 51)
    kwargs.setdefault("window_end", 100)
    with pytest.raises(BenchError, match=match):
        summarize_run_metrics(rows, **kwargs)


def test_bias_divergence_matched_and_mismatched_grids():
    rows_a = [
        _row(s, layer, [512] * 8, bias=[0.0] * 8)
        for s in (51, 52) for layer in range(2)
    ]
    rows_b = [
        _row(s, layer, [512] * 8, bias=[0.1] + [0.0] * 7)
        for s in (51, 52) for layer in range(2)
    ]
    assert bias_divergence(rows_a, rows_b, window_start=51, window_end=52) == pytest.approx(0.1)
    with pytest.raises(BenchError, match="identical"):
        bias_divergence(rows_a, rows_b[:2], window_start=51, window_end=52)


def test_permutation_exact_p_one_32_all_positive():
    result = exact_sign_permutation([0.01, 0.02, 0.03, 0.04, 0.05])
    assert result["p_one_sided_greater"] == pytest.approx(1 / 32)
    assert result["p_two_sided"] == pytest.approx(2 / 32)
    with pytest.raises(BenchError, match="zero"):
        exact_sign_permutation([0.01, 0.0, 0.02])


def test_student_t_cdf_known_values():
    assert student_t_cdf(0.0, 4) == pytest.approx(0.5)
    # t_{0.975,4} = 2.7764451051977987 (standard table value).
    assert student_t_cdf(2.7764451051977987, 4) == pytest.approx(0.975, abs=1e-9)
    assert student_t_cdf(-2.7764451051977987, 4) == pytest.approx(0.025, abs=1e-9)


def test_paired_t_test_known_values():
    diffs = [1.0, 2.0, 3.0, 4.0, 5.0]
    result = paired_t_test(diffs)
    assert result["mean"] == pytest.approx(3.0)
    assert result["df"] == 4
    assert result["t_statistic"] == pytest.approx(3.0 / (math.sqrt(2.5) / math.sqrt(5)))
    assert result["ci_95"][0] < 3.0 < result["ci_95"][1]
    assert 0 < result["p_one_sided_greater"] < result["p_two_sided"] < 0.05
    with pytest.raises(BenchError, match="zero variance"):
        paired_t_test([1.0, 1.0, 1.0])
    with pytest.raises(BenchError, match="at least 2"):
        paired_t_test([1.0])


def test_bootstrap_ci_deterministic_and_bounded():
    a = paired_bootstrap_ci([0.01, 0.02, 0.03], replicates=500, seed=7)
    b = paired_bootstrap_ci([0.01, 0.02, 0.03], replicates=500, seed=7)
    assert a == b
    assert 0.01 <= a["ci_95"][0] <= a["ci_95"][1] <= 0.03


def test_holm_known_values_and_validation():
    assert holm_bonferroni([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm_bonferroni([0.5, 0.9]) == pytest.approx([1.0, 1.0])
    assert holm_bonferroni([]) == []
    with pytest.raises(BenchError, match="out of"):
        holm_bonferroni([1.5])
    with pytest.raises(BenchError, match="out of"):
        holm_bonferroni([float("nan")])


def test_protocol_outcome_hierarchy_frozen_and_legacy_migration():
    protocol = default_protocol(seeds=(1,))
    assert protocol.primary_outcome == PRIMARY_OUTCOME
    assert protocol.secondary_outcome == SECONDARY_OUTCOME
    assert protocol.supporting_metrics == SUPPORTING_METRICS
    assert protocol.evaluation_window == EVALUATION_WINDOW
    legacy = protocol.to_dict()
    for key in ("secondary_outcome", "supporting_metrics", "evaluation_window"):
        del legacy[key]
    legacy["primary_outcome"] = "validation_nll_at_fixed_token_budget"
    migrated = ExperimentProtocol.from_dict(legacy)
    assert migrated.primary_outcome == PRIMARY_OUTCOME
    assert migrated.evaluation_window == EVALUATION_WINDOW
    migrated.validate()
    roundtrip = ExperimentProtocol.from_dict(protocol.to_dict())
    assert roundtrip == protocol


def test_evaluation_window_equality_frozen():
    import dataclasses

    protocol = default_protocol(seeds=(1,))
    for bad in ((1, 50), (51, 99), (0, 100), (51.0, 100)):
        with pytest.raises(BenchError, match="frozen"):
            dataclasses.replace(protocol, evaluation_window=bad).validate()


def test_legacy_plan_loads_unedited_and_rejects_edits(tmp_path):
    import json

    from moe_bench.bench.protocol import load_plan, plan_matrix, write_plan
    from moe_bench.data import hashing, jsonlio

    protocol = default_protocol(seeds=(1,), capacity_names=("disabled", "stress_075"))
    plan_path = tmp_path / "plan.json"
    write_plan(protocol, plan_path)
    plan = json.loads(plan_path.read_text(encoding="utf-8"))

    legacy_protocol = dict(plan["protocol"])
    for key in ("secondary_outcome", "supporting_metrics", "evaluation_window"):
        del legacy_protocol[key]
    legacy_protocol["primary_outcome"] = "validation_nll_at_fixed_token_budget"
    legacy_hash = hashing.sha256_text(jsonlio.dumps_json_canonical(legacy_protocol))
    legacy_plan = dict(plan)
    legacy_plan["protocol"] = legacy_protocol
    legacy_plan["protocol_hash"] = legacy_hash
    legacy_plan["cells"] = [
        cell.to_dict()
        for cell in plan_matrix(protocol, protocol_hash=legacy_hash)
    ]
    legacy_path = tmp_path / "legacy_plan.json"
    legacy_path.write_text(json.dumps(legacy_plan), encoding="utf-8")

    loaded = load_plan(legacy_path)
    assert loaded["protocol"]["primary_outcome"] == PRIMARY_OUTCOME
    assert tuple(loaded["protocol"]["evaluation_window"]) == EVALUATION_WINDOW
    assert loaded["protocol_hash"] == legacy_hash

    edited = json.loads(legacy_path.read_text(encoding="utf-8"))
    edited["protocol"]["seeds"] = [999]
    edited_path = tmp_path / "edited_legacy_plan.json"
    edited_path.write_text(json.dumps(edited), encoding="utf-8")
    with pytest.raises(BenchError, match="hash does not match"):
        load_plan(edited_path)
