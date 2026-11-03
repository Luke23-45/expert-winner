"""Paired analysis: mechanism estimand, strata, control, report."""

from __future__ import annotations

import numpy as np
import pytest

from moe_bench.data import jsonlio
from moe_bench.data.errors import ReplayError
from moe_bench.replay import ReplayParams, analyze_replay_run, run_replay
from moe_bench.replay.conftest import make_scores


@pytest.fixture(scope="module")
def stress_analysis(stress_run):
    out, _summary = stress_run
    return analyze_replay_run(out, bootstrap_replicates=200, seed=0)


def test_stress_analysis_labels_and_effect(stress_analysis):
    paired = stress_analysis["paired_effect"]
    assert paired["status"] == "ok"
    assert paired["label"] == "cluster-bootstrap-over-blocks"
    assert paired["blocks"] == 2
    lower, upper = paired["interval_95"]
    assert lower <= paired["effect"] <= upper
    # Under global saturation the admitted arm freezes while the requested
    # arm keeps correcting, so requested TV must not exceed admitted TV.
    assert paired["requested_mean_tv"] < paired["admitted_mean_tv"]


def test_stress_control_not_applicable_when_dropping(stress_analysis):
    assert stress_analysis["no_drop_control"]["status"] == "not_applicable"


def test_per_arm_means_match_telemetry(stress_run, stress_analysis):
    out, _summary = stress_run
    rows = list(jsonlio.iter_jsonl(out / "telemetry" / "requested.jsonl"))
    expected = float(np.mean([row["tv_requested"] for row in rows]))
    assert stress_analysis["per_arm"]["requested"]["time_mean_tv_requested"] == pytest.approx(
        expected
    )
    saturated = sum(1 for row in rows if row["all_experts_saturated"]) / len(rows)
    assert stress_analysis["per_arm"]["requested"][
        "fraction_steps_all_experts_saturated"
    ] == pytest.approx(saturated)


def test_theorem_regime_stratum(stress_run, stress_analysis):
    out, _summary = stress_run
    regime = stress_analysis["theorem_regime"]
    assert regime["realized_capacity_ratio"] == pytest.approx(40 / 88)
    # The requested arm (arms[0]) is only guaranteed saturated at step 0;
    # the frozen admitted arm is saturated on every step.
    assert regime["fraction_steps_all_saturated_strict"] > 0
    admitted_metrics = stress_analysis["per_arm"]["admitted"]
    assert admitted_metrics["fraction_steps_all_experts_saturated"] == pytest.approx(1.0)


def test_report_written(stress_run, stress_analysis):
    out, _summary = stress_run
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "Paired effect" in report
    assert "No-drop negative control" in report
    assert "not a" in report  # claim-boundary footer


def test_generous_run_control_passes_and_effect_is_zero(generous_run):
    out, _summary = generous_run
    analysis = analyze_replay_run(out)
    assert analysis["no_drop_control"]["status"] == "pass"
    assert analysis["paired_effect"]["effect"] == pytest.approx(0.0)


def test_analysis_is_immutable(scores_dir, tmp_path_factory):
    out = tmp_path_factory.mktemp("immut") / "run"
    params = ReplayParams(
        top_k=2, eta=0.5, gamma=1.0, delta=0.0, capacity_factor=0.5
    )
    run_replay(scores_dir, out, params)
    analyze_replay_run(out)
    with pytest.raises(ReplayError, match="already exists"):
        analyze_replay_run(out)


def test_single_block_is_descriptive(tmp_path_factory):
    root = tmp_path_factory.mktemp("single")
    single = make_scores(root, n_blocks=1)
    out = root / "run"
    params = ReplayParams(
        top_k=2, eta=0.5, gamma=1.0, delta=0.0, capacity_factor=0.5
    )
    run_replay(single, out, params)
    analysis = analyze_replay_run(out)
    paired = analysis["paired_effect"]
    assert paired["label"] == "descriptive"
    assert "interval_95" not in paired
