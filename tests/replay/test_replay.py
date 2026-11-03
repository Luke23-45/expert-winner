"""Replay runner: theorem-freeze behavior, pairing, strata, immutability."""

from __future__ import annotations

import json

import numpy as np
import pytest

from moe_bench.data import jsonlio
from moe_bench.data.errors import ReplayError
from moe_bench.replay import ReplayParams, run_replay
from moe_bench.replay.replay import load_replay_manifest


def test_stress_run_realizes_theorem_regime(stress_run):
    out, summary = stress_run
    # floor(0.5 * 2*44 / 8) = 5 per expert; realized c = 40/88 < 1.
    assert summary["capacity"] == [5] * 8
    assert summary["realized_capacity_ratio"] == pytest.approx(40 / 88)
    assert summary["aggregate_capacity_shortage"] == 88 - 40
    rows = list(jsonlio.iter_jsonl(out / "telemetry" / "admitted.jsonl"))
    assert len(rows) == 60
    # Theorem regime precondition: every expert saturated at step 0.
    assert rows[0]["all_experts_saturated"] is True
    assert rows[0]["requested_counts"] == [16, 16, 12, 12, 9, 9, 7, 7]


def test_admitted_arm_freezes_under_global_saturation(stress_run):
    """Theorem 1: with delta = 0, admitted feedback leaves pressure exactly
    unchanged, so the routing (and the request vector) never changes."""
    out, _summary = stress_run
    rows = list(jsonlio.iter_jsonl(out / "telemetry" / "admitted.jsonl"))
    for row in rows:
        assert row["pressure_after"] == [0.0] * 8
        assert row["all_experts_saturated"] is True
    assert rows[-1]["requested_counts"] == rows[0]["requested_counts"]


def test_requested_arm_moves_under_the_same_scores(stress_run):
    out, _summary = stress_run
    rows = list(jsonlio.iter_jsonl(out / "telemetry" / "requested.jsonl"))
    assert any(row["requested_counts"] != rows[0]["requested_counts"] for row in rows)
    assert any(row["pressure_after"] != [0.0] * 8 for row in rows)


def test_arms_disagree_on_routing_after_divergence(stress_run):
    out, summary = stress_run
    assert summary["mean_mask_disagreement_fraction"] is not None
    assert summary["mean_mask_disagreement_fraction"] > 0.0


def test_dropped_total_is_capacity_shortage_each_step(stress_run):
    out, _summary = stress_run
    # Admitted arm is frozen in the theorem regime: shortage is realized in
    # full every step. For the requested arm, only the admission identity
    # is guaranteed (saturation can break once it diverges).
    for row in jsonlio.iter_jsonl(out / "telemetry" / "admitted.jsonl"):
        assert row["dropped_total"] == 48  # 88 offered - 40 admitted
    for row in jsonlio.iter_jsonl(out / "telemetry" / "requested.jsonl"):
        offered = 2 * 44
        assert row["dropped_total"] == offered - sum(row["admitted_counts"])
        assert row["dropped_total"] >= 0


def test_generous_capacity_produces_identical_arms(generous_run):
    out, summary = generous_run
    requested = list(jsonlio.iter_jsonl(out / "telemetry" / "requested.jsonl"))
    admitted = list(jsonlio.iter_jsonl(out / "telemetry" / "admitted.jsonl"))
    assert all(row["dropped_total"] == 0 for row in requested)
    for row_r, row_a in zip(requested, admitted):
        assert row_r["requested_counts"] == row_a["requested_counts"]
        assert row_r["admitted_counts"] == row_a["admitted_counts"]
        assert row_r["pressure_after"] == row_a["pressure_after"]


def test_run_is_immutable(scores_dir, tmp_path):
    out = tmp_path / "again"
    params = ReplayParams(
        top_k=2, eta=0.5, gamma=1.0, delta=0.0, capacity_factor=0.5
    )
    run_replay(scores_dir, out, params, max_steps=3)
    with pytest.raises(ReplayError, match="immutable"):
        run_replay(scores_dir, out, params, max_steps=3)


def test_max_steps_smoke_limit(scores_dir, tmp_path):
    out = tmp_path / "smoke"
    params = ReplayParams(
        top_k=2, eta=0.5, gamma=1.0, delta=0.0, capacity_factor=0.5
    )
    summary = run_replay(scores_dir, out, params, max_steps=5)
    assert summary["steps_executed"] == 5
    assert summary["replayed_all_available_steps"] is False
    manifest = load_replay_manifest(out)
    assert manifest["max_steps"] == 5


def test_incomplete_run_has_no_manifest_and_refuses_analysis(scores_dir, tmp_path):
    out = tmp_path / "partial"
    params = ReplayParams(
        top_k=2, eta=0.5, gamma=1.0, delta=0.0, capacity_factor=0.5
    )
    run_replay(scores_dir, out, params, max_steps=2)
    # Remove the completion marker to simulate a crashed run.
    (out / "replay_manifest.json").unlink()
    from moe_bench.replay.analysis import analyze_replay_run

    with pytest.raises(ReplayError, match="did not complete"):
        analyze_replay_run(out)


def test_single_arm_run_has_no_disagreement(scores_dir, tmp_path):
    out = tmp_path / "single"
    params = ReplayParams(
        top_k=2, eta=0.5, gamma=1.0, delta=0.0, capacity_factor=0.5
    )
    summary = run_replay(scores_dir, out, params, arms=("requested",))
    assert summary["mean_mask_disagreement_fraction"] is None
    rows = list(jsonlio.iter_jsonl(out / "telemetry" / "requested.jsonl"))
    assert all(row["mask_disagreement_fraction"] is None for row in rows)


def test_unknown_arm_rejected(scores_dir, tmp_path):
    params = ReplayParams(
        top_k=2, eta=0.5, gamma=1.0, delta=0.0, capacity_factor=0.5
    )
    with pytest.raises(ReplayError, match="unknown arms"):
        run_replay(scores_dir, tmp_path / "bad", params, arms=("bias",))


def test_params_validation():
    with pytest.raises(ReplayError):
        ReplayParams(top_k=0, eta=0.5, gamma=1.0, delta=0.0, capacity_factor=1.0).validate()
    with pytest.raises(ReplayError):
        ReplayParams(top_k=2, eta=0.5, gamma=1.0, delta=0.0, capacity_factor=0.0).validate()


def test_max_steps_zero_is_refused(scores_dir, tmp_path):
    params = ReplayParams(
        top_k=2, eta=0.5, gamma=1.0, delta=0.0, capacity_factor=0.5
    )
    with pytest.raises(ReplayError, match="max_steps"):
        run_replay(scores_dir, tmp_path / "zero", params, max_steps=0)
