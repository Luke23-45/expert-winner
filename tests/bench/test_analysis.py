"""Paired-seed analysis: effects, inventory honesty, Holm, immutability."""

from __future__ import annotations

import sys

import numpy as np
import pytest

from moe_bench.bench.analysis import analyze_plan, holm_adjust, paired_effect
from moe_bench.bench.launcher import launch, prepare_run_dir
from moe_bench.bench.protocol import default_protocol, write_plan
from moe_bench.data.errors import BenchError


def _bootstrap_free_protocol():
    import dataclasses

    return dataclasses.replace(
        default_protocol(
            seeds=(1, 2, 3),
            arm_ids=("M0", "M2", "M3"),
            capacity_names=("disabled", "stress_075"),
            token_budget=100,
            data_manifest_sha256="a" * 64,
            seed_provenance="power-calculated",
            bootstrap_replicates=200,
        ),
    )


@pytest.fixture(scope="module")
def analyzed(tmp_path_factory):
    root = tmp_path_factory.mktemp("analysis")
    protocol = _bootstrap_free_protocol()
    plan_path = root / "plan.json"
    plan = write_plan(protocol, plan_path)
    run_root = root / "runs"

    # NLL values chosen so the M3-M2 stress paired effect is -1/15.
    nll = {
        ("M3", "stress_075"): {1: 2.0, 2: 2.2, 3: 2.4},
        ("M2", "stress_075"): {1: 2.1, 2: 2.2, 3: 2.5},
        ("M0", "stress_075"): {1: 2.3, 2: 2.3, 3: 2.6},
        ("M3", "disabled"): {1: 1.9, 2: 1.9, 3: 2.0},
        ("M2", "disabled"): {1: 1.9, 2: 1.9, 3: 2.0},
        ("M0", "disabled"): {1: 1.9, 2: 1.9, 3: 2.0},
    }
    for cell in plan["cells"]:
        run_dir = prepare_run_dir(run_root, cell["cell_id"], plan)
        launch([sys.executable, "-c", "pass"], run_dir)
        if (cell["arm_id"], cell["capacity_name"]) in nll:
            import json

            (run_dir / "summary.json").write_text(
                json.dumps(
                    {
                        "validation_nll": nll[
                            (cell["arm_id"], cell["capacity_name"])
                        ][cell["seed"]]
                    }
                ),
                encoding="utf-8",
            )
    analysis = analyze_plan(plan_path, run_root)
    return plan, run_root, analysis


def test_paired_effect_mathematics():
    effect = paired_effect(
        {1: 2.0, 2: 2.2, 3: 2.4},
        {1: 2.1, 2: 2.2, 3: 2.5},
        bootstrap_replicates=200,
        seed=0,
    )
    assert effect["status"] == "ok"
    assert effect["n"] == 3
    assert effect["mean_effect"] == pytest.approx(-1.0 / 15.0)
    lower, upper = effect["interval_95"]
    assert lower <= effect["mean_effect"] <= upper


def test_paired_effect_reports_unpaired_seeds():
    effect = paired_effect({1: 1.0, 9: 9.0}, {1: 2.0}, bootstrap_replicates=10, seed=0)
    assert effect["n"] == 1
    assert effect["unpaired_treatment_seeds"] == [9]


def test_primary_contrast_and_inventory(analyzed):
    plan, run_root, analysis = analyzed
    primary = analysis["primary_contrast"]["effect"]
    assert primary["status"] == "ok"
    assert primary["mean_effect"] == pytest.approx(-1.0 / 15.0)
    inventory = analysis["run_inventory"]
    # 3 arms x 2 capacities x 3 seeds = 18 cells, all present and analyzed.
    assert inventory["cells_total"] == 18
    assert inventory["succeeded_with_summary"] == 18
    assert inventory["missing"] == 0


def test_missing_and_failed_runs_are_reported(tmp_path):
    protocol = _bootstrap_free_protocol()
    plan_path = tmp_path / "plan.json"
    plan = write_plan(protocol, plan_path)
    run_root = tmp_path / "runs"
    cells = plan["cells"]
    # Fill only the M2/M3 stress cells (with summaries); leave everything
    # else missing; fail one of the filled ones AFTER giving it a summary.
    for cell in cells:
        if cell["capacity_name"] != "stress_075":
            continue
        if cell["arm_id"] not in ("M2", "M3"):
            continue
        run_dir = prepare_run_dir(run_root, cell["cell_id"], plan)
        launch([sys.executable, "-c", "pass"], run_dir)
        import json

        (run_dir / "summary.json").write_text(
            json.dumps({"validation_nll": 2.0 + 0.1 * cell["seed"]}),
            encoding="utf-8",
        )
        if cell["arm_id"] == "M3" and cell["seed"] == 1:
            state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
            state["state"] = "FAILED"
            (run_dir / "state.json").write_text(
                json.dumps(state), encoding="utf-8"
            )
    analysis = analyze_plan(plan_path, run_root)
    inventory = analysis["run_inventory"]
    assert inventory["missing"] == 12
    assert inventory["failed"] == 1
    # One intact pair (seeds 2, 3) survives; the failed seed is excluded by
    # absence, never by outcome.
    primary = analysis["primary_contrast"]["effect"]
    assert primary["n"] == 2


def test_succeeded_run_without_summary_is_a_violation(tmp_path):
    protocol = _bootstrap_free_protocol()
    plan_path = tmp_path / "plan.json"
    plan = write_plan(protocol, plan_path)
    run_root = tmp_path / "runs"
    for cell in plan["cells"]:
        run_dir = prepare_run_dir(run_root, cell["cell_id"], plan)
        launch([sys.executable, "-c", "pass"], run_dir)
        is_primary_treatment = (
            cell["arm_id"] == "M3" and cell["capacity_name"] == "stress_075"
        )
        if not is_primary_treatment:
            import json

            (run_dir / "summary.json").write_text(
                '{"validation_nll": 1.5}', encoding="utf-8"
            )
    with pytest.raises(BenchError, match="summary.json"):
        analyze_plan(plan_path, run_root)


def test_holm_adjustment_matches_the_definition():
    adjusted = holm_adjust([0.01, 0.04, 0.03])
    assert adjusted == pytest.approx([0.03, 0.06, 0.06])
    assert holm_adjust([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def test_analysis_is_immutable_and_writes_report(analyzed):
    plan, run_root, analysis = analyzed
    assert (run_root / "report.md").is_file()
    # The report title is deterministic (analysis.py _render_report).
    assert "# Track B paired-seed analysis" in (
        run_root / "report.md"
    ).read_text(encoding="utf-8")
    # The fixture returns the plan dict, not its path; the plan file sits
    # next to the runs dir (fixture layout: root/plan.json, root/runs/).
    with pytest.raises(BenchError, match="immutable"):
        analyze_plan(run_root.parent / "plan.json", run_root)


def test_bootstrap_p_values_are_well_formed(analyzed):
    _, _, analysis = analyzed
    for item in analysis["secondary_comparisons"]:
        effect = item["effect"]
        if effect["status"] == "ok":
            assert 0.0 <= effect["p_value_bootstrap"] <= 1.0
            assert 0.0 <= item["p_value_holm"] <= 1.0


def test_succeeded_run_with_skipped_steps_fails_analysis(tmp_path):
    from moe_bench.bench.telemetry import RoutingTelemetryWriter, make_record

    protocol = _bootstrap_free_protocol()
    plan_path = tmp_path / "plan.json"
    plan = write_plan(protocol, plan_path)
    run_root = tmp_path / "runs"
    for index, cell in enumerate(plan["cells"]):
        run_dir = prepare_run_dir(run_root, cell["cell_id"], plan)
        launch([sys.executable, "-c", "pass"], run_dir)
        (run_dir / "summary.json").write_text('{"validation_nll": 2.0}', encoding="utf-8")
        if index == 0:
            tel_dir = run_dir / "telemetry"
            tel_dir.mkdir(parents=True, exist_ok=True)
            writer = RoutingTelemetryWriter(
                tel_dir / "rank00000.jsonl", experts=8, top_k=2
            )
            writer.write(
                make_record(
                    run_id=cell["cell_id"],
                    seed=cell["seed"],
                    arm=cell["arm_id"],
                    step=1,
                    layer_id=1,
                    scope="global",
                    controller_input="requested",
                    batch_tokens=8,
                    top_k=2,
                    requested=[2] * 8,
                    admitted=[2] * 8,
                    capacity=None,
                    bias_before=[0.0] * 8,
                    bias_after=[0.0] * 8,
                    controller_metrics={"optimizer_update_applied": False},
                )
            )
            writer.finish()
    with pytest.raises(BenchError, match="skipped optimizer"):
        analyze_plan(plan_path, run_root)

    # Also catch skipped iterations reported in stdout.log.
    run_root2 = tmp_path / "runs2"
    plan2_path = tmp_path / "plan2.json"
    plan2 = write_plan(protocol, plan2_path)
    for index, cell in enumerate(plan2["cells"]):
        run_dir = prepare_run_dir(run_root2, cell["cell_id"], plan2)
        launch([sys.executable, "-c", "pass"], run_dir)
        (run_dir / "summary.json").write_text('{"validation_nll": 2.0}', encoding="utf-8")
        if index == 0:
            (run_dir / "logs" / "stdout.log").write_text(
                "iteration 1/10 | skipped iterations: 1\n", encoding="utf-8"
            )
    with pytest.raises(BenchError, match="skipped optimizer"):
        analyze_plan(plan2_path, run_root2)
