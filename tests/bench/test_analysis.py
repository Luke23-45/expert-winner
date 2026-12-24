"""Paired-seed analysis: effects, inventory honesty, Holm, immutability."""

from __future__ import annotations

import sys

import pytest

from moe_bench.bench.analysis import analyze_plan, bootstrap_p_value, holm_adjust, paired_effect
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
            token_budget=4096,
            data_manifest_sha256="a" * 64,
            seed_provenance="power-calculated",
            bootstrap_replicates=200,
        ),
    )


def _write_pairing(run_dir, cell, *, batch_hash=None, weight_hash=None):
    import json

    tel_dir = run_dir / "telemetry"
    tel_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cell["seed"])
    record = {
        "run_id": cell["cell_id"],
        "seed": seed,
        "rank": 0,
        # Identical across arms/capacities within a seed (D8 parity).
        "first_batch_hash": batch_hash or f"{seed:064x}",
        "initial_weight_checksum": weight_hash or f"{seed + 1000:064x}",
    }
    (tel_dir / "pairing_rank00000.json").write_text(
        json.dumps(record), encoding="utf-8"
    )


def _write_telemetry(run_dir, cell, requested, admitted, capacity, bias_after=None):
    from moe_bench.bench.telemetry import RoutingTelemetryWriter, make_record

    tel_dir = run_dir / "telemetry"
    tel_dir.mkdir(parents=True, exist_ok=True)
    writer = RoutingTelemetryWriter(tel_dir / "rank00000.jsonl", experts=8, top_k=2)
    for step in range(1, 101):
        for layer in range(12):
            writer.write(make_record(
                run_id=cell["cell_id"], seed=cell["seed"], arm=cell["arm_id"],
                step=step, layer_id=layer, scope="global",
                controller_input={"M0": "none", "M2": "admitted"}.get(cell["arm_id"], "requested"),
                batch_tokens=sum(requested) // 2, capacity_rows=[sum(requested) // 2], top_k=2,
                requested=requested, admitted=admitted, capacity=capacity,
                bias_before=[0.0] * 8,
                bias_after=bias_after or [0.0] * 8,
                controller_metrics={"optimizer_update_applied": True},
            ))
    writer.finish()
    _write_pairing(run_dir, cell)
    # The adapter writes adapter_runtime.json on rank 0 at install;
    # confirmatory analysis requires world_size strict int 1 in it.
    import json

    (tel_dir / "adapter_runtime.json").write_text(
        json.dumps({"world_size": 1}), encoding="utf-8"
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
        if cell["capacity_name"] == "stress_075":
            requested = [1408] + [384] * 7 if cell["arm_id"] == "M2" else [512] * 8
            bias_after = [0.1] + [0.0] * 7 if cell["arm_id"] == "M3" else None
            _write_telemetry(run_dir, cell, requested, [384] * 8, [384] * 8, bias_after)
        else:
            _write_telemetry(run_dir, cell, [512] * 8, [512] * 8, None)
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
    # TV([1408,384x7]) - TV(uniform); identical across seeds.
    from moe_bench.bench.metrics import balance_metrics

    expected_tv = balance_metrics([1408] + [384] * 7)["requested_tv"]
    assert primary["mean_effect"] == pytest.approx(expected_tv)
    secondary = analysis["secondary_nll_contrast"]["effect"]
    assert secondary["mean_effect"] == pytest.approx(-1.0 / 15.0)
    inventory = analysis["run_inventory"]
    # 3 arms x 2 capacities x 3 seeds = 18 cells, all present and analyzed.
    assert inventory["cells_total"] == 18
    assert inventory["succeeded_with_summary"] == 18
    assert inventory["missing"] == 0
    assert analysis["plan_kind"] == "confirmatory"
    assert analysis["pairing_parity"]["status"] == "parity_verified"
    divergence = analysis["bias_divergence_m2_vs_m3"]
    assert divergence["stress_075"] == {str(s): pytest.approx(0.1) for s in (1, 2, 3)}
    assert divergence["disabled"] == {str(s): pytest.approx(0.0) for s in (1, 2, 3)}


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
        _write_telemetry(run_dir, cell, [512] * 8, [384] * 8, [384] * 8)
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
    assert analysis["secondary_nll_contrast"]["effect"]["n"] == 2


def test_succeeded_run_without_summary_is_a_violation(tmp_path):
    protocol = _bootstrap_free_protocol()
    plan_path = tmp_path / "plan.json"
    plan = write_plan(protocol, plan_path)
    run_root = tmp_path / "runs"
    for cell in plan["cells"]:
        run_dir = prepare_run_dir(run_root, cell["cell_id"], plan)
        launch([sys.executable, "-c", "pass"], run_dir)
        if cell["capacity_name"] == "stress_075":
            _write_telemetry(run_dir, cell, [512] * 8, [384] * 8, [384] * 8)
        else:
            _write_telemetry(run_dir, cell, [512] * 8, [512] * 8, None)
        is_primary_treatment = (
            cell["arm_id"] == "M3" and cell["capacity_name"] == "stress_075"
        )
        if not is_primary_treatment:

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
                    batch_tokens=8, capacity_rows=[8],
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
            (tel_dir / "adapter_runtime.json").write_text(
                '{"world_size": 1}', encoding="utf-8"
            )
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


def test_succeeded_run_without_telemetry_is_a_violation(tmp_path):
    protocol = _bootstrap_free_protocol()
    plan_path = tmp_path / "plan.json"
    plan = write_plan(protocol, plan_path)
    run_root = tmp_path / "runs"
    for cell in plan["cells"]:
        run_dir = prepare_run_dir(run_root, cell["cell_id"], plan)
        launch([sys.executable, "-c", "pass"], run_dir)
        (run_dir / "summary.json").write_text('{"validation_nll": 1.5}', encoding="utf-8")
        if cell["arm_id"] != "M0":
            if cell["capacity_name"] == "stress_075":
                _write_telemetry(run_dir, cell, [512] * 8, [384] * 8, [384] * 8)
            else:
                _write_telemetry(run_dir, cell, [512] * 8, [512] * 8, None)
    with pytest.raises(BenchError, match="without telemetry"):
        analyze_plan(plan_path, run_root)


def test_bootstrap_p_value_is_centered_at_null():
    # Strong consistent effect: p must be small, not ~0.5 (centering bug).
    strong = bootstrap_p_value([1.0, 1.1, 0.9, 1.05, 0.95], replicates=2000, seed=0)
    assert strong < 0.05
    # Mean exactly zero: every centered replicate is >= |observed| = 0.
    null = bootstrap_p_value([1.0, -1.0, 2.0, -2.0], replicates=2000, seed=0)
    assert null == 1.0


def _small_plan_runs(tmp_path, protocol, *, pairing=True, mismatch=False):
    import json

    plan_path = tmp_path / "plan.json"
    plan = write_plan(protocol, plan_path)
    run_root = tmp_path / "runs"
    for index, cell in enumerate(plan["cells"]):
        run_dir = prepare_run_dir(run_root, cell["cell_id"], plan)
        launch([sys.executable, "-c", "pass"], run_dir)
        (run_dir / "summary.json").write_text(
            json.dumps({"validation_nll": 2.0}), encoding="utf-8"
        )
        if cell["capacity_name"] == "stress_075":
            _write_telemetry(run_dir, cell, [512] * 8, [384] * 8, [384] * 8)
        else:
            _write_telemetry(run_dir, cell, [512] * 8, [512] * 8, None)
        if not pairing:
            (run_dir / "telemetry" / "pairing_rank00000.json").unlink()
        elif mismatch and index == 0:
            _write_pairing(run_dir, cell, batch_hash="f" * 64)
    return plan_path, run_root


def test_pairing_parity_mismatch_fails_analysis(tmp_path):
    protocol = _bootstrap_free_protocol()
    import dataclasses

    protocol = dataclasses.replace(protocol, seeds=(1,))
    plan_path, run_root = _small_plan_runs(tmp_path, protocol, mismatch=True)
    with pytest.raises(BenchError, match="pairing parity violated"):
        analyze_plan(plan_path, run_root)


def test_confirmatory_run_without_pairing_record_fails_analysis(tmp_path):
    import dataclasses

    protocol = dataclasses.replace(_bootstrap_free_protocol(), seeds=(1,))
    plan_path, run_root = _small_plan_runs(tmp_path, protocol, pairing=False)
    with pytest.raises(BenchError, match="without a D8 pairing record"):
        analyze_plan(plan_path, run_root)


def test_dev_plan_analysis_is_marked_and_pairing_not_captured(tmp_path):
    protocol = default_protocol(
        plan_kind="dev",
        arm_ids=("M0", "M2", "M3"),
        capacity_names=("disabled", "stress_075"),
        bootstrap_replicates=200,
    )
    plan_path, run_root = _small_plan_runs(tmp_path, protocol, pairing=False)
    analysis = analyze_plan(plan_path, run_root)
    assert analysis["plan_kind"] == "dev"
    assert analysis["pairing_parity"]["status"] == "not_captured_dev_plan"
    assert any("DEV PLAN" in note for note in analysis["notes"])
    report = (run_root / "report.md").read_text(encoding="utf-8")
    assert "Plan kind: dev" in report


def test_partial_coverage_parity_and_primary_label(tmp_path):
    # Only M2/M3 stress cells succeed: parity must be PARTIAL against
    # the full plan cell set, and the primary contrast labeled
    # incomplete (subset plan), in both JSON and report.
    protocol = _bootstrap_free_protocol()
    plan_path = tmp_path / "plan.json"
    plan = write_plan(protocol, plan_path)
    run_root = tmp_path / "runs"
    for cell in plan["cells"]:
        if cell["capacity_name"] != "stress_075" or cell["arm_id"] not in (
            "M2", "M3",
        ):
            continue
        run_dir = prepare_run_dir(run_root, cell["cell_id"], plan)
        launch([sys.executable, "-c", "pass"], run_dir)
        _write_telemetry(run_dir, cell, [512] * 8, [384] * 8, [384] * 8)
        (run_dir / "summary.json").write_text(
            '{"validation_nll": 2.0}', encoding="utf-8"
        )
    analysis = analyze_plan(plan_path, run_root)
    parity = analysis["pairing_parity"]
    assert parity["status"] == "parity_partial"
    assert parity["expected_cells"] == 18
    assert parity["observed_cells"] == 6
    assert len(parity["missing_cells"]) == 12
    assert "first training microbatch" in parity["scope"]
    assert (
        analysis["primary_contrast"]["status_label"]
        == "incomplete_plan_not_confirmatory_complete"
    )
    report = (run_root / "report.md").read_text(encoding="utf-8")
    assert "parity_partial" in report
    assert "PARTIAL" in report
    assert "NOT confirmatory-complete" in report


def test_telemetry_rows_bound_to_cell_and_zero_bias_m0(tmp_path):
    import dataclasses
    import json

    protocol = dataclasses.replace(_bootstrap_free_protocol(), seeds=(1,))
    # (a) Telemetry row arm/run/seed mismatch is refused.
    plan_path, run_root = _small_plan_runs(tmp_path, protocol)
    # Rewrite one telemetry file with a foreign run_id.
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    cell = plan["cells"][0]
    tel = run_root / cell["cell_id"] / "telemetry" / "rank00000.jsonl"
    rows = [json.loads(line) for line in tel.read_text().splitlines()]
    rows[0]["run_id"] = "someone-else"
    tel.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    with pytest.raises(BenchError, match="does not belong"):
        analyze_plan(plan_path, run_root, out_dir=tmp_path / "out-a")

    # (b) M0 nonzero bias in telemetry: measurement-only violation.
    plan_path2, run_root2 = _small_plan_runs(tmp_path / "b", protocol)
    plan2 = json.loads(plan_path2.read_text(encoding="utf-8"))
    m0_cell = next(c for c in plan2["cells"] if c["arm_id"] == "M0")
    tel2 = run_root2 / m0_cell["cell_id"] / "telemetry" / "rank00000.jsonl"
    rows2 = [json.loads(line) for line in tel2.read_text().splitlines()]
    rows2[0]["bias_after"] = [0.1] + [0.0] * 7
    tel2.write_text(
        "\n".join(json.dumps(r) for r in rows2) + "\n", encoding="utf-8"
    )
    with pytest.raises(BenchError, match="measurement-only"):
        analyze_plan(plan_path2, run_root2, out_dir=tmp_path / "out-b")


def test_rank_filename_content_consistency(tmp_path):
    import dataclasses
    import json

    protocol = dataclasses.replace(_bootstrap_free_protocol(), seeds=(1,))
    plan_path, run_root = _small_plan_runs(tmp_path, protocol)
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    cell = plan["cells"][0]
    pairing = (
        run_root / cell["cell_id"] / "telemetry" / "pairing_rank00000.json"
    )
    record = json.loads(pairing.read_text(encoding="utf-8"))
    record["rank"] = 3  # filename says rank 0
    pairing.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(BenchError, match="filename rank"):
        analyze_plan(plan_path, run_root, out_dir=tmp_path / "out")

    # Non-canonical telemetry rank filename is refused.
    plan_path2, run_root2 = _small_plan_runs(tmp_path / "c", protocol)
    plan2 = json.loads(plan_path2.read_text(encoding="utf-8"))
    cell2 = plan2["cells"][0]
    tel_dir = run_root2 / cell2["cell_id"] / "telemetry"
    (tel_dir / "rank00000.jsonl").rename(tel_dir / "rank0.jsonl")
    with pytest.raises(BenchError, match="canonical"):
        analyze_plan(plan_path2, run_root2, out_dir=tmp_path / "out-c")
