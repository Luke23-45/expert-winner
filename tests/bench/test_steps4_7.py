"""Steps 4-7 freeze tests: eval protocol, analysis labels, waves, export."""

from __future__ import annotations

import dataclasses

import pytest

from moe_bench.bench.export_manifest import (
    build_export_manifest,
    plan_hf_upload,
    verify_export_manifest,
    write_export_manifest,
)
from moe_bench.bench.launch_builder import LaunchConfig, build_run_command
from moe_bench.bench.metrics import primary_contrast_inference
from moe_bench.bench.protocol import (
    ANTI_PEEKING_STATEMENT,
    CONFIRMATORY_SEEDS,
    DEV_SEED,
    EVAL_INTERVAL,
    EVAL_ITERS,
    default_protocol,
    plan_matrix,
    write_plan,
)
from moe_bench.bench.waves import (
    WAVES,
    check_hard_abort,
    execution_units,
    wave_by_name,
    wave_cells,
)
from moe_bench.data.errors import BenchError

# -- Step 4: eval protocol -------------------------------------------------


def _env(tmp_path):
    root = tmp_path
    megatron = root / "Megatron-LM"
    megatron.mkdir(exist_ok=True)
    (megatron / "pretrain_gpt.py").write_text("# entry\n")
    for name in ("train", "valid", "test", "fineweb_test"):
        (root / f"data_{name}.bin").write_text("bin\n")
        (root / f"data_{name}.idx").write_text("idx\n")
    tokenizer = root / "tokenizer"
    tokenizer.mkdir(exist_ok=True)
    sitecustomize = root / "sitecustomize"
    sitecustomize.mkdir(exist_ok=True)
    (sitecustomize / "sitecustomize.py").write_text("# bootstrap\n")
    return root, megatron, tokenizer, sitecustomize


def _config(tmp_path, **overrides):
    root, megatron, tokenizer, sitecustomize = _env(tmp_path)
    values = dict(
        megatron_root=megatron,
        megatron_script=None,
        nproc_per_node=1,
        device_ids=None,
        data_train_prefix=root / "data_train",
        data_valid_prefix=root / "data_valid",
        tokenizer_dir=tokenizer,
        sitecustomize_dir=sitecustomize,
        allow_incomplete_plan=True,
    )
    values.update(overrides)
    return LaunchConfig(**values)


def _plan(tmp_path, **kwargs):
    kwargs.setdefault("arm_ids", ("M0", "M2", "M3"))
    return write_plan(default_protocol(**kwargs), tmp_path / "plan.json")


def test_confirmatory_argv_has_frozen_eval_and_no_test_or_split(tmp_path):
    plan = _plan(tmp_path)
    cell_id = plan["cells"][0]["cell_id"]
    argv = build_run_command(plan, cell_id, _config(tmp_path))["argv"]
    joined = dict(zip(argv, argv[1:]))
    assert joined["--eval-interval"] == str(EVAL_INTERVAL) == "50"
    assert joined["--eval-iters"] == str(EVAL_ITERS) == "10"
    assert "--valid-data-path" in joined
    assert "--test-data-path" not in argv
    assert "--split" not in argv
    assert not any(a.startswith("--split") for a in argv)


def test_confirmatory_rejects_test_prefix_and_test_named_valid(tmp_path):
    plan = _plan(tmp_path)
    cell_id = plan["cells"][0]["cell_id"]
    with pytest.raises(BenchError, match="test split stays untouched"):
        build_run_command(
            plan, cell_id,
            _config(tmp_path, data_test_prefix=tmp_path / "data_test"),
        )
    with pytest.raises(BenchError, match="names a test split"):
        build_run_command(
            plan, cell_id,
            _config(tmp_path, data_valid_prefix=tmp_path / "data_fineweb_test"),
        )


def test_extras_cannot_smuggle_split_eval_or_test_flags(tmp_path):
    plan = _plan(tmp_path)
    cell_id = plan["cells"][0]["cell_id"]
    for extra in ("--split=969,30,1", "--eval-iters=1", "--eval-interval=1",
                  "--test-data-path=/x", "--valid-data-path=/x"):
        with pytest.raises(BenchError, match="denied"):
            build_run_command(
                plan, cell_id, _config(tmp_path, extra_args=(extra,))
            )


def test_dev_plan_may_carry_test_prefix(tmp_path):
    plan = _plan(tmp_path, plan_kind="dev")
    cell_id = plan["cells"][0]["cell_id"]
    argv = build_run_command(
        plan, cell_id,
        _config(tmp_path, data_test_prefix=tmp_path / "data_test"),
    )["argv"]
    assert "--test-data-path" in argv


def test_protocol_eval_and_analysis_fields_equality_frozen():
    protocol = default_protocol()
    assert (protocol.eval_interval, protocol.eval_iters) == (50, 10)
    assert protocol.eval_data_policy == "validation_only_test_untouched"
    assert protocol.primary_alpha == 0.05
    assert protocol.primary_hypothesis == "mean_d_greater_than_zero"
    assert protocol.stopping_rule == ANTI_PEEKING_STATEMENT
    for field_name, bad in (
        ("eval_interval", 10), ("eval_interval", 50.0),
        ("eval_iters", 1), ("eval_data_policy", "test_ok"),
        ("primary_alpha", 0.01), ("primary_alpha", True),
        ("primary_hypothesis", "two_sided"),
        ("stopping_rule", "stop when good"),
    ):
        with pytest.raises(BenchError, match=field_name):
            dataclasses.replace(protocol, **{field_name: bad}).validate()


# -- Step 5: analysis labels -----------------------------------------------


def test_primary_inference_alpha_directional_reject_flags():
    result = primary_contrast_inference(
        [0.01, 0.02, 0.03, 0.04, 0.05],
        bootstrap_replicates=200, bootstrap_seed=0,
    )
    assert result["alpha"] == 0.05
    assert result["directional"] is True
    assert result["hypothesis"] == "mean_d_greater_than_zero"
    assert result["multiplicity"] == "single_confirmatory_unadjusted"
    # All-positive diffs: exact permutation one-sided p = 1/32 < 0.05.
    assert result["exact_permutation"]["p_one_sided_greater"] == 1 / 32
    assert result["reject_h0_exact_permutation"] is True
    negative = primary_contrast_inference(
        [-0.01, -0.02, -0.03, -0.04, -0.05],
        bootstrap_replicates=200, bootstrap_seed=0,
    )
    assert negative["reject_h0_paired_t"] is False
    assert negative["reject_h0_exact_permutation"] is False


# -- Step 6: waves + hard abort --------------------------------------------


def test_wave_definitions_cover_full_sweep_exactly():
    by_name = {w.name: w for w in WAVES}
    assert by_name["wave0_dev_gates"].seeds == (DEV_SEED,)
    assert by_name["wave0_dev_gates"].plan_kind == "dev"
    assert by_name["wave1_seed17_mechanism_gate"].arms == ("M2", "M3", "M0", "M1")
    assert by_name["wave1_seed17_mechanism_gate"].seeds == (17,)
    assert by_name["wave2_phase1_core"].seeds == (23, 42, 101, 202)
    assert by_name["wave3_phase2_extension"].arms == ("M4", "M6")
    assert by_name["wave3_phase2_extension"].seeds == CONFIRMATORY_SEEDS
    confirmatory = sum(
        w.expected_cells for w in WAVES if w.plan_kind == "confirmatory"
    )
    assert confirmatory == 120  # 6 arms x 4 capacities x 5 seeds
    with pytest.raises(BenchError, match="unknown wave"):
        wave_by_name("wave9")


def test_wave_selection_and_execution_units_fail_closed():
    protocol = default_protocol(
        arm_ids=("M0", "M1", "M2", "M3", "M4", "M6"),
        gated_arms=("M1", "M4", "M6"),
        gate_evidence={
            arm: {
                "status": "passed",
                "gpu_smoke_checklist": [
                    {
                        "seed": DEV_SEED,
                        "capacity_name": name,
                        "capacity_factor": factor,
                        "status": "passed",
                        "evidence_ref": f"runs/{arm}-{name}",
                    }
                    for name, factor in (
                        ("stress_075", 0.75), ("disabled", None),
                        ("nominal_100", 1.0), ("slack_125", 1.25),
                    )
                ],
            }
            for arm in ("M1", "M4", "M6")
        },
    )
    cells = [c.to_dict() for c in plan_matrix(protocol)]
    assert len(cells) == 120
    wave1 = wave_by_name("wave1_seed17_mechanism_gate")
    selected = wave_cells(wave1, cells)
    assert len(selected) == 16
    assert [c["arm_id"] for c in selected[:4]] == ["M2"] * 4
    units = execution_units(wave1, cells)
    assert [u["unit_id"] for u in units] == [
        "wave1_seed17_mechanism_gate-M2-seed17",
        "wave1_seed17_mechanism_gate-M3-seed17",
        "wave1_seed17_mechanism_gate-M0-seed17",
        "wave1_seed17_mechanism_gate-M1-seed17",
    ]
    assert all(len(u["cells"]) == 4 for u in units)
    with pytest.raises(BenchError, match="missing"):
        wave_cells(wave1, [c for c in cells if c is not selected[0]])
    with pytest.raises(BenchError, match="duplicate"):
        wave_cells(wave1, cells + [selected[0]])


def _record(arm, capacity, seed=17, **overrides):
    record = {
        "arm_id": arm,
        "capacity_name": capacity,
        "seed": seed,
        "skipped_iters": 0,
        "requested_total": 1000,
        "expected_requested_total": 1000,
        "saturation_fraction": 0.5,
        "identity_hash": "abc123",
    }
    record.update(overrides)
    return record


def test_hard_abort_pass_and_each_rule_aborts():
    ok = [
        _record("M2", "disabled"), _record("M3", "disabled"),
        _record("M2", "stress_075"), _record("M3", "stress_075"),
    ]
    assert check_hard_abort(ok)["status"] == "pass"
    cases = [
        ([_record("M2", "disabled"), _record("M3", "disabled", identity_hash="x")],
         "disabled M2 != M3"),
        ([_record("M2", "nominal_100", skipped_iters=1)], "skipped_iters=1"),
        ([_record("M2", "nominal_100", requested_total=999)],
         "requested sum 999 != expected 1000"),
        ([_record("M3", "stress_075", saturation_fraction=0.0)],
         "no saturation at cf 0.75"),
    ]
    for records, match in cases:
        with pytest.raises(BenchError, match="HARD ABORT"):
            check_hard_abort(records)
        with pytest.raises(BenchError, match=match.replace("!=", "!=")):
            check_hard_abort(records)


def test_hard_abort_missing_evidence_fails_closed():
    with pytest.raises(BenchError, match="at least one"):
        check_hard_abort([])
    with pytest.raises(BenchError, match="both M2 and M3"):
        check_hard_abort([_record("M2", "disabled")])
    bad = _record("M2", "stress_075")
    del bad["saturation_fraction"]
    with pytest.raises(BenchError, match="saturation_fraction"):
        check_hard_abort([bad])
    with pytest.raises(BenchError, match="skipped_iters"):
        check_hard_abort([_record("M2", "nominal_100", skipped_iters=True)])


# -- Step 7: export manifest ------------------------------------------------


def _unit(tmp_path):
    unit = tmp_path / "unit"
    (unit / "telemetry").mkdir(parents=True)
    (unit / "telemetry" / "rank00000.jsonl").write_text("{}\n")
    (unit / "summary.json").write_text('{"validation_nll": 8.9}\n')
    (unit / "train.log").write_text("done\n")
    return unit


def test_export_manifest_build_verify_upload_plan(tmp_path):
    unit = _unit(tmp_path)
    manifest = build_export_manifest(
        "wave1-M2-seed17", unit, repo_id="hellxhell/expert-winner-results"
    )
    assert manifest["private"] is True
    assert [f["path"] for f in manifest["files"]] == [
        "summary.json", "telemetry/rank00000.jsonl", "train.log",
    ]
    assert all(len(f["sha256"]) == 64 for f in manifest["files"])
    path = write_export_manifest(unit, manifest)
    assert path.is_file()
    assert verify_export_manifest(unit, manifest)["status"] == "verified"
    plan = plan_hf_upload(manifest)
    assert plan["private"] is True and plan["never_overwrite"] is True
    assert plan["uploads"][0]["path_in_repo"].startswith(
        "units/wave1-M2-seed17/"
    )


def test_export_manifest_never_overwrites_and_detects_drift(tmp_path):
    unit = _unit(tmp_path)
    manifest = build_export_manifest("u1", unit, repo_id="o/r")
    write_export_manifest(unit, manifest)
    with pytest.raises(BenchError, match="never overwritten"):
        write_export_manifest(unit, manifest)
    (unit / "train.log").write_text("tampered\n")
    with pytest.raises(BenchError, match="drifted"):
        verify_export_manifest(unit, manifest)


def test_export_manifest_rejects_extra_missing_and_bad_ids(tmp_path):
    unit = _unit(tmp_path)
    manifest = build_export_manifest("u1", unit, repo_id="o/r")
    (unit / "extra.txt").write_text("x")
    with pytest.raises(BenchError, match="absent from the manifest"):
        verify_export_manifest(unit, manifest)
    (unit / "extra.txt").unlink()
    (unit / "train.log").unlink()
    with pytest.raises(BenchError, match="missing"):
        verify_export_manifest(unit, manifest)
    for bad_unit, bad_repo in (("../x", "o/r"), ("u1", "no-slash"), ("", "o/r")):
        with pytest.raises(BenchError, match="invalid"):
            build_export_manifest(bad_unit, unit, repo_id=bad_repo)
    with pytest.raises(BenchError, match="escapes"):
        build_export_manifest("u1", unit, repo_id="o/r", files=["../secret"])
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(BenchError, match="no files"):
        build_export_manifest("u1", empty, repo_id="o/r")
