"""CLI exit codes and offline verify behavior."""

from __future__ import annotations

import pytest

from moe_bench.cli import main
from tests.conftest import FakeTokenizer, build_fake_dataset


def test_verify_on_empty_root_is_incomplete(tmp_path):
    exit_code = main(["data", "verify", "--data-root", str(tmp_path)])
    assert exit_code == 1  # budget unfrozen -> INCOMPLETE


def test_verify_allow_incomplete_on_empty_root_passes(tmp_path):
    exit_code = main(
        ["data", "verify", "--allow-incomplete", "--data-root", str(tmp_path)]
    )
    assert exit_code == 0  # everything skipped loudly, nothing failed


def test_verify_on_completed_fixture_passes(settings, tmp_path):
    from moe_bench.data import pipeline
    from tests.conftest import FAKE_COMMIT, FAKE_TOKENIZER_COMMIT

    dataset = build_fake_dataset(
        tmp_path,
        settings,
        extra_rows={
            "sample/10BT/000_00000.parquet": [
                (f"cli-a-{i:02d}", f"cli filler alpha {i}", 10 + i) for i in range(10)
            ],
            "sample/10BT/000_00001.parquet": [
                (f"cli-b-{i:02d}", f"cli filler beta {i}", 12 + i) for i in range(10)
            ],
        },
    )
    pipeline.stage_build_documents(settings, dataset)
    pipeline.stage_assign_splits(settings, dataset)
    pipeline.stage_tokenize(settings, dataset, tokenizer=FakeTokenizer())
    pipeline.stage_build_order(settings, dataset, 17)
    pipeline.stage_pack(settings, dataset, 17)
    # Verify must run with the SAME settings the fixture was built with:
    # the build identity binds sequence_length (and revisions), so CLI
    # defaults would compute a different build_id and rightly fail.
    exit_code = main(
        [
            "data", "verify", "--allow-incomplete", "--data-root", str(tmp_path),
            "--set", f"data.revision={FAKE_COMMIT}",
            "--set", f"tokenizer.revision={FAKE_TOKENIZER_COMMIT}",
            "--set", "data.sequence_length=8",
            "--set", "build.flush_documents=2",
            "--set", "build.flush_rows=4",
        ]
    )
    assert exit_code == 0


def test_unknown_data_command_is_a_usage_error():
    with pytest.raises(SystemExit) as excinfo:
        main(["data", "no-such-stage"])
    assert excinfo.value.code == 2


def test_bad_override_is_reported_not_raised(tmp_path):
    exit_code = main(
        [
            "data",
            "verify",
            "--data-root",
            str(tmp_path),
            "--set",
            "data.revision=short-sha",
        ]
    )
    assert exit_code == 1  # ConfigError mapped to exit 1


def test_version_flag():
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == 0


def test_replay_run_and_analyze_end_to_end(tmp_path):
    from tests.replay.conftest import make_scores

    scores = make_scores(tmp_path)
    out = tmp_path / "run"
    exit_code = main(
        [
            "replay", "run",
            "--scores", str(scores),
            "--out", str(out),
            "--max-steps", "6",
        ]
    )
    assert exit_code == 0
    exit_code = main(
        ["replay", "analyze", "--run-dir", str(out), "--bootstrap", "100"]
    )
    assert exit_code == 0
    assert (out / "report.md").is_file()


def test_replay_run_refuses_existing_output(tmp_path):
    from tests.replay.conftest import make_scores

    scores = make_scores(tmp_path)
    out = tmp_path / "run"
    assert main(["replay", "run", "--scores", str(scores), "--out", str(out),
                 "--max-steps", "2"]) == 0
    assert main(["replay", "run", "--scores", str(scores), "--out", str(out),
                 "--max-steps", "2"]) == 1


def test_replay_analyze_on_incomplete_run_fails(tmp_path):
    from tests.replay.conftest import make_scores

    scores = make_scores(tmp_path)
    out = tmp_path / "partial"
    assert main(["replay", "run", "--scores", str(scores), "--out", str(out),
                 "--max-steps", "2"]) == 0
    import os

    os.unlink(out / "replay_manifest.json")
    assert main(["replay", "analyze", "--run-dir", str(out)]) == 1


def test_export_megatron_end_to_end(settings, tmp_path):
    from moe_bench.data import pipeline
    from tests.conftest import FakeTokenizer, build_fake_dataset

    dataset = build_fake_dataset(
        tmp_path,
        settings,
        extra_rows={
            "sample/10BT/000_00000.parquet": [
                (f"cli-ex-a-{i:02d}", f"cli export filler alpha {i}", 10 + i)
                for i in range(20)
            ],
            "sample/10BT/000_00001.parquet": [
                (f"cli-ex-b-{i:02d}", f"cli export filler beta {i}", 12 + i)
                for i in range(20)
            ],
        },
    )
    pipeline.stage_build_documents(settings, dataset)
    pipeline.stage_assign_splits(settings, dataset)
    pipeline.stage_tokenize(settings, dataset, tokenizer=FakeTokenizer())

    prefix = tmp_path / "fineweb_train_smoke"
    exit_code = main(
        [
            "export", "megatron",
            "--split", "train",
            "--out-prefix", str(prefix),
            "--data-root", str(tmp_path),
            "--max-docs", "3",
        ]
    )
    assert exit_code == 0
    assert (prefix.parent / "fineweb_train_smoke.bin").is_file()
    assert (prefix.parent / "fineweb_train_smoke.idx").is_file()
    exit_code = main(["export", "verify", "--prefix", str(prefix)])
    assert exit_code == 0


def test_bench_plan_preflight_launch_analyze_end_to_end(tmp_path, capsys):
    import json as json_module
    import sys as sys_module

    plan_path = tmp_path / "plan.json"
    assert (
        main(
            [
                "bench", "plan",
                "--out", str(plan_path),
                "--seeds", "1,2",
                "--arms", "M0,M2,M3",
                "--capacities", "disabled,stress_075",
                "--token-budget", "4096",
                "--data-manifest-sha", "a" * 64,
            ]
        )
        == 0
    )
    plan = json_module.loads(plan_path.read_text(encoding="utf-8"))
    assert plan["cell_count"] == 3 * 2 * 2

    assert (
        main(["bench", "preflight", "--plan", str(plan_path), "--allow-skipped"])
        == 0
    )

    run_root = tmp_path / "runs"
    for cell in plan["cells"]:
        exit_code = main(
            [
                "bench", "launch",
                "--plan", str(plan_path),
                "--cell-id", cell["cell_id"],
                "--out-root", str(run_root),
                "--",
                sys_module.executable, "-c", "pass",
            ]
        )
        assert exit_code == 0
        summary = run_root / cell["cell_id"] / "summary.json"
        delta = 0.01 if cell["arm_id"] == "M3" else 0.0
        summary.write_text(
            json_module.dumps({"validation_nll": 1.0 + delta * cell["seed"]}),
            encoding="utf-8",
        )
        # Analysis fail-closes on succeeded cells without requested-count
        # telemetry (Step 1 primary outcome); the mock launch must emit a
        # full coverage grid (steps 1-100 x 12 layers).
        from moe_bench.bench.telemetry import RoutingTelemetryWriter, make_record

        tel_dir = run_root / cell["cell_id"] / "telemetry"
        tel_dir.mkdir(parents=True, exist_ok=True)
        if cell["capacity_name"] == "stress_075":
            requested = [1408] + [384] * 7 if cell["arm_id"] == "M2" else [512] * 8
            admitted = [384] * 8
            capacity = [384] * 8
        else:
            requested = admitted = [512] * 8
            capacity = None
        writer = RoutingTelemetryWriter(
            tel_dir / "rank00000.jsonl", experts=8, top_k=2
        )
        for step in range(1, 101):
            for layer in range(12):
                writer.write(make_record(
                    run_id=cell["cell_id"], seed=cell["seed"],
                    arm=cell["arm_id"], step=step, layer_id=layer,
                    scope="global",
                    controller_input={
                        "M0": "none", "M2": "admitted",
                    }.get(cell["arm_id"], "requested"),
                    batch_tokens=sum(requested) // 2, capacity_rows=[sum(requested) // 2], top_k=2,
                    requested=requested, admitted=admitted, capacity=capacity,
                    bias_before=[0.0] * 8, bias_after=[0.0] * 8,
                    controller_metrics={"optimizer_update_applied": True},
                ))
        writer.finish()
        # D8 pairing record: identical hashes across arms/capacities
        # within each seed.
        (tel_dir / "pairing_rank00000.json").write_text(
            json_module.dumps(
                {
                    "run_id": cell["cell_id"],
                    "seed": cell["seed"],
                    "rank": 0,
                    "first_batch_hash": f"{cell['seed']:064x}",
                    "initial_weight_checksum": f"{cell['seed'] + 1000:064x}",
                }
            ),
            encoding="utf-8",
        )
        # Adapter runtime record (rank 0, world_size 1): required for
        # confirmatory analysis of succeeded runs.
        (tel_dir / "adapter_runtime.json").write_text(
            json_module.dumps({"world_size": 1}), encoding="utf-8"
        )

    assert (
        main(["bench", "analyze", "--plan", str(plan_path), "--run-root", str(run_root)])
        == 0
    )
    # Primary outcome is requested-TV, not NLL.
    out = capsys.readouterr().out
    assert "primary Δ_TV:" in out
    assert "primary Δ_NLL" not in out
    assert (run_root / "report.md").is_file()
    assert (run_root / "analysis.json").is_file()


def test_bench_launch_refuses_unknown_cell(tmp_path):
    from moe_bench.bench.protocol import default_protocol, write_plan

    plan_path = tmp_path / "plan.json"
    write_plan(
        default_protocol(seeds=(1,), arm_ids=("M0", "M2", "M3")), plan_path
    )
    assert (
        main(
            [
                "bench", "launch",
                "--plan", str(plan_path),
                "--cell-id", "not-a-cell",
                "--out-root", str(tmp_path / "runs"),
                "--",
                "true",
            ]
        )
        == 1
    )


def test_bench_plan_seed_defaults_and_dev_marking(tmp_path):
    import json as json_module

    from moe_bench.bench.protocol import CONFIRMATORY_SEEDS

    plan_path = tmp_path / "plan.json"
    assert main(["bench", "plan", "--out", str(plan_path)]) == 0
    plan = json_module.loads(plan_path.read_text(encoding="utf-8"))
    assert plan["plan_kind"] == "confirmatory"
    assert tuple(plan["protocol"]["seeds"]) == CONFIRMATORY_SEEDS

    dev_path = tmp_path / "dev-plan.json"
    assert (
        main(
            [
                "bench", "plan",
                "--out", str(dev_path),
                "--plan-kind", "dev",
                "--arms", "M0,M1,M2,M3,M4,M6",
            ]
        )
        == 0
    )
    dev = json_module.loads(dev_path.read_text(encoding="utf-8"))
    assert dev["plan_kind"] == "dev"
    assert dev["protocol"]["seeds"] == [999]
    assert "complete" not in dev  # derived at load, never stored

    # Seed 999 in a confirmatory plan is refused.
    bad_path = tmp_path / "bad-plan.json"
    assert (
        main(["bench", "plan", "--out", str(bad_path), "--seeds", "999"]) == 1
    )
    assert not bad_path.exists()


def test_bench_plan_gate_requires_evidence(tmp_path):
    import json as json_module

    from moe_bench.bench.protocol import pending_gate_evidence

    # Bare --gate-arm is refused (no evidence).
    bare_path = tmp_path / "bare.json"
    assert (
        main(
            [
                "bench", "plan", "--out", str(bare_path),
                "--arms", "M0,M2,M3,M6", "--gate-arm", "M6",
            ]
        )
        == 1
    )
    assert not bare_path.exists()

    # With passed distinct-ref evidence it records the gate.
    evidence = pending_gate_evidence()
    evidence["status"] = "passed"
    for entry in evidence["gpu_smoke_checklist"]:
        entry["status"] = "passed"
        entry["evidence_ref"] = f"runs/m6-dev999-{entry['capacity_name']}"
    evidence_path = tmp_path / "m6-evidence.json"
    evidence_path.write_text(json_module.dumps(evidence), encoding="utf-8")
    plan_path = tmp_path / "gated.json"
    assert (
        main(
            [
                "bench", "plan", "--out", str(plan_path),
                "--arms", "M0,M2,M3,M6", "--gate-arm", "M6",
                "--gate-evidence", f"M6={evidence_path}",
            ]
        )
        == 0
    )
    plan = json_module.loads(plan_path.read_text(encoding="utf-8"))
    assert plan["protocol"]["arm_params"]["M6"]["gate_passed"] is True
