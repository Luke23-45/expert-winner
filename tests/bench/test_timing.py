"""Timing-only harness: transform, order, parsing, execution, summary."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from moe_bench.bench import timing
from moe_bench.bench.adapters.megatron_62c063f2 import config_from_env
from moe_bench.bench.launch_builder import LaunchConfig, build_run_command
from moe_bench.bench.protocol import default_protocol, write_plan
from moe_bench.bench.timing import (
    EVIDENCE_STATUS,
    TimingSpec,
    build_timing_manifest,
    parse_megatron_timing_log,
    parse_nvidia_smi_csv,
    run_timing_phase,
    summarize_timing_roots,
    timing_specs,
    timing_stats,
    transform_command_for_timing,
)
from moe_bench.data import jsonlio
from moe_bench.data.errors import BenchError


@pytest.fixture()
def timing_env(tmp_path):
    megatron_root = tmp_path / "Megatron-LM"
    megatron_root.mkdir()
    (megatron_root / "pretrain_gpt.py").write_text("# entry\n", encoding="utf-8")
    for name in ("train", "validation"):
        (tmp_path / f"data_{name}.bin").write_text("bin\n", encoding="utf-8")
        (tmp_path / f"data_{name}.idx").write_text("idx\n", encoding="utf-8")
    tokenizer_dir = tmp_path / "tokenizer"
    tokenizer_dir.mkdir()
    sitecustomize_dir = tmp_path / "sitecustomize"
    sitecustomize_dir.mkdir()
    (sitecustomize_dir / "sitecustomize.py").write_text(
        "# bootstrap\n", encoding="utf-8"
    )
    protocol = default_protocol(
        plan_kind="dev",
        arm_ids=("M0", "M1", "M2", "M3", "M4", "M6"),
    )
    plan_path = tmp_path / "dev-plan.json"
    plan = write_plan(protocol, plan_path)
    config = LaunchConfig(
        megatron_root=megatron_root,
        megatron_script=None,
        nproc_per_node=1,
        device_ids=None,
        data_train_prefix=tmp_path / "data_train",
        data_valid_prefix=tmp_path / "data_validation",
        data_test_prefix=None,
        tokenizer_dir=tokenizer_dir,
        sitecustomize_dir=sitecustomize_dir,
        extra_args=(),
        scope="global",
        allow_incomplete_plan=True,
    )
    return {"plan": plan, "plan_path": plan_path, "config": config, "root": tmp_path}


def _cell(plan, arm_id, capacity_name):
    return next(
        cell
        for cell in plan["cells"]
        if cell["arm_id"] == arm_id and cell["capacity_name"] == capacity_name
    )


def _flag(argv, flag):
    return argv[argv.index(flag) + 1]


def test_timing_phase_orders_are_balanced_and_non_confirmatory():
    pilot = timing_specs("pilot", 15)
    assert [(s.arm_id, s.capacity_name, s.seed) for s in pilot] == [
        ("M0", "disabled", 999),
        ("M4", "stress_075", 999),
    ]

    matrix = timing_specs("matrix", 10)
    assert len(matrix) == 26
    matrix_cells = [s for s in matrix if s.role in ("matrix", "drift_reference_matrix")]
    assert len(matrix_cells) == 24
    assert {
        (s.arm_id, s.capacity_name) for s in matrix_cells
    } == {
        (arm, capacity)
        for arm in timing.TIMING_ARMS
        for capacity in timing.TIMING_CAPACITIES
    }
    assert matrix[0].role == "drift_reference_start"
    assert matrix[-1].role == "drift_reference_end"
    # Capacity position rotates by arm instead of always running disabled
    # first and stress last.
    first_capacity_by_arm = {}
    for spec in matrix_cells:
        first_capacity_by_arm.setdefault(spec.arm_id, spec.capacity_name)
    assert list(first_capacity_by_arm.values()) == [
        "disabled",
        "slack_125",
        "nominal_100",
        "stress_075",
        "disabled",
        "slack_125",
    ]

    sentinel = timing_specs("sentinel", 10)
    assert len(sentinel) == 6
    assert {s.seed for s in sentinel} == {998, 1000}
    assert not ({s.seed for s in sentinel} & {17, 23, 42, 101, 202})


def test_transform_changes_only_recorded_timing_overrides(timing_env):
    plan = timing_env["plan"]
    config = timing_env["config"]
    for arm_id in timing.TIMING_ARMS:
        for capacity_name in timing.TIMING_CAPACITIES:
            cell = _cell(plan, arm_id, capacity_name)
            command = build_run_command(plan, cell["cell_id"], config)
            spec = TimingSpec(
                index=1,
                phase="sentinel",
                role="seed_sentinel",
                arm_id=arm_id,
                capacity_name=capacity_name,
                seed=998,
                steps=10,
            )
            transformed = transform_command_for_timing(command, spec)
            argv = transformed["argv"]
            assert _flag(argv, "--train-iters") == "10"
            assert _flag(argv, "--eval-interval") == "11"
            assert _flag(argv, "--eval-iters") == "0"
            assert _flag(argv, "--log-interval") == "1"
            assert _flag(argv, "--seed") == "998"
            assert "--test-data-path" not in argv
            assert transformed["env"]["MOE_BENCH_PLAN_KIND"] == "timing"
            assert transformed["env"]["MOE_BENCH_TIMING_ONLY"] == "1"
            assert transformed["env"]["MOE_BENCH_PAD_EXPERTS_TO"] == "0"
            assert transformed["env"]["MOE_BENCH_RUN_ID"].startswith("timing-")
            assert transformed["evidence_status"] == EVIDENCE_STATUS
            diff_names = {(item["kind"], item["name"]) for item in transformed["diff"]}
            assert diff_names == {
                ("argv", "--train-iters"),
                ("argv", "--eval-interval"),
                ("argv", "--eval-iters"),
                ("argv", "--log-interval"),
                ("argv", "--seed"),
                ("env", "MOE_BENCH_SEED"),
                ("env", "MOE_BENCH_PLAN_KIND"),
                ("env", "MOE_BENCH_RUN_ID"),
                ("env", "MOE_BENCH_TIMING_ONLY"),
                ("env", "MOE_BENCH_PAD_EXPERTS_TO"),
            }


def test_transform_rejects_confirmatory_seed_and_tampered_builder(timing_env):
    plan = timing_env["plan"]
    cell = _cell(plan, "M3", "stress_075")
    command = build_run_command(plan, cell["cell_id"], timing_env["config"])
    with pytest.raises(BenchError, match="permitted timing seed"):
        transform_command_for_timing(
            command,
            TimingSpec(1, "sentinel", "seed_sentinel", "M3", "stress_075", 17, 10),
        )
    tampered = dict(command)
    tampered["argv"] = list(command["argv"]) + ["--test-data-path", "/tmp/test"]
    with pytest.raises(BenchError, match="test-data-path"):
        transform_command_for_timing(
            tampered,
            TimingSpec(1, "pilot", "pilot_extreme", "M3", "stress_075", 999, 15),
        )


def test_adapter_timing_mode_is_explicit_and_seed_restricted():
    base = {
        "MOE_BENCH_EXPERIMENT": "1",
        "MOE_BENCH_ARM": "requested",
        "MOE_BENCH_SCOPE": "global",
        "MOE_BENCH_TELEMETRY_DIR": "/tmp/telemetry",
        "MOE_BENCH_RUN_ID": "timing-matrix-01-M3-stress_075-seed998-steps10",
        "MOE_BENCH_SEED": "998",
        "MOE_BENCH_PLAN_KIND": "timing",
        "MOE_BENCH_TIMING_ONLY": "1",
    }
    config = config_from_env(base)
    assert config.plan_kind == "timing"
    assert config.timing_only is True
    assert config.seed == 998

    with pytest.raises(BenchError, match="TIMING_ONLY"):
        config_from_env({k: v for k, v in base.items() if k != "MOE_BENCH_TIMING_ONLY"})
    with pytest.raises(BenchError, match="only valid"):
        config_from_env({**base, "MOE_BENCH_PLAN_KIND": "dev", "MOE_BENCH_SEED": "999"})
    with pytest.raises(BenchError, match="non-confirmatory seeds"):
        config_from_env({**base, "MOE_BENCH_SEED": "17"})
    with pytest.raises(BenchError, match="timing-"):
        config_from_env({**base, "MOE_BENCH_RUN_ID": "cell-x"})
    with pytest.raises(BenchError, match="exactly '1'"):
        config_from_env({**base, "MOE_BENCH_TIMING_ONLY": "true"})


def _log_line(iteration, steps=5, elapsed_ms=1000.0, skipped=0, nan=0):
    return (
        f" [2026-12-26 00:00:00.000000] iteration {iteration:8d}/{steps:8d} | "
        f"consumed samples: {iteration * 64:12d} | "
        f"elapsed time per iteration (ms): {elapsed_ms:.1f} | "
        f"lm loss: 1.0 | number of skipped iterations: {skipped:3d} | "
        f"number of nan iterations: {nan:3d} |"
    )


def test_parse_timing_log_is_strict():
    rows = parse_megatron_timing_log(
        "\n".join(_log_line(i, elapsed_ms=1000 + i) for i in range(1, 6)),
        expected_steps=5,
    )
    assert [row["iteration"] for row in rows] == [1, 2, 3, 4, 5]
    assert rows[0]["elapsed_s"] == pytest.approx(1.001)

    with pytest.raises(BenchError, match="exactly"):
        parse_megatron_timing_log(
            "\n".join(_log_line(i) for i in [1, 2, 2, 4, 5]), expected_steps=5
        )
    with pytest.raises(BenchError, match="skipped/nan"):
        parse_megatron_timing_log(
            "\n".join(_log_line(i, skipped=1 if i == 3 else 0) for i in range(1, 6)),
            expected_steps=5,
        )
    with pytest.raises(BenchError, match="validation"):
        parse_megatron_timing_log(
            "\n".join(_log_line(i) for i in range(1, 6))
            + "\n validation loss at iteration 5 | lm loss value: 1.0 |",
            expected_steps=5,
        )


def test_timing_stats_and_gpu_parser():
    stats = timing_stats([10, 11, 12, 13, 100])
    assert stats["median_s"] == 12
    assert stats["p90_s"] == pytest.approx(65.2)
    assert stats["max_s"] == 100
    gpus = parse_nvidia_smi_csv(
        "0, Tesla T4, 15360, 12000, 99, 71, 68.5, 1590, 5001\n"
    )
    assert gpus[0]["name"] == "Tesla T4"
    assert gpus[0]["memory.total"] == 15360
    assert gpus[0]["clocks.sm"] == 1590


def test_dry_run_manifest_creates_no_outputs(timing_env):
    out_root = timing_env["root"] / "timing-matrix"
    result = run_timing_phase(
        timing_env["plan_path"],
        out_root,
        timing_env["config"],
        phase="matrix",
        dry_run=True,
    )
    assert result["dry_run"] is True
    assert len(result["commands"]) == 26
    assert result["manifest"]["evidence_status"] == EVIDENCE_STATUS
    assert result["manifest"]["design"]["confirmatory_seeds_excluded"] == [
        17,
        23,
        42,
        101,
        202,
    ]
    assert not out_root.exists()


def test_manifest_rejects_incomplete_dev_matrix(timing_env, tmp_path):
    protocol = default_protocol(plan_kind="dev", arm_ids=("M0", "M2", "M3"))
    plan_path = tmp_path / "subset-dev-plan.json"
    write_plan(protocol, plan_path)
    with pytest.raises(BenchError, match="exactly 24 cells"):
        build_timing_manifest(
            plan_path,
            tmp_path / "out",
            timing_env["config"],
            phase="pilot",
        )


def _fake_timing_script(tmp_path: Path) -> Path:
    script = tmp_path / "fake_timing_train.py"
    script.write_text(
        """
import json
import os
from pathlib import Path

steps = int(os.environ["FAKE_TIMING_STEPS"])
telemetry = Path(os.environ["MOE_BENCH_TELEMETRY_DIR"])
telemetry.mkdir(parents=True, exist_ok=True)
runtime = {
    "arm": os.environ["MOE_BENCH_ARM"],
    "scope": "global",
    "run_id": os.environ["MOE_BENCH_RUN_ID"],
    "seed": int(os.environ["MOE_BENCH_SEED"]),
    "plan_kind": "timing",
    "timing_only": True,
    "evidence_status": "non_evidence_timing_only",
    "world_size": 1,
    "pad_experts_multiple": 0,
    "cuda_available": True,
    "sdpa_mask_cache": True,
    "megatron_sha": "62c063f2b731b57b1c2031b2b4f4c6a769271ccb",
}
(telemetry / "adapter_runtime.json").write_text(json.dumps(runtime))
with open(telemetry / "rank00000.jsonl", "w", encoding="utf-8") as handle:
    for step in range(1, steps + 1):
        for layer in range(12):
            handle.write(json.dumps({
                "step": step,
                "layer_id": layer,
                "run_id": os.environ["MOE_BENCH_RUN_ID"],
                "seed": int(os.environ["MOE_BENCH_SEED"]),
                "arm": os.environ["MOE_BENCH_ARM"],
            }) + "\\n")
(telemetry / "pairing_rank00000.json").write_text("{}")
for iteration in range(1, steps + 1):
    print(
        f"iteration {iteration:8d}/{steps:8d} | consumed samples: {iteration * 64} | "
        f"elapsed time per iteration (ms): {1000 + iteration:.1f} | "
        "number of skipped iterations: 0 | number of nan iterations: 0 |",
        flush=True,
    )
""",
        encoding="utf-8",
    )
    return script


def test_execute_timing_run_writes_timestamped_non_evidence_artifacts(
    timing_env, monkeypatch
):
    plan = timing_env["plan"]
    cell = _cell(plan, "M0", "disabled")
    command = build_run_command(plan, cell["cell_id"], timing_env["config"])
    spec = TimingSpec(1, "pilot", "pilot_extreme", "M0", "disabled", 999, 5)
    transformed = transform_command_for_timing(command, spec)
    script = _fake_timing_script(timing_env["root"])
    transformed["argv"] = [sys.executable, str(script)]
    transformed["env"]["FAKE_TIMING_STEPS"] = "5"
    monkeypatch.setenv("MOE_BENCH_QB_HISTOGRAM_BINS", "999")
    monkeypatch.setattr(
        timing,
        "query_gpu_state",
        lambda: {
            "ok": True,
            "error": None,
            "gpus": [
                {
                    "index": 0,
                    "name": "Tesla T4",
                    "memory.total": 15360,
                    "memory.used": 12000,
                    "utilization.gpu": 99,
                    "temperature.gpu": 70,
                    "power.draw": 65,
                    "clocks.sm": 1590,
                    "clocks.mem": 5001,
                }
            ],
        },
    )
    run_dir = timing_env["root"] / "run"
    run_dir.mkdir()
    execution = timing._execute_timing_run(
        transformed,
        run_dir,
        timing_env["config"],
        timeout_s=30,
        warmup_steps=2,
        require_gpu_telemetry=True,
    )
    assert execution["state"]["state"] == "SUCCEEDED"
    result = execution["result"]
    assert result["evidence_status"] == EVIDENCE_STATUS
    assert result["primary_step_stats"]["count"] == 3
    assert result["telemetry_rows"] == 60
    assert result["gpu"]["gpu_names"] == ["Tesla T4"]
    events = jsonlio.read_jsonl(run_dir / "logs" / "timestamped_events.jsonl")
    assert len([event for event in events if event["stream"] == "stdout"]) == 5
    invocation = jsonlio.read_json(run_dir / "invocation.json")
    assert "MOE_BENCH_QB_HISTOGRAM_BINS" not in invocation["environment_overrides"]
    assert invocation["environment_overrides"]["MOE_BENCH_PAD_EXPERTS_TO"] == "0"


def _write_summary_root(
    root: Path,
    phase: str,
    specs: list[TimingSpec],
    median_by_key: dict[tuple[str, str, int], float],
):
    root.mkdir(parents=True)
    commands = []
    registry = {
        "registry_version": 1,
        "evidence_status": EVIDENCE_STATUS,
        "phase": phase,
        "plan_sha256": "a" * 64,
        "protocol_hash": "b" * 64,
        "runs": {},
    }
    for spec in specs:
        commands.append({"spec": spec.to_dict()})
        run_dir = root / spec.run_id
        run_dir.mkdir()
        median = median_by_key[(spec.arm_id, spec.capacity_name, spec.seed)]
        if spec.role == "drift_reference_start":
            median = 10.0
        if spec.role == "drift_reference_end":
            median = 10.5
        result = {
            "evidence_status": EVIDENCE_STATUS,
            "spec": spec.to_dict(),
            "primary_step_stats": {
                "median_s": median,
                "p90_s": median + 1,
                "max_s": median + 2,
            },
            "overhead": {"non_step_process_overhead_s": 60.0},
        }
        jsonlio.write_json_atomic(run_dir / "timing_result.json", result)
        registry["runs"][spec.run_id] = {
            "attempts": [
                {
                    "attempt": 1,
                    "run_dir": spec.run_id,
                    "status": "SUCCEEDED",
                }
            ]
        }
    manifest = {
        "evidence_status": EVIDENCE_STATUS,
        "phase": phase,
        "plan_sha256": "a" * 64,
        "protocol_hash": "b" * 64,
        "commands": commands,
    }
    jsonlio.write_json_atomic(root / "timing_manifest.json", manifest)
    (root / "_timing").mkdir()
    jsonlio.write_json_atomic(root / "_timing" / "state.json", registry)


def test_summary_units_drift_seed_sensitivity_and_session_bound(tmp_path):
    median_by_key = {}
    for arm in timing.TIMING_ARMS:
        for capacity in timing.TIMING_CAPACITIES:
            median_by_key[(arm, capacity, 999)] = 10.0
    median_by_key[("M0", "disabled", 998)] = 10.1
    median_by_key[("M0", "disabled", 1000)] = 10.4
    median_by_key[("M3", "stress_075", 998)] = 9.9
    median_by_key[("M3", "stress_075", 1000)] = 10.0
    median_by_key[("M4", "stress_075", 998)] = 10.0
    median_by_key[("M4", "stress_075", 1000)] = 10.0

    matrix_root = tmp_path / "matrix"
    sentinel_root = tmp_path / "sentinel"
    _write_summary_root(
        matrix_root, "matrix", list(timing_specs("matrix", 10)), median_by_key
    )
    _write_summary_root(
        sentinel_root, "sentinel", list(timing_specs("sentinel", 10)), median_by_key
    )
    summary = summarize_timing_roots(
        [matrix_root, sentinel_root],
        eval_allowance_s_per_cell=100,
        session_overhead_s=600,
        session_budget_s=5 * 3600,
        required_spare_s=1800,
    )
    assert summary["completed_runs"] == 32
    assert all(unit["complete"] for unit in summary["units"])
    # Per cell p90 bound: 60 + 100*11 = 1160; unit 4640.
    assert summary["units"][0]["predicted_unit_process_s_p90"] == 4640
    assert summary["units"][0]["session_bound_s"] == 4640 + 400 + 600
    assert summary["units"][0]["fits_with_required_spare"] is True
    assert summary["drift"]["first_to_last_median_change_percent"] == pytest.approx(5)
    sensitivity = {
        (item["arm_id"], item["seed"]): item
        for item in summary["seed_sensitivity"]
    }
    assert sensitivity[("M0", 1000)]["change_percent"] == pytest.approx(4)
    assert sensitivity[("M0", 1000)]["expand_seed_timing_recommended"] is True
    assert sensitivity[("M3", 998)]["expand_seed_timing_recommended"] is False


def test_run_phase_resume_skips_succeeded_and_stops_on_failure(
    timing_env, monkeypatch
):
    monkeypatch.setattr(
        timing, "_run_timing_preflight", lambda plan, config: []
    )
    calls = []

    def fake_execute(command, run_dir, config, **kwargs):
        calls.append(command["spec"]["run_id"])
        if len(calls) == 2:
            state = {
                "state": "FAILED",
                "exit_code": 1,
                "failure": "synthetic failure",
                "ended_at": "2026-12-26T00:00:00Z",
            }
            jsonlio.write_json_atomic(Path(run_dir) / "state.json", state)
            return {"state": state, "result": None}
        result = {
            "evidence_status": EVIDENCE_STATUS,
            "spec": command["spec"],
            "primary_step_stats": {
                "median_s": 10.0,
                "p90_s": 11.0,
                "max_s": 12.0,
            },
            "overhead": {"non_step_process_overhead_s": 60.0},
        }
        jsonlio.write_json_atomic(Path(run_dir) / "timing_result.json", result)
        state = {
            "state": "SUCCEEDED",
            "exit_code": 0,
            "failure": None,
            "ended_at": "2026-12-26T00:00:00Z",
        }
        jsonlio.write_json_atomic(Path(run_dir) / "state.json", state)
        return {"state": state, "result": result}

    monkeypatch.setattr(timing, "_execute_timing_run", fake_execute)
    out_root = timing_env["root"] / "timing-pilot"
    first = run_timing_phase(
        timing_env["plan_path"],
        out_root,
        timing_env["config"],
        phase="pilot",
        require_gpu_telemetry=False,
    )
    assert [item["status"] for item in first["results"]] == [
        "SUCCEEDED",
        "FAILED",
    ]
    assert len(calls) == 2

    second = run_timing_phase(
        timing_env["plan_path"],
        out_root,
        timing_env["config"],
        phase="pilot",
        require_gpu_telemetry=False,
    )
    assert [item["status"] for item in second["results"]] == [
        "SKIPPED_SUCCEEDED",
        "SUCCEEDED",
    ]
    # Only the failed second run was retried, in a new attempt directory.
    assert len(calls) == 3
    assert second["results"][1]["run_dir"].endswith("__attempt_0002")
    assert (out_root / "timing_summary.json").is_file()
