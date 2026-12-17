"""Command builder: ownership rules, arm wiring, and env composition."""

from __future__ import annotations

import dataclasses

import pytest

from moe_bench.bench.launch_builder import (
    FLAG_AUX_LOSS_COEFF,
    FLAG_BIAS_UPDATE_RATE,
    FLAG_CAPACITY_FACTOR,
    FLAG_ENABLE_EXPERT_BIAS,
    FLAG_LOAD_BALANCING_TYPE,
    FLAG_NUM_EXPERTS,
    FLAG_ROUTER_TOPK,
    FLAG_SCORE_FUNCTION,
    FLAG_SEED,
    FLAG_SEQ_LENGTH,
    FLAG_TOKENIZER_MODEL,
    FLAG_TRAIN_SAMPLES,
    LaunchConfig,
    bind_run_environment,
    build_run_command,
)
from moe_bench.bench.protocol import default_protocol, write_plan
from moe_bench.data.errors import BenchError


def _complete_plan(tmp_path):
    protocol = dataclasses.replace(
        default_protocol(
            seeds=(1,),
            arm_ids=("M0", "M2", "M3"),
            capacity_names=("disabled", "stress_075"),
            token_budget=4096,
            data_manifest_sha256="a" * 64,
            seed_provenance="power-calculated",
        ),
    )
    return write_plan(protocol, tmp_path / "plan.json")


def _incomplete_plan(tmp_path):
    return write_plan(
        default_protocol(seeds=(1,), arm_ids=("M0", "M2", "M3")), tmp_path / "incomplete.json"
    )


@pytest.fixture(scope="module")
def env_paths(tmp_path_factory):
    root = tmp_path_factory.mktemp("builder")
    megatron_root = root / "Megatron-LM"
    megatron_root.mkdir()
    (megatron_root / "pretrain_gpt.py").write_text("# entry\n", encoding="utf-8")
    for name in ("train", "valid", "test"):
        # Real export layout: the prefix itself is not a file; the
        # artifacts are <prefix>.bin / <prefix>.idx.
        (root / f"data_{name}.bin").write_text("bin\n", encoding="utf-8")
        (root / f"data_{name}.idx").write_text("idx\n", encoding="utf-8")
    tokenizer_dir = root / "tokenizer"
    tokenizer_dir.mkdir()
    sitecustomize_dir = root / "sitecustomize"
    sitecustomize_dir.mkdir()
    (sitecustomize_dir / "sitecustomize.py").write_text("# bootstrap\n", encoding="utf-8")
    return {
        "megatron_root": megatron_root,
        "data_train": root / "data_train",
        "data_valid": root / "data_valid",
        "data_test": root / "data_test",
        "tokenizer_dir": tokenizer_dir,
        "sitecustomize_dir": sitecustomize_dir,
    }


def _config(env_paths, **overrides) -> LaunchConfig:
    values = dict(
        megatron_root=env_paths["megatron_root"],
        megatron_script=None,
        nproc_per_node=2,
        device_ids="0,1",
        data_train_prefix=env_paths["data_train"],
        data_valid_prefix=env_paths["data_valid"],
        data_test_prefix=env_paths["data_test"],
        tokenizer_dir=env_paths["tokenizer_dir"],
        sitecustomize_dir=env_paths["sitecustomize_dir"],
        extra_args=(),
        scope="global",
        allow_incomplete_plan=False,
    )
    values.update(overrides)
    return LaunchConfig(**values)


def _cells(plan):
    return {cell["cell_id"]: cell for cell in plan["cells"]}


def _cell_by_arm(plan, arm, capacity):
    for cell in plan["cells"]:
        if cell["arm_id"] == arm and cell["capacity_name"] == capacity:
            return cell["cell_id"]
    raise AssertionError("cell missing")


def test_primary_stress_command_is_fully_frozen(env_paths, tmp_path):
    import sys

    plan = _complete_plan(tmp_path)
    command = build_run_command(
        plan, _cell_by_arm(plan, "M3", "stress_075"), _config(env_paths)
    )
    argv = command["argv"]
    assert argv[0] == sys.executable
    assert argv[1:3] == ["-m", "torch.distributed.run"]
    assert "--nproc-per-node=2" in argv
    assert "--device-ids=0,1" in argv
    # Layout: [python, -m, torch.distributed.run, --nproc-per-node,
    # --device-ids, script, ...]; the script follows both launcher flags.
    assert argv[5] == str(env_paths["megatron_root"] / "pretrain_gpt.py")
    joined = dict(zip(argv, argv[1:]))
    assert joined[FLAG_NUM_EXPERTS] == "8"
    assert joined[FLAG_ROUTER_TOPK] == "2"
    assert joined[FLAG_SEQ_LENGTH] == "2048"
    assert "--sequence-length" not in argv
    assert joined[FLAG_CAPACITY_FACTOR] == "0.75"
    assert joined[FLAG_SCORE_FUNCTION] == "sigmoid"
    assert joined[FLAG_LOAD_BALANCING_TYPE] == "none"
    assert joined[FLAG_AUX_LOSS_COEFF] == "0.0"
    assert FLAG_ENABLE_EXPERT_BIAS in argv
    assert joined[FLAG_SEED] == "1"
    assert joined[FLAG_BIAS_UPDATE_RATE] == "0.001"
    assert joined[FLAG_TRAIN_SAMPLES] == "2"  # 4096 // 2048
    assert joined[FLAG_TOKENIZER_MODEL] == str(env_paths["tokenizer_dir"])
    assert command["signal"] == "requested"


def test_disabled_cell_omits_capacity_and_runs_no_controller(env_paths, tmp_path):
    plan = _complete_plan(tmp_path)
    command = build_run_command(
        plan, _cell_by_arm(plan, "M0", "disabled"), _config(env_paths)
    )
    assert FLAG_CAPACITY_FACTOR not in command["argv"]
    assert FLAG_ENABLE_EXPERT_BIAS not in command["argv"]
    assert command["signal"] == "none"
    assert command["env"]["MOE_BENCH_ARM"] == "none"


def test_admitted_arm_maps_to_the_admitted_signal(env_paths, tmp_path):
    plan = _complete_plan(tmp_path)
    command = build_run_command(
        plan, _cell_by_arm(plan, "M2", "stress_075"), _config(env_paths)
    )
    assert command["signal"] == "admitted"
    assert command["env"]["MOE_BENCH_SCOPE"] == "global"


def test_owned_flags_are_refused_in_extra_args(env_paths, tmp_path):
    plan = _complete_plan(tmp_path)
    for flag in (FLAG_NUM_EXPERTS, FLAG_SEED, FLAG_CAPACITY_FACTOR):
        with pytest.raises(BenchError, match="owned by the builder"):
            build_run_command(
                plan,
                _cell_by_arm(plan, "M3", "stress_075"),
                _config(env_paths, extra_args=(flag, "16")),
            )


def test_denied_flags_are_refused_outright(env_paths, tmp_path):
    plan = _complete_plan(tmp_path)
    for flag in ("--moe-router-fusion", "--mock-data", "--moe-pad-expert-input-to-capacity"):
        with pytest.raises(BenchError, match="denied"):
            build_run_command(
                plan,
                _cell_by_arm(plan, "M3", "stress_075"),
                _config(env_paths, extra_args=(flag,)),
            )


def test_unimplemented_candidate_arms_are_not_wired(env_paths, tmp_path):
    protocol = dataclasses.replace(
        default_protocol(
            seeds=(1,),
            arm_ids=("M0", "M2", "M3", "M5"),
            capacity_names=("disabled",),
            token_budget=4096,
            data_manifest_sha256="a" * 64,
            seed_provenance="power-calculated",
            gated_arms=("M5",),
        ),
    )
    plan = write_plan(protocol, tmp_path / "gated.json")
    with pytest.raises(BenchError, match="not wired"):
        build_run_command(plan, _cell_by_arm(plan, "M5", "disabled"), _config(env_paths))


def test_incomplete_plan_gates_treatment_launches(env_paths, tmp_path):
    plan = _incomplete_plan(tmp_path)
    with pytest.raises(BenchError, match="incomplete"):
        build_run_command(
            plan, _cell_by_arm(plan, "M3", "stress_075"), _config(env_paths)
        )
    # The dev allowance still refuses the PRIMARY stress cell.
    with pytest.raises(BenchError, match="primary stress cell"):
        build_run_command(
            plan,
            _cell_by_arm(plan, "M3", "stress_075"),
            _config(env_paths, allow_incomplete_plan=True),
        )
    # And it permits the negative-control cell for wiring smokes.
    command = build_run_command(
        plan,
        _cell_by_arm(plan, "M0", "disabled"),
        _config(env_paths, allow_incomplete_plan=True),
    )
    assert command["signal"] == "none"


def test_local_scope_is_a_controller_only_factor(env_paths, tmp_path):
    plan = _complete_plan(tmp_path)
    command = build_run_command(
        plan, _cell_by_arm(plan, "M3", "stress_075"), _config(env_paths, scope="local")
    )
    assert command["scope"] == "local"
    with pytest.raises(BenchError, match="scope factor"):
        build_run_command(
            plan, _cell_by_arm(plan, "M0", "disabled"), _config(env_paths, scope="local")
        )


def test_bind_run_environment_points_telemetry_into_the_run_dir(env_paths, tmp_path):
    plan = _complete_plan(tmp_path)
    command = build_run_command(
        plan, _cell_by_arm(plan, "M3", "stress_075"), _config(env_paths)
    )
    run_dir = tmp_path / "run"
    env = bind_run_environment(command, run_dir)
    assert env["MOE_BENCH_TELEMETRY_DIR"] == str(run_dir / "telemetry")
    assert env["MOE_BENCH_RUN_ID"] == command["cell_id"]
    assert env["MEGATRON_ROOT"] == str(env_paths["megatron_root"])


def test_validate_requires_bin_and_idx_beside_the_prefix(env_paths, tmp_path):
    # Regression: validation used to require a file AT the bare prefix,
    # which the exporter never writes, so bench launch could never use
    # a real export prefix. The fixture prefixes have .bin/.idx.
    _config(env_paths).validate()
    missing = tmp_path / "nope"
    with pytest.raises(BenchError, match="nope.bin"):
        _config(env_paths, data_train_prefix=missing).validate()
    partial = tmp_path / "partial"
    (tmp_path / "partial.bin").write_text("bin\n", encoding="utf-8")
    with pytest.raises(BenchError, match="partial.idx"):
        _config(env_paths, data_train_prefix=partial).validate()


def test_owned_and_denied_routing_flags_including_equals_syntax(env_paths, tmp_path):
    plan = _complete_plan(tmp_path)
    for flag in (
        FLAG_LOAD_BALANCING_TYPE,
        f"{FLAG_AUX_LOSS_COEFF}=0.01",
        FLAG_ENABLE_EXPERT_BIAS,
    ):
        with pytest.raises(BenchError, match="owned by the builder"):
            build_run_command(
                plan,
                _cell_by_arm(plan, "M3", "stress_075"),
                _config(env_paths, extra_args=(flag,)),
            )
    for flag in (
        "--moe-router-pre-softmax",
        "--moe-router-num-groups=2",
        "--moe-router-group-topk",
        "--moe-enable-routing-replay",
        "--moe-router-force-load-balancing",
        "--moe-router-force-biased=0.1",
    ):
        with pytest.raises(BenchError, match="denied"):
            build_run_command(
                plan,
                _cell_by_arm(plan, "M3", "stress_075"),
                _config(env_paths, extra_args=(flag,)),
            )


def test_m4_and_m6_build_commands_and_reject_local_scope_or_bad_gains(env_paths, tmp_path):
    protocol = dataclasses.replace(
        default_protocol(
            seeds=(1,),
            arm_ids=("M0", "M2", "M3", "M4"),
            capacity_names=("disabled", "stress_075"),
            token_budget=4096,
            data_manifest_sha256="a" * 64,
            seed_provenance="power-calculated",
            gated_arms=("M4",),
        ),
    )
    m4_plan = write_plan(protocol, tmp_path / "m4_plan.json")
    cmd_m4 = build_run_command(
        m4_plan, _cell_by_arm(m4_plan, "M4", "stress_075"), _config(env_paths)
    )
    assert cmd_m4["signal"] == "qb"
    assert cmd_m4["env"]["MOE_BENCH_ARM"] == "qb"
    assert cmd_m4["env"]["MOE_BENCH_QB_HISTOGRAM_BINS"] == "1000"
    assert FLAG_ENABLE_EXPERT_BIAS in cmd_m4["argv"]
    with pytest.raises(BenchError, match="scope factor"):
        build_run_command(
            m4_plan,
            _cell_by_arm(m4_plan, "M4", "stress_075"),
            _config(env_paths, scope="local"),
        )

    m6_base_params = {
        k: v for k, v in protocol.arm_params.items() if k != "M4"
    }
    m6_protocol = dataclasses.replace(
        protocol,
        arm_ids=("M0", "M2", "M3", "M6"),
        arm_params={
            **m6_base_params,
            "M6": {
                "algorithm_version": "id_balancing_v2",
                "input_signal": "requested",
                "aggregation_scope": "global_training_step",
                "reduction_group": "pinned_tp_dp_cp",
                "error_definition": "(mean_count_minus_count)_over_mean_count",
                "derivative_gate": "previous_error_times_delta_positive",
                "bias_centering": "zero_mean",
                "empty_batch": "preserve_state",
                "update_interval": "global_training_step",
                "integral_gain": 0.006,
                "derivative_gain": 0.006,
                "bias_init": "zero",
                "previous_error_init": "zero",
                "gate_passed": True,
            },
        },
    )
    m6_plan = write_plan(m6_protocol, tmp_path / "m6_plan.json")
    cmd_m6 = build_run_command(
        m6_plan, _cell_by_arm(m6_plan, "M6", "stress_075"), _config(env_paths)
    )
    assert cmd_m6["signal"] == "id_requested"
    assert cmd_m6["env"]["MOE_BENCH_ID_INTEGRAL_GAIN"] == "0.006"
    assert cmd_m6["env"]["MOE_BENCH_ID_DERIVATIVE_GAIN"] == "0.006"
    assert FLAG_ENABLE_EXPERT_BIAS in cmd_m6["argv"]

    # Raw dict passed to build_run_command must also reject bool/(0,0) gains.
    import copy

    bad_plan = copy.deepcopy(m6_plan)
    bad_plan["protocol"]["arm_params"]["M6"]["integral_gain"] = True
    with pytest.raises(BenchError, match="numeric"):
        build_run_command(
            bad_plan, _cell_by_arm(m6_plan, "M6", "stress_075"), _config(env_paths)
        )
    bad_zero = copy.deepcopy(m6_plan)
    bad_zero["protocol"]["arm_params"]["M6"]["integral_gain"] = 0.0
    bad_zero["protocol"]["arm_params"]["M6"]["derivative_gain"] = 0.0
    with pytest.raises(BenchError, match="positive"):
        build_run_command(
            bad_zero, _cell_by_arm(m6_plan, "M6", "stress_075"), _config(env_paths)
        )
