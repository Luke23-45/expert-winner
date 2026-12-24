"""LaunchConfig.validate, extra_args passthrough, script override, and
build_and_launch wiring (P0/P1 gaps, Phase 1 audit).

Conventions mirror tests/bench/test_launch_builder.py (_complete_plan,
env_paths fixture shape). build_and_launch's subprocess is stubbed at the
launcher boundary (the dependency), never the builder itself.
"""

from __future__ import annotations

import dataclasses

import pytest

from moe_bench.bench.launch_builder import (
    LaunchConfig,
    bind_run_environment,
    build_and_launch,
    build_run_command,
)
from moe_bench.bench.protocol import default_protocol, write_plan
from moe_bench.data.errors import BenchError


@pytest.fixture(scope="module")
def env_paths(tmp_path_factory):
    root = tmp_path_factory.mktemp("builder-extra")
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


def _config(env_paths, **overrides):
    values = dict(
        megatron_root=env_paths["megatron_root"],
        megatron_script=None,
        nproc_per_node=2,
        device_ids="0,1",
        data_train_prefix=env_paths["data_train"],
        data_valid_prefix=env_paths["data_valid"],
        tokenizer_dir=env_paths["tokenizer_dir"],
        sitecustomize_dir=env_paths["sitecustomize_dir"],
        extra_args=(),
        scope="global",
        allow_incomplete_plan=False,
    )
    values.update(overrides)
    return LaunchConfig(**values)


def _complete_plan(tmp_path):
    protocol = dataclasses.replace(
        default_protocol(
            # Exact confirmatory freeze (frozen seeds + all capacities):
            # a subset plan is never complete.
            arm_ids=("M0", "M2", "M3"),
            token_budget=4096,
            data_manifest_sha256="a" * 64,
            seed_provenance="power-calculated",
        ),
    )
    return write_plan(protocol, tmp_path / "plan.json")


def _cell_by_arm(plan, arm, capacity):
    for cell in plan["cells"]:
        if cell["arm_id"] == arm and cell["capacity_name"] == capacity:
            return cell["cell_id"]
    raise AssertionError("cell missing")


# --- LaunchConfig.validate direct tests -----------------------------------

def test_validate_rejects_nonpositive_nproc(env_paths):
    with pytest.raises(BenchError, match="positive integer"):
        _config(env_paths, nproc_per_node=0).validate()
    with pytest.raises(BenchError, match="positive integer"):
        _config(env_paths, nproc_per_node=-2).validate()


def test_validate_rejects_bad_scope(env_paths):
    with pytest.raises(BenchError, match="scope must be"):
        _config(env_paths, scope="weird").validate()


def test_validate_rejects_missing_megatron_root(env_paths, tmp_path):
    with pytest.raises(BenchError, match="does not exist"):
        _config(env_paths, megatron_root=tmp_path / "nope").validate()


def test_validate_rejects_missing_script(env_paths, tmp_path):
    empty_root = tmp_path / "empty-root"
    empty_root.mkdir()
    with pytest.raises(BenchError, match="training script"):
        _config(env_paths, megatron_root=empty_root).validate()


def test_validate_rejects_missing_data_prefix(env_paths, tmp_path):
    with pytest.raises(BenchError, match="data-train artifact"):
        _config(env_paths, data_train_prefix=tmp_path / "nope").validate()


def test_validate_rejects_missing_sitecustomize(env_paths, tmp_path):
    bare = tmp_path / "bare"
    bare.mkdir()
    with pytest.raises(BenchError, match="sitecustomize bootstrap"):
        _config(env_paths, sitecustomize_dir=bare).validate()


def test_validate_rejects_non_flag_extra_arg(env_paths):
    with pytest.raises(BenchError, match="flag strings"):
        _config(env_paths, extra_args=("0.001",)).validate()


# --- extra_args passthrough / script override ------------------------------

def test_extra_flag_refused_and_log_throughput_builder_emitted(env_paths, tmp_path):
    # Completeness freeze: --log-throughput is builder-emitted (once);
    # as an extra it is refused like every owned flag.
    plan = _complete_plan(tmp_path)
    cell = _cell_by_arm(plan, "M3", "stress_075")
    command = build_run_command(plan, cell, _config(env_paths))
    assert command["argv"].count("--log-throughput") == 1
    with pytest.raises(BenchError, match="owned|denied"):
        build_run_command(
            plan, cell, _config(env_paths, extra_args=("--log-throughput",))
        )


def test_megatron_script_override_is_used(env_paths, tmp_path):
    custom = env_paths["megatron_root"] / "custom_train.py"
    custom.write_text("# custom\n", encoding="utf-8")
    plan = _complete_plan(tmp_path)
    command = build_run_command(
        plan, _cell_by_arm(plan, "M3", "stress_075"),
        _config(env_paths, megatron_script=custom),
    )
    assert str(custom) in command["argv"]
    assert str(env_paths["megatron_root"] / "pretrain_gpt.py") not in command["argv"]


# --- build_and_launch wiring (subprocess stubbed at launcher boundary) -----

def test_build_and_launch_binds_env_and_prepares_dir(env_paths, tmp_path, monkeypatch):
    captured = {}

    def fake_launch(argv, run_dir, env_extra=None, timeout_s=None):
        captured["argv"] = argv
        captured["env"] = env_extra
        captured["run_dir"] = run_dir
        return {"exit_code": 0, "state": "SUCCEEDED"}

    import moe_bench.bench.launcher as launcher_module

    monkeypatch.setattr(launcher_module, "launch", fake_launch)
    plan_path = tmp_path / "plan.json"
    plan = _complete_plan(tmp_path)
    # write_plan already wrote to tmp_path/"plan.json" via _complete_plan's path;
    # _complete_plan writes to tmp_path/"plan.json", so reuse it.
    cell_id = _cell_by_arm(plan, "M3", "stress_075")
    out_root = tmp_path / "runs"
    result = build_and_launch(plan_path, cell_id, _config(env_paths), out_root)
    assert result["state"] == {"exit_code": 0, "state": "SUCCEEDED"}
    run_dir = out_root / cell_id
    assert run_dir.is_dir()
    assert captured["argv"][1:3] == ["-m", "torch.distributed.run"]
    # Telemetry dir binding + sitecustomize PYTHONPATH injection.
    assert captured["env"]["MOE_BENCH_TELEMETRY_DIR"] == str(run_dir / "telemetry")
    assert str(env_paths["sitecustomize_dir"]) in captured["env"]["PYTHONPATH"]
    assert captured["env"]["MOE_BENCH_ARM"] == "requested"


def test_bind_run_environment_sets_telemetry_dir(tmp_path):
    command = {"env": {"MOE_BENCH_ARM": "requested"}}
    env = bind_run_environment(command, tmp_path / "run1")
    assert env["MOE_BENCH_TELEMETRY_DIR"] == str(tmp_path / "run1" / "telemetry")
    assert env["MOE_BENCH_ARM"] == "requested"
    # Original command env untouched.
    assert "MOE_BENCH_TELEMETRY_DIR" not in command["env"]
