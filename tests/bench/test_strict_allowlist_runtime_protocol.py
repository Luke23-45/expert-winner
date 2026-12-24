"""Strict extra-arg allowlist, adapter-runtime requirement, protocol
element validation (HIGH/MEDIUM/LOW re-review findings).

HIGH: extra args are an ALLOWLIST, not a denylist -- only the audited
legit extras (--lr, --micro-batch-size, --global-batch-size,
--log-throughput) pass, spelled exactly; everything else is rejected,
including wholesale-override families a denylist could forget.
MEDIUM: adapter_runtime.json with world_size strict int 1 is required
for confirmatory succeeded runs (missing/empty/no world_size fails
closed); dev runs without it carry an explicit label.
LOW: default_protocol gated_arms element types and plan_matrix
arm_ids/seeds elements are validated as BenchError.
"""

from __future__ import annotations

import dataclasses
import json

import pytest

from moe_bench.bench.analysis import analyze_plan
from moe_bench.bench.launch_builder import ALLOWED_EXTRA_ARGS
from moe_bench.bench.protocol import default_protocol, plan_matrix
from moe_bench.data.errors import BenchError
from tests.bench.test_analysis import _small_plan_runs
from tests.bench.test_rereview_fixes import (
    _cell,
    _launch_config,
    _small_runs,
    builder_env,  # noqa: F401  (pytest fixture)
)

# --- HIGH: strict allowlist -------------------------------------------------


def test_allowlist_is_exactly_the_audited_legit_extras():
    # Audit: --lr and --log-throughput are the only extras used in
    # tests/usages; batch sizes were documented operator-supplied.
    assert set(ALLOWED_EXTRA_ARGS) == {
        "--lr",
        "--micro-batch-size",
        "--global-batch-size",
        "--log-throughput",
    }


@pytest.mark.parametrize(
    "flag",
    [
        "--lr",
        "--lr=0.001",
        "--lr=3e-4",
        "--micro-batch-size=1",
        "--global-batch-size=64",
        "--log-throughput",
    ],
)
def test_allowlisted_extras_pass(builder_env, flag):  # noqa: F811
    _launch_config(builder_env, extra_args=(flag,)).validate()


def test_allowlisted_extras_together_pass(builder_env):  # noqa: F811
    _launch_config(
        builder_env,
        extra_args=(
            "--lr=0.001",
            "--micro-batch-size=1",
            "--global-batch-size=64",
            "--log-throughput",
        ),
    ).validate()


@pytest.mark.parametrize(
    "flag",
    [
        # Wholesale config/spec/module overrides.
        "--yaml-cfg=/tmp/args.yaml",
        "--yaml-cfg",
        "--yaml=/tmp/args.yaml",
        "--spec=local",
        "--spec",
        "--heterogeneous-layers-config-path=/tmp/model.json",
        "--some-future-config-file=/tmp/x",
        "--config=/tmp/x",
        "--cfg=/tmp/x",
        # Named families from the finding.
        "--modelopt-quantization=fp8",
        "--enable-modelopt",
        "--mtp-num-layers=1",
        "--mtp-loss-scaling-factor=0.1",
        "--transformer-impl=transformer_engine",
        "--freeze-embeddings",
        "--freeze-all-layers",
        "--init-method-std=0.02",
        "--init-method=normal",
        "--add-bias-linear",
        "--finetune",
        "--finetune-from-checkpoint=/tmp/ckpt",
        # Owned / frozen semantics.
        "--num-experts=8",
        "--seed=17",
        "--moe-router-topk=2",
        "--data-path=/tmp/data",
        "--load=/tmp/ckpt",
        "--mock-data",
        "--train-iters=100",
        "--lr-decay-iters=100",
        "--lr-decay-style=cosine",
        "--min-lr=3e-5",
        "--lr-warmup-iters=10",
        # Benign-looking but not allowlisted: precision, optimizer,
        # schedule, eval/save/logging knobs are builder/protocol
        # changes, not extras.
        "--bf16",
        "--fp16",
        "--weight-decay=0.1",
        "--clip-grad=1.0",
        "--optimizer=adam",
        "--hidden-dropout=0.1",
        "--eval-iters=10",
        "--eval-interval=10",
        "--log-interval=10",
        "--save-interval=20",
        "--save=/tmp/ckpt",
        "--tensor-model-parallel-size=2",
        "--num-workers=4",
        "--deterministic-mode",
        # Abbreviations / misspellings / unknown future flags.
        "--l",
        "--lr-decay",
        "--micro-batch=1",
        "--global-batch=64",
        "--log-throughpu",
        "--LR=0.001",
        "---lr=0.001",
        "--some-future-flag",
        "--",
        "-lr=0.001",
    ],
)
def test_non_allowlisted_extras_rejected(builder_env, flag):  # noqa: F811
    with pytest.raises(BenchError, match="denied|owned"):
        _launch_config(builder_env, extra_args=(flag,)).validate()


@pytest.mark.parametrize(
    "flag",
    [
        "--lr=0",
        "--lr=-0.001",
        "--lr=nan",
        "--lr=inf",
        "--lr=abc",
        "--lr=",
        "--micro-batch-size=0",
        "--micro-batch-size=-1",
        "--micro-batch-size=1.5",
        "--global-batch-size=abc",
        "--global-batch-size=",
        "--log-throughput=true",
        "--log-throughput=1",
    ],
)
def test_allowlisted_extra_values_validated(builder_env, flag):  # noqa: F811
    with pytest.raises(BenchError, match="denied"):
        _launch_config(builder_env, extra_args=(flag,)).validate()


def test_duplicate_and_malformed_extras_rejected(builder_env):  # noqa: F811
    with pytest.raises(BenchError, match="duplicate"):
        _launch_config(
            builder_env, extra_args=("--lr=0.001", "--lr=0.002")
        ).validate()
    with pytest.raises(BenchError, match="flag strings"):
        _launch_config(builder_env, extra_args=(123,)).validate()
    with pytest.raises(BenchError, match="tuple/list"):
        _launch_config(builder_env, extra_args="--lr=0.001").validate()
    with pytest.raises(BenchError, match="tuple/list"):
        _launch_config(builder_env, extra_args=None).validate()


# --- MEDIUM: adapter_runtime.json required (confirmatory) -------------------


def _runtime_path(run_root, cell):
    return run_root / cell["cell_id"] / "telemetry" / "adapter_runtime.json"


def test_confirmatory_missing_adapter_runtime_fails_closed(tmp_path):
    plan_path, plan, run_root = _small_runs(tmp_path)
    _runtime_path(run_root, _cell(plan, "M3", "stress_075")).unlink()
    with pytest.raises(BenchError, match="adapter_runtime"):
        analyze_plan(plan_path, run_root, out_dir=tmp_path / "out")


@pytest.mark.parametrize(
    "content",
    [
        "",
        "{}",
        '{"megatron_sha": "abc"}',  # no world_size
        '{"world_size": null}',
        '{"world_size": true}',
        '{"world_size": 1.0}',
        '{"world_size": "1"}',
        '{"world_size": 0}',
        '{"world_size": 2}',
        "not json",
        "[1]",
    ],
)
def test_confirmatory_bad_adapter_runtime_fails_closed(tmp_path, content):
    plan_path, plan, run_root = _small_runs(tmp_path)
    _runtime_path(run_root, _cell(plan, "M3", "stress_075")).write_text(
        content, encoding="utf-8"
    )
    with pytest.raises(BenchError, match="adapter_runtime|world_size"):
        analyze_plan(plan_path, run_root, out_dir=tmp_path / "out")


def test_confirmatory_adapter_runtime_verified_label(tmp_path):
    plan_path, plan, run_root = _small_runs(tmp_path)
    analysis = analyze_plan(plan_path, run_root, out_dir=tmp_path / "out")
    runtime = analysis["adapter_runtime"]
    assert runtime["status"] == "world_size_1_verified"
    assert runtime["verified_runs"] == runtime["succeeded_runs"] == len(
        plan["cells"]
    )
    assert runtime["unverified_dev_runs"] == []
    report = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert "Adapter runtime: world_size_1_verified" in report


def _dev_runs(tmp_path):
    protocol = default_protocol(
        plan_kind="dev",
        arm_ids=("M0", "M2", "M3"),
        capacity_names=("disabled", "stress_075"),
        bootstrap_replicates=200,
    )
    return _small_plan_runs(tmp_path, protocol, pairing=False)


def test_dev_missing_adapter_runtime_explicitly_labelled(tmp_path):
    plan_path, run_root = _dev_runs(tmp_path)
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    for cell in plan["cells"]:
        _runtime_path(run_root, cell).unlink()
    analysis = analyze_plan(plan_path, run_root, out_dir=tmp_path / "out")
    runtime = analysis["adapter_runtime"]
    assert runtime["status"] == "not_captured_dev_plan"
    assert runtime["verified_runs"] == 0
    assert sorted(runtime["unverified_dev_runs"]) == sorted(
        cell["cell_id"] for cell in plan["cells"]
    )
    assert any(
        "adapter_runtime.json missing/unverified" in note
        and "NOT verified" in note
        for note in analysis["notes"]
    )
    report = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert "Adapter runtime: not_captured_dev_plan" in report
    assert "NOT verified" in report
    assert (
        analysis["primary_contrast"]["status_label"]
        == "dev_plan_not_confirmatory"
    )


def test_dev_partial_adapter_runtime_labelled_partial(tmp_path):
    plan_path, run_root = _dev_runs(tmp_path)
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    victim = plan["cells"][0]
    _runtime_path(run_root, victim).write_text("{}", encoding="utf-8")
    analysis = analyze_plan(plan_path, run_root, out_dir=tmp_path / "out")
    runtime = analysis["adapter_runtime"]
    assert runtime["status"] == "partial_dev_plan"
    assert runtime["unverified_dev_runs"] == [victim["cell_id"]]
    assert "world_size" in runtime["unverified_reasons"][victim["cell_id"]]


def test_dev_unparseable_adapter_runtime_fails_closed(tmp_path):
    plan_path, run_root = _dev_runs(tmp_path)
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    _runtime_path(run_root, plan["cells"][0]).write_text(
        "", encoding="utf-8"
    )
    with pytest.raises(BenchError, match="adapter_runtime"):
        analyze_plan(plan_path, run_root, out_dir=tmp_path / "out")


# --- LOW: protocol element validation ---------------------------------------


@pytest.mark.parametrize(
    "gated_arms",
    [
        (["M4"],),  # unhashable: leaked TypeError before the fix
        ({"M4": True},),
        (123,),
        (None,),
        (True,),
        ("M4", ["M6"]),
    ],
)
def test_default_protocol_gated_arms_element_type_bench_error(gated_arms):
    with pytest.raises(BenchError, match="gated_arms"):
        default_protocol(
            plan_kind="dev",
            arm_ids=("M0", "M2", "M3", "M4", "M6"),
            gated_arms=gated_arms,
        )


def test_default_protocol_gate_evidence_key_type_bench_error():
    with pytest.raises(BenchError, match="gate_evidence keys"):
        default_protocol(
            plan_kind="dev",
            arm_ids=("M0", "M2", "M3", "M4"),
            gate_evidence={123: {}},
        )


@pytest.mark.parametrize(
    "arm_ids",
    [
        ("M0", "M2", "ZZ"),
        ("M0", "M2", 3),
        ("M0", "M2", None),
        ("M0", "M2", ["M3"]),
        ("M0", "M2", True),
    ],
)
def test_plan_matrix_arm_ids_element_validation(arm_ids):
    protocol = dataclasses.replace(
        default_protocol(seeds=(1,)), arm_ids=arm_ids
    )
    with pytest.raises(BenchError, match="unknown arm"):
        plan_matrix(protocol)


@pytest.mark.parametrize(
    "seeds",
    [
        ("1",),
        (1.0,),
        (True,),
        (None,),
        ([1],),
        (-1,),
        (1, "2"),
    ],
)
def test_plan_matrix_seeds_strict_int_validation(seeds):
    protocol = dataclasses.replace(
        default_protocol(seeds=(1,)), seeds=seeds
    )
    with pytest.raises(BenchError, match="seeds must be"):
        plan_matrix(protocol)


def test_plan_matrix_valid_elements_still_expand():
    protocol = default_protocol(seeds=(1, 2))
    cells = plan_matrix(protocol)
    assert cells
    assert {cell.seed for cell in cells} == {1, 2}
    assert {cell.arm_id for cell in cells} == {"M0", "M2", "M3"}
