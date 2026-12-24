"""Re-review fixes: telemetry-to-cell binding, frozen-flag denial,
protocol strictness, pairing strictness, honest primary labeling."""

from __future__ import annotations

import copy
import dataclasses
import json
import sys

import pytest

from moe_bench.bench.analysis import analyze_plan, bootstrap_p_value
from moe_bench.bench.launcher import launch, prepare_run_dir
from moe_bench.bench.protocol import ModelConfig, default_protocol, write_plan
from moe_bench.data.errors import BenchError

CONTROLLER_INPUT = {"M0": "none", "M2": "admitted", "M3": "requested"}


def _write_run(run_root, plan, cell, *, nll=2.0):
    from moe_bench.bench.telemetry import RoutingTelemetryWriter, make_record

    run_dir = prepare_run_dir(run_root, cell["cell_id"], plan)
    launch([sys.executable, "-c", "pass"], run_dir)
    (run_dir / "summary.json").write_text(
        json.dumps({"validation_nll": nll}), encoding="utf-8"
    )
    capacity_name = cell["capacity_name"]
    if capacity_name == "disabled":
        requested, admitted, capacity = [512] * 8, [512] * 8, None
    elif capacity_name == "stress_075":
        requested = [1408] + [384] * 7 if cell["arm_id"] == "M2" else [512] * 8
        admitted, capacity = [384] * 8, [384] * 8
    elif capacity_name == "nominal_100":
        requested, admitted, capacity = [512] * 8, [512] * 8, [512] * 8
    else:  # slack_125: ceil(1.25 * 2 * 2048 / 8) = 640
        requested, admitted, capacity = [512] * 8, [512] * 8, [640] * 8
    tel_dir = run_dir / "telemetry"
    tel_dir.mkdir(parents=True, exist_ok=True)
    writer = RoutingTelemetryWriter(
        tel_dir / "rank00000.jsonl", experts=8, top_k=2
    )
    for step in range(1, 101):
        for layer in range(12):
            writer.write(
                make_record(
                    run_id=cell["cell_id"],
                    seed=cell["seed"],
                    arm=cell["arm_id"],
                    step=step,
                    layer_id=layer,
                    scope="global",
                    controller_input=CONTROLLER_INPUT[cell["arm_id"]],
                    batch_tokens=sum(requested) // 2, capacity_rows=[sum(requested) // 2],
                    top_k=2,
                    requested=requested,
                    admitted=admitted,
                    capacity=capacity,
                    bias_before=[0.0] * 8,
                    bias_after=[0.0] * 8,
                    controller_metrics={"optimizer_update_applied": True},
                )
            )
    writer.finish()
    (tel_dir / "pairing_rank00000.json").write_text(
        json.dumps(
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
    # The adapter writes adapter_runtime.json on rank 0 at install;
    # confirmatory analysis requires world_size strict int 1 in it.
    (tel_dir / "adapter_runtime.json").write_text(
        json.dumps({"world_size": 1}), encoding="utf-8"
    )
    return run_dir


def _small_runs(tmp_path):
    protocol = default_protocol(
        seeds=(1,),
        arm_ids=("M0", "M2", "M3"),
        capacity_names=("disabled", "stress_075"),
        token_budget=4096,
        data_manifest_sha256="a" * 64,
        seed_provenance="power-calculated",
        bootstrap_replicates=200,
    )
    plan_path = tmp_path / "plan.json"
    plan = write_plan(protocol, plan_path)
    run_root = tmp_path / "runs"
    for cell in plan["cells"]:
        _write_run(run_root, plan, cell)
    return plan_path, plan, run_root


def _tamper_row(run_root, cell, mutate):
    tel = run_root / cell["cell_id"] / "telemetry" / "rank00000.jsonl"
    rows = [json.loads(line) for line in tel.read_text().splitlines()]
    mutate(rows[0])
    tel.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )


def _cell(plan, arm, capacity):
    return next(
        c
        for c in plan["cells"]
        if c["arm_id"] == arm and c["capacity_name"] == capacity
    )


@pytest.mark.parametrize(
    "arm,capacity,mutate,match",
    [
        # Capacity for a different factor than the cell's 0.75.
        ("M3", "stress_075",
         lambda r: r.update(capacity_counts=[512] * 8),
         "does not match capacity factor"),
        # Null capacity outside the disabled cell.
        ("M3", "stress_075",
         lambda r: r.update(
             capacity_counts=None, rejected_counts=None,
             admitted_counts=[512] * 8, dropped_total=0,
             clipped_experts=0, all_experts_saturated=False,
         ),
         "null.*only valid for the disabled"),
        # Non-null capacity inside the disabled cell.
        ("M3", "disabled",
         lambda r: r.update(
             capacity_counts=[512] * 8, rejected_counts=[0] * 8,
             clipped_experts=0, all_experts_saturated=True,
         ),
         "disabled.*null capacity is required"),
        ("M3", "stress_075", lambda r: r.update(scope="local"),
         "not the protocol-frozen 'global'"),
        ("M3", "stress_075",
         lambda r: r.update(controller_input="admitted"),
         "controller_input.*does not match arm"),
        ("M0", "stress_075",
         lambda r: r.update(controller_input="requested"),
         "controller_input.*does not match arm"),
        # Row geometry vs plan model geometry.
        ("M3", "stress_075", lambda r: r.update(experts=4),
         "geometry disagrees"),
        ("M3", "stress_075", lambda r: r.update(top_k=1),
         "geometry disagrees"),
        # batch_tokens mass balance: sum(R)=4096 != 2*2047.
        ("M3", "stress_075", lambda r: r.update(batch_tokens=2047),
         "mass conservation"),
        # Strict integer counts (float counts must not truncate).
        ("M3", "stress_075",
         lambda r: r.update(requested_counts=[512.0] * 8),
         "strict integers"),
        # Layer outside the plan model.
        ("M3", "stress_075", lambda r: r.update(layer_id=12),
         "outside"),
    ],
)
def test_analysis_binds_telemetry_to_cell_semantics(
    tmp_path, arm, capacity, mutate, match
):
    plan_path, plan, run_root = _small_runs(tmp_path)
    _tamper_row(run_root, _cell(plan, arm, capacity), mutate)
    with pytest.raises(BenchError, match=match):
        analyze_plan(plan_path, run_root, out_dir=tmp_path / "out")


def test_analysis_pairing_rank_must_match_telemetry_rank(tmp_path):
    plan_path, plan, run_root = _small_runs(tmp_path)
    cell = _cell(plan, "M3", "stress_075")
    tel_dir = run_root / cell["cell_id"] / "telemetry"
    record = json.loads(
        (tel_dir / "pairing_rank00000.json").read_text(encoding="utf-8")
    )
    record["rank"] = 1
    (tel_dir / "pairing_rank00000.json").unlink()
    (tel_dir / "pairing_rank00001.json").write_text(
        json.dumps(record), encoding="utf-8"
    )
    with pytest.raises(BenchError, match="does not match the telemetry rank"):
        analyze_plan(plan_path, run_root, out_dir=tmp_path / "out")


@pytest.mark.parametrize(
    "patch",
    [{"exit_code": 1}, {"exit_code": None}, {"failure": "boom"}],
)
def test_succeeded_state_requires_exit_zero_and_no_failure(tmp_path, patch):
    plan_path, plan, run_root = _small_runs(tmp_path)
    cell = _cell(plan, "M3", "stress_075")
    state_path = run_root / cell["cell_id"] / "state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state.update(patch)
    state_path.write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(BenchError, match="SUCCEEDED requires exit_code 0"):
        analyze_plan(plan_path, run_root, out_dir=tmp_path / "out")


def test_complete_full_matrix_label_and_secondary_not_computable(tmp_path):
    protocol = default_protocol(
        arm_ids=("M0", "M2", "M3"),
        token_budget=4096,
        data_manifest_sha256="a" * 64,
        seed_provenance="power-calculated",
        bootstrap_replicates=200,
    )
    assert protocol.complete is True
    plan_path = tmp_path / "plan.json"
    plan = write_plan(protocol, plan_path)
    run_root = tmp_path / "runs"
    for cell in plan["cells"]:
        # Constant arm offsets: secondary diffs have zero variance.
        offset = {"M0": 0.3, "M2": 0.2, "M3": 0.1}[cell["arm_id"]]
        _write_run(
            run_root, plan, cell, nll=2.0 + offset
        )
    analysis = analyze_plan(plan_path, run_root, out_dir=tmp_path / "out")
    assert analysis["pairing_parity"]["status"] == "parity_verified"
    assert (
        analysis["primary_contrast"]["status_label"]
        == "confirmatory_complete"
    )
    for item in analysis["secondary_comparisons"]:
        effect = item["effect"]
        assert effect["p_value_bootstrap"] is None
        assert effect["p_value_status"].startswith("not_computable")
        assert item["p_value_holm"] is None
    report = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert "not computable" in report
    # Primary TV diffs are constant across seeds here: inference is
    # explicitly not_computable, never silently absent.
    inference = analysis["primary_contrast"]["effect"]["inference"]
    assert inference["status"] == "not_computable"
    assert "Primary inference: not computable" in report

    # A stray directory without state.json is counted and blocks the
    # full-matrix label even though every plan cell succeeded.
    (run_root / "stray-partial-run").mkdir()
    strayed = analyze_plan(plan_path, run_root, out_dir=tmp_path / "out-stray")
    assert strayed["run_inventory"]["extra_directories"] == [
        "stray-partial-run"
    ]
    assert strayed["run_inventory"]["directories_without_state"] == [
        "stray-partial-run"
    ]
    assert strayed["primary_contrast"]["status_label"] == "partial_coverage"
    (run_root / "stray-partial-run").rmdir()

    # Remove one cell: full-matrix coverage is gone, so the label
    # drops to partial even though the plan itself is complete.
    victim = _cell(plan, "M0", "disabled")
    (run_root / victim["cell_id"]).rename(tmp_path / "removed")
    partial = analyze_plan(plan_path, run_root, out_dir=tmp_path / "out2")
    assert partial["primary_contrast"]["status_label"] == "partial_coverage"
    assert partial["pairing_parity"]["status"] == "parity_partial"


def test_bootstrap_p_value_guards():
    with pytest.raises(BenchError, match="not computable.*fewer than 2"):
        bootstrap_p_value([1.0], replicates=200, seed=0)
    with pytest.raises(BenchError, match="not computable.*zero variance"):
        bootstrap_p_value([1.0, 1.0, 1.0], replicates=200, seed=0)
    # Computable p is never exactly 0.
    p = bootstrap_p_value([1.0, 1.1, 0.9, 1.05, 0.95], replicates=200, seed=0)
    assert 0.0 < p < 0.05


# --- launch builder -------------------------------------------------------


@pytest.fixture(scope="module")
def builder_env(tmp_path_factory):
    root = tmp_path_factory.mktemp("rereview-builder")
    megatron_root = root / "Megatron-LM"
    megatron_root.mkdir()
    (megatron_root / "pretrain_gpt.py").write_text("# entry\n", encoding="utf-8")
    for name in ("train", "valid", "test"):
        (root / f"data_{name}.bin").write_text("bin\n", encoding="utf-8")
        (root / f"data_{name}.idx").write_text("idx\n", encoding="utf-8")
    tokenizer_dir = root / "tokenizer"
    tokenizer_dir.mkdir()
    sitecustomize_dir = root / "sitecustomize"
    sitecustomize_dir.mkdir()
    (sitecustomize_dir / "sitecustomize.py").write_text(
        "# bootstrap\n", encoding="utf-8"
    )
    return root, megatron_root, tokenizer_dir, sitecustomize_dir


def _launch_config(builder_env, **overrides):
    from moe_bench.bench.launch_builder import LaunchConfig

    root, megatron_root, tokenizer_dir, sitecustomize_dir = builder_env
    values = dict(
        megatron_root=megatron_root,
        megatron_script=None,
        nproc_per_node=1,
        device_ids=None,
        data_train_prefix=root / "data_train",
        data_valid_prefix=root / "data_valid",
        tokenizer_dir=tokenizer_dir,
        sitecustomize_dir=sitecustomize_dir,
        extra_args=(),
        scope="global",
        allow_incomplete_plan=True,
    )
    values.update(overrides)
    return LaunchConfig(**values)


@pytest.mark.parametrize(
    "flag",
    [
        "--moe-token-drop-policy=position",
        "--moe-router-topk-scaling-factor=2.0",
        "--moe-z-loss-coeff=0.001",
        "--moe-input-jitter-eps=0.01",
        "--load=/tmp/ckpt",
        "--load-optimizer",
        "--split=90,5,5",
        "--num-layers=2",
        "--hidden-size=128",
        "--moe-router-dtype=fp32",  # any moe-router-* flag
        "--moe-ffn-hidden-size=3072",  # any moe-* flag
        "--data-cache-path=/tmp/cache",
        "--tokenizer-type=NullTokenizer",
        "--num-attention-heads=4",
        "--ffn-hidden-size=3072",
        "--num-lay=2",  # argparse abbreviation of an owned flag
        "--moe-token-drop=position",
    ],
)
def test_extra_args_frozen_flags_denied(builder_env, flag):
    with pytest.raises(BenchError, match="denied|owned"):
        _launch_config(builder_env, extra_args=(flag,)).validate()


def test_builder_emits_layers_hidden_from_plan_geometry(builder_env, tmp_path):
    from moe_bench.bench.launch_builder import build_run_command

    protocol = dataclasses.replace(
        default_protocol(seeds=(1,), arm_ids=("M0", "M2", "M3")),
        model=ModelConfig(
            experts=8, top_k=2, moe_layers=3, hidden_size=256,
            sequence_length=2048,
        ),
    )
    plan = write_plan(protocol, tmp_path / "plan.json")
    cell_id = _cell(plan, "M3", "disabled")["cell_id"]
    argv = build_run_command(
        plan, cell_id, _launch_config(builder_env)
    )["argv"]
    assert argv[argv.index("--num-layers") + 1] == "3"
    assert argv[argv.index("--hidden-size") + 1] == "256"


def test_builder_scope_local_rejected_confirmatory_incomplete(
    builder_env, tmp_path
):
    from moe_bench.bench.launch_builder import build_run_command

    plan = write_plan(
        default_protocol(seeds=(1,), arm_ids=("M0", "M2", "M3")),
        tmp_path / "plan.json",
    )
    cell_id = _cell(plan, "M2", "disabled")["cell_id"]
    with pytest.raises(BenchError, match="frozen 'global'"):
        build_run_command(
            plan, cell_id, _launch_config(builder_env, scope="local")
        )


def test_builder_verifies_protocol_hash(builder_env, tmp_path):
    from moe_bench.bench.launch_builder import build_run_command

    plan = write_plan(
        default_protocol(seeds=(1,), arm_ids=("M0", "M2", "M3")),
        tmp_path / "plan.json",
    )
    cell_id = _cell(plan, "M3", "disabled")["cell_id"]
    tampered = copy.deepcopy(plan)
    tampered["protocol"]["token_budget"] = 8192
    with pytest.raises(BenchError, match="protocol_hash does not match"):
        build_run_command(tampered, cell_id, _launch_config(builder_env))
    hashless = copy.deepcopy(plan)
    del hashless["protocol_hash"]
    with pytest.raises(BenchError, match="protocol_hash does not match"):
        build_run_command(hashless, cell_id, _launch_config(builder_env))


# --- adapter actual-config bias rate --------------------------------------


def test_adapter_bias_rate_per_arm():
    from types import SimpleNamespace

    from moe_bench.bench.adapters.megatron_62c063f2 import (
        validate_actual_router_config,
    )

    def cfg(arm, rate):
        return SimpleNamespace(
            moe_router_score_function="sigmoid",
            moe_aux_loss_coeff=0.01 if arm == "aux_loss" else 0.0,
            moe_router_bias_update_rate=rate,
        )

    for arm in ("requested", "admitted"):
        validate_actual_router_config(cfg(arm, 0.001), arm)
        with pytest.raises(RuntimeError, match="bias_update_rate"):
            validate_actual_router_config(cfg(arm, 0.0), arm)
    for arm in ("none", "aux_loss", "qb", "id_requested"):
        validate_actual_router_config(cfg(arm, 0.0), arm)
        # The pinned 1e-3 default left in place is drift for these arms.
        with pytest.raises(RuntimeError, match="bias_update_rate"):
            validate_actual_router_config(cfg(arm, 0.001), arm)
    with pytest.raises(RuntimeError, match="bias_update_rate"):
        validate_actual_router_config(
            SimpleNamespace(
                moe_router_score_function="sigmoid", moe_aux_loss_coeff=0.0
            ),
            "none",
        )


# --- protocol strictness ----------------------------------------------------


@pytest.mark.parametrize(
    "field", ["experts", "top_k", "moe_layers", "hidden_size", "sequence_length"]
)
@pytest.mark.parametrize("bad", [0, -1, True, 1.5, "8"])
def test_protocol_model_geometry_positive_strict_ints(field, bad):
    protocol = dataclasses.replace(
        default_protocol(seeds=(1,)),
        model=dataclasses.replace(ModelConfig(), **{field: bad}),
    )
    with pytest.raises(BenchError, match=field):
        protocol.validate()


def test_protocol_token_budget_and_bootstrap_sanity():
    base = default_protocol(seeds=(1,))
    with pytest.raises(BenchError, match="below one sequence"):
        dataclasses.replace(base, token_budget=2047).validate()
    dataclasses.replace(base, token_budget=2048).validate()
    for bad in (99, 100.0, True, "100"):
        with pytest.raises(BenchError, match="bootstrap_replicates"):
            dataclasses.replace(base, bootstrap_replicates=bad).validate()
    dataclasses.replace(base, bootstrap_replicates=100).validate()
    for bad in (-1, True, 0.0, "0"):
        with pytest.raises(BenchError, match="bootstrap_seed"):
            dataclasses.replace(base, bootstrap_seed=bad).validate()


def test_protocol_histogram_bins_strict_int():
    base = default_protocol(
        plan_kind="dev", arm_ids=("M0", "M2", "M3", "M4")
    )
    bad = dataclasses.replace(
        base,
        arm_params={
            **base.arm_params,
            "M4": {**base.arm_params["M4"], "histogram_bins": 1000.0},
        },
    )
    with pytest.raises(BenchError, match="M4 gate"):
        bad.validate()


@pytest.mark.parametrize(
    "patch",
    [
        {"model": "not-a-model"},
        {"arm_ids": 123},
        {"arm_ids": ("M0", 2, "M3")},
        {"capacity_names": "disabled"},
        {"seeds": "17"},
        {"seeds": ([17],)},
        {"arm_params": []},
        {"bootstrap_replicates": "10000"},
        {"evaluation_window": 5},
        {"supporting_metrics": 5},
    ],
)
def test_protocol_malformed_types_raise_bench_error(patch):
    protocol = dataclasses.replace(default_protocol(seeds=(1,)), **patch)
    with pytest.raises(BenchError):
        protocol.validate()


# --- pairing strictness -----------------------------------------------------


def test_pairing_write_once_strict_type_equality(tmp_path):
    from moe_bench.bench.pairing import pairing_record, write_pairing_record

    record = pairing_record(
        run_id="c1", seed=1, rank=0,
        first_batch_hash="a" * 64, initial_weight_checksum="b" * 64,
    )
    path = tmp_path / "pairing_rank00000.json"
    assert write_pairing_record(path, record) is True
    assert write_pairing_record(path, dict(record)) is False
    # bool seed / float rank in the existing file are NOT the integer
    # record, even though True == 1 and 0.0 == 0.
    for field, value in (("seed", True), ("rank", 0.0)):
        path.write_text(
            json.dumps({**record, field: value}), encoding="utf-8"
        )
        with pytest.raises(BenchError, match="write-once"):
            write_pairing_record(path, record)


def test_pairing_duplicate_cell_key_rejected():
    from moe_bench.bench.pairing import check_pairing_parity, pairing_record

    def record(run_id):
        return {
            **pairing_record(
                run_id=run_id, seed=17, rank=0,
                first_batch_hash="a" * 64,
                initial_weight_checksum="b" * 64,
            ),
            "arm_id": "M3",
            "capacity_name": "stress_075",
        }

    with pytest.raises(BenchError, match="duplicate pairing record"):
        check_pairing_parity([record("c1"), record("c1")])
    # Same plan cell/rank under a different run id is also a duplicate.
    with pytest.raises(BenchError, match="duplicate pairing record"):
        check_pairing_parity([record("c1"), record("c2")])


# --- source audit signature anchors -----------------------------------------


def test_source_audit_signature_anchors(tmp_path):
    from moe_bench.bench.adapters.source_audit import audit_pinned_source
    from tests.bench.test_source_audit import PINNED_FIXTURE, _write_fixture

    # Removing the ceil capacity formula (leaving the bare function
    # name) must fail the moe_utils anchor.
    fixture = dict(PINNED_FIXTURE)
    utils = "megatron/core/transformer/moe/moe_utils.py"
    fixture[utils] = fixture[utils].replace(
        "capacity = math.ceil((num_tokens / num_experts) * capacity_factor)",
        "capacity = int(num_tokens / num_experts * capacity_factor)",
    )
    _write_fixture(tmp_path, fixture)
    results = {r.relative_path: r for r in audit_pinned_source(tmp_path)}
    assert results[utils].passed is False
    assert any("math.ceil" in missing for missing in results[utils].missing)
