"""Final re-review fixes: H1 layer identity, H2 wholesale overrides,
M1 capacity basis, M2 coverage/pairing, L1 primary inference status,
L2 protocol strictness + exact --lr."""

from __future__ import annotations

import copy
import dataclasses
import json
from types import SimpleNamespace

import pytest
import torch

import moe_bench.bench.adapters.megatron_62c063f2 as adapter
from moe_bench.bench.adapters.megatron_62c063f2 import layer_id_from_module
from moe_bench.bench.adapters.source_audit import audit_pinned_source
from moe_bench.bench.analysis import (
    _bind_telemetry_rows,
    _expected_capacity,
    analyze_plan,
    load_run_inventory,
)
from moe_bench.bench.metrics import primary_contrast_inference
from moe_bench.bench.protocol import (
    ExperimentProtocol,
    RunCell,
    default_protocol,
    load_plan,
    plan_matrix,
    write_plan,
)
from moe_bench.bench.telemetry import iter_telemetry, make_record, validate_record
from moe_bench.data.errors import BenchError
from tests.bench.test_adapter_controllers import (
    FakeRouterConfig,
    _install_fake_megatron,
    _setup_env,
)
from tests.bench.test_rereview_fixes import (
    _cell,
    _launch_config,
    _small_runs,
    _tamper_row,
    builder_env,  # noqa: F401  (pytest fixture)
)
from tests.bench.test_source_audit import PINNED_FIXTURE, _write_fixture

# --- H1: layer_number (1-indexed) -> layer_id (0-indexed) ------------------


@pytest.mark.parametrize("layer_number,layer_id", [(1, 0), (2, 1), (12, 11)])
def test_layer_id_normalizes_one_indexed_layer_number(layer_number, layer_id):
    module = SimpleNamespace(layer_number=layer_number)
    assert layer_id_from_module(module) == layer_id


@pytest.mark.parametrize(
    "module",
    [
        SimpleNamespace(layer_number=None),  # pinned router pre-assignment
        SimpleNamespace(layer_number=0),
        SimpleNamespace(layer_number=-1),
        SimpleNamespace(layer_number=True),
        SimpleNamespace(layer_number=1.0),
        SimpleNamespace(layer_number="1"),
        SimpleNamespace(),  # attribute missing entirely
    ],
)
def test_layer_id_rejects_unassigned_or_malformed_layer_number(module):
    with pytest.raises(BenchError, match="1-indexed"):
        layer_id_from_module(module)


def test_adapter_fake_router_layer_number_12_emits_layer_id_11(
    monkeypatch, tmp_path
):
    # The fake mirrors the pinned semantics: layer_number starts at 1.
    tel_dir = tmp_path / "tel_layer"
    fake = _install_fake_megatron(monkeypatch, tmp_path)
    _setup_env(monkeypatch, fake.root, tel_dir, "requested")
    adapter.install()
    cfg = FakeRouterConfig(
        num_moe_experts=4,
        moe_router_topk=2,
        moe_expert_capacity_factor=None,
        moe_router_bias_update_rate=0.001,
    )
    router = fake.router_mod.TopKRouter(cfg)
    assert router.layer_number == 1
    router.layer_number = 12  # as set_layer_number(12) would assign
    router.routing(torch.tensor([[5.0, 4.0, -5.0, -5.0]] * 4))
    fake.finalize_mod._update_router_expert_bias([router], cfg)
    fake.finalize_mod.reset_model_temporary_tensors(cfg, [router])
    fake.opt_mod.FP32Optimizer().step()
    adapter.flush()
    rows = list(iter_telemetry(tel_dir / "rank00000.jsonl"))
    assert [row["layer_id"] for row in rows] == [11]
    assert rows[0]["capacity_rows"] == [4]


def test_adapter_unassigned_layer_number_fails_closed(monkeypatch, tmp_path):
    tel_dir = tmp_path / "tel_layer_bad"
    fake = _install_fake_megatron(monkeypatch, tmp_path)
    _setup_env(monkeypatch, fake.root, tel_dir, "requested")
    adapter.install()
    cfg = FakeRouterConfig(
        num_moe_experts=4,
        moe_router_topk=2,
        moe_expert_capacity_factor=None,
        moe_router_bias_update_rate=0.001,
    )
    router = fake.router_mod.TopKRouter(cfg)
    router.layer_number = None  # never assigned by the transformer layer
    router.routing(torch.tensor([[5.0, 4.0, -5.0, -5.0]] * 4))
    with pytest.raises(BenchError, match="1-indexed"):
        fake.finalize_mod._update_router_expert_bias([router], cfg)


def test_source_audit_anchors_layer_number_semantics(tmp_path):
    # Removing the pinned 1-indexed statement must fail the
    # transformer_layer anchor; removing router propagation must fail
    # the router anchor.
    fixture = dict(PINNED_FIXTURE)
    layer_path = "megatron/core/transformer/transformer_layer.py"
    fixture[layer_path] = fixture[layer_path].replace(
        "# layer_number is 1-indexed, so we need to subtract 1 to get the correct index",
        "# layer_number semantics changed",
    )
    _write_fixture(tmp_path / "a", fixture)
    results = {r.relative_path: r for r in audit_pinned_source(tmp_path / "a")}
    assert results[layer_path].passed is False
    assert any("1-indexed" in missing for missing in results[layer_path].missing)

    fixture = dict(PINNED_FIXTURE)
    router_path = "megatron/core/transformer/moe/router.py"
    fixture[router_path] = fixture[router_path].replace(
        "self.layer_number = layer_number", "self.layer_number = layer_number - 1"
    )
    _write_fixture(tmp_path / "b", fixture)
    results = {r.relative_path: r for r in audit_pinned_source(tmp_path / "b")}
    assert results[router_path].passed is False


# --- H2: wholesale config/spec/module overrides denied ----------------------


@pytest.mark.parametrize(
    "flag",
    [
        "--yaml-cfg=/tmp/args.yaml",
        "--yaml-cfg",
        "--yaml",  # abbreviation
        "--spec=local",
        "--spec",
        "--spe",  # abbreviation
        "--heterogeneous-layers-config-path=/tmp/model.json",
        "--heterogeneous-layers-config-encoded-json={}",
        "--heterogeneous-layers-config",
        "--heterogeneous",
        "--kitchen-config-file=/tmp/kitchen.yaml",
        "--te-precision-config-file=/tmp/te.json",
        "--tp-comm-overlap-cfg=/tmp/cfg.json",
        "--nccl-communicator-config-path=/tmp/nccl.yaml",
        "--data-args-path=/tmp/data.json",
        "--per-split-data-args-path=/tmp/split.json",
        "--per-dataset-sequences-path=/tmp/seq.json",
        "--sft-mock-dataset-config-json={}",
        "--varlen-mock-dataset-config-json={}",
        "--hybrid-layer-pattern=M-M-E",
        "--hybrid-override-pattern=M-M-E",
        "--mtp-hybrid-override-pattern=E",
        "--pipeline-model-parallel-layout=E|E",
        "--decoder-num-layers=2",
        "--encoder-num-layers=2",
        "--num-layers-per-virtual-pipeline-stage=2",
        "--override-ckpt-iteration=10",
        "--adlr-autoresume",
        "--logits-load-dir=/tmp/logits",
        "--non-persistent-global-ckpt-dir=/tmp/ckpt",
        "--some-future-config-file=/tmp/x",  # generic config-file marker
        "--some-future-config-path=/tmp/x",
        "--some-future-yaml=/tmp/x",
        "--langrl-env-config=/tmp/x",
        "--config=/tmp/x",
        "--vocab-file=/tmp/vocab.json",
        "--merge-file=/tmp/merges.txt",
        "--heterogeneous-block-specs",
    ],
)
def test_extra_args_wholesale_overrides_denied(builder_env, flag):  # noqa: F811
    with pytest.raises(BenchError, match="denied|owned"):
        _launch_config(builder_env, extra_args=(flag,)).validate()


@pytest.mark.parametrize("flag", ["--lr", "--lr=0.001"])
def test_extra_args_exact_lr_denied_since_lr_freeze(builder_env, flag):  # noqa: F811
    # Since the 24 Dec 2026 LR freeze the builder owns --lr (peak
    # 3e-4, warmup 10, cosine decay 100); operator override refused.
    with pytest.raises(BenchError, match="denied|owned"):
        _launch_config(builder_env, extra_args=(flag,)).validate()


@pytest.mark.parametrize("flag", ["--l", "--lr-decay", "--lr-decay-iters=10"])
def test_extra_args_lr_abbreviations_and_decay_still_denied(
    builder_env, flag  # noqa: F811
):
    with pytest.raises(BenchError, match="denied|abbreviation"):
        _launch_config(builder_env, extra_args=(flag,)).validate()


# --- M1: capacity_rows basis + exact accumulated identity -------------------


def test_expected_capacity_exact_per_call_ceil():
    # Two 1000-row calls: ceil(0.75*2*1000/8)=188 each, total 376.
    # The collapsed batch-derived formula would give 375.
    assert (
        _expected_capacity(0.75, capacity_rows=(1000, 1000), top_k=2, experts=8)
        == 376
    )
    # Padding: 4096 rows presented, capacity is on rows, not valid tokens.
    assert (
        _expected_capacity(0.75, capacity_rows=(4096,), top_k=2, experts=8)
        == 768
    )
    assert (
        _expected_capacity(1.25, capacity_rows=(2048,), top_k=2, experts=8)
        == 640
    )


def _record_kwargs(**overrides):
    kwargs = dict(
        run_id="cell",
        seed=17,
        arm="M3",
        step=1,
        layer_id=0,
        scope="global",
        controller_input="requested",
        batch_tokens=8,
        capacity_rows=[8],
        top_k=2,
        requested=[2] * 8,
        admitted=[1] * 8,
        capacity=[1] * 8,
        bias_before=[0.0] * 8,
        bias_after=[0.0] * 8,
        controller_metrics={"optimizer_update_applied": True},
    )
    kwargs.update(overrides)
    return kwargs


def test_make_record_requires_capacity_rows_basis():
    kwargs = _record_kwargs()
    del kwargs["capacity_rows"]
    with pytest.raises(TypeError, match="capacity_rows"):
        make_record(**kwargs)
    row = make_record(**_record_kwargs(capacity_rows=[5, 5]))
    assert row["schema_version"] == 3
    assert row["capacity_rows"] == [5, 5]


@pytest.mark.parametrize(
    "basis", [[], [8.0], [True], [-1], "8", 8, None, [4, "4"]]
)
def test_validate_record_rejects_malformed_capacity_rows(basis):
    row = make_record(**_record_kwargs())
    row["capacity_rows"] = basis
    with pytest.raises(BenchError, match="capacity_rows"):
        validate_record(row, experts=8, top_k=2)


def test_validate_record_capacity_rows_below_batch_tokens():
    row = make_record(**_record_kwargs())
    row["capacity_rows"] = [7]  # fewer rows incl. padding than valid tokens
    with pytest.raises(BenchError, match="capacity_rows total"):
        validate_record(row, experts=8, top_k=2)


def test_adapter_records_capacity_rows_per_call_incl_padding(
    monkeypatch, tmp_path
):
    tel_dir = tmp_path / "tel_basis"
    fake = _install_fake_megatron(monkeypatch, tmp_path)
    _setup_env(monkeypatch, fake.root, tel_dir, "requested")
    adapter.install()
    cfg = FakeRouterConfig(
        num_moe_experts=4,
        moe_router_topk=2,
        moe_expert_capacity_factor=0.75,
        moe_router_bias_update_rate=0.001,
    )
    router = fake.router_mod.TopKRouter(cfg)
    logits = torch.tensor([[5.0, 4.0, -5.0, -5.0]] * 4)
    # Call 1: 4 rows, 1 padding -> 3 valid. Call 2: 2 rows, 0 padding.
    router.routing(
        logits, padding_mask=torch.tensor([False, False, False, True])
    )
    router.routing(logits[:2])
    fake.finalize_mod._update_router_expert_bias([router], cfg)
    fake.finalize_mod.reset_model_temporary_tensors(cfg, [router])
    fake.opt_mod.FP32Optimizer().step()
    adapter.flush()
    rows = list(iter_telemetry(tel_dir / "rank00000.jsonl"))
    assert len(rows) == 1
    row = rows[0]
    assert row["capacity_rows"] == [4, 2]
    assert row["batch_tokens"] == 5
    # ceil(0.75*2*4/4) + ceil(0.75*2*2/4) = 2 + 1 = 3 per expert.
    assert row["capacity_counts"] == [3] * 4
    assert row["layer_id"] == 0


def test_analysis_capacity_identity_uses_recorded_basis(tmp_path):
    # Basis claiming 4096 rows presented (half padding) with the
    # no-padding capacity 384 must fail the exact identity.
    plan_path, plan, run_root = _small_runs(tmp_path)
    _tamper_row(
        run_root,
        _cell(plan, "M3", "stress_075"),
        lambda r: r.update(capacity_rows=(4096,)),
    )
    with pytest.raises(BenchError, match="does not match capacity factor"):
        analyze_plan(plan_path, run_root, out_dir=tmp_path / "out")


def test_analysis_accepts_consistent_padding_basis(tmp_path):
    # Every paired cell presents 4096 rows (2048 valid + padding) at
    # step 1 layer 0; stress capacity is then exactly 768.
    plan_path, plan, run_root = _small_runs(tmp_path)
    for cell in plan["cells"]:
        def mutate(row, cell=cell):
            row["capacity_rows"] = [4096]
            if cell["capacity_name"] == "stress_075":
                row["capacity_counts"] = [768] * 8
                row["all_experts_saturated"] = False

        _tamper_row(run_root, cell, mutate)
    analysis = analyze_plan(plan_path, run_root, out_dir=tmp_path / "out")
    assert analysis["primary_contrast"]["effect"]["status"] == "ok"


def test_analysis_legacy_row_fails_closed_confirmatory(tmp_path):
    plan_path, plan, run_root = _small_runs(tmp_path)

    def legacy(row):
        row["schema_version"] = 2
        del row["capacity_rows"]

    _tamper_row(run_root, _cell(plan, "M3", "stress_075"), legacy)
    with pytest.raises(BenchError, match="legacy telemetry row.*capacity_rows"):
        analyze_plan(plan_path, run_root, out_dir=tmp_path / "out")


def test_bind_legacy_rows_dev_only():
    # Schema-v2 rows (no capacity_rows) bind under a dev plan via the
    # documented legacy single-call assumption, and fail closed under
    # a confirmatory plan.
    rows = []
    for step in range(1, 101):
        for layer in range(12):
            row = make_record(
                run_id="cell",
                seed=999,
                arm="M3",
                step=step,
                layer_id=layer,
                scope="global",
                controller_input="requested",
                batch_tokens=2048,
                capacity_rows=[2048],
                top_k=2,
                requested=[512] * 8,
                admitted=[384] * 8,
                capacity=[384] * 8,
                bias_before=[0.0] * 8,
                bias_after=[0.0] * 8,
                controller_metrics={"optimizer_update_applied": True},
            )
            row["schema_version"] = 2
            del row["capacity_rows"]
            rows.append(row)
    cell = {
        "cell_id": "cell",
        "arm_id": "M3",
        "capacity_name": "stress_075",
        "capacity_factor": 0.75,
        "seed": 999,
    }
    bound = _bind_telemetry_rows(
        rows, cell, experts=8, top_k=2, expected_layers=12, plan_kind="dev"
    )
    assert len(bound) == 1200
    with pytest.raises(BenchError, match="legacy telemetry row"):
        _bind_telemetry_rows(
            rows,
            cell,
            experts=8,
            top_k=2,
            expected_layers=12,
            plan_kind="confirmatory",
        )


# --- M2: coverage, duplicates, controller outcome, pairing, rank -----------


def _rewrite_rows(run_root, cell, transform):
    tel = run_root / cell["cell_id"] / "telemetry" / "rank00000.jsonl"
    rows = [json.loads(line) for line in tel.read_text().splitlines()]
    rows = transform(rows)
    tel.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )


def test_analysis_requires_full_step_coverage_not_only_window(tmp_path):
    plan_path, plan, run_root = _small_runs(tmp_path)
    cell = _cell(plan, "M3", "stress_075")
    _rewrite_rows(
        run_root, cell, lambda rows: [r for r in rows if r["step"] != 1]
    )
    with pytest.raises(BenchError, match="exact grid steps 1..100"):
        analyze_plan(plan_path, run_root, out_dir=tmp_path / "out")


def test_analysis_rejects_extra_step_beyond_coverage(tmp_path):
    plan_path, plan, run_root = _small_runs(tmp_path)
    cell = _cell(plan, "M3", "stress_075")

    def add_step(rows):
        extra = dict(rows[0], step=101)
        return rows + [extra]

    _rewrite_rows(run_root, cell, add_step)
    with pytest.raises(BenchError, match="exact grid steps 1..100.*extra"):
        analyze_plan(plan_path, run_root, out_dir=tmp_path / "out")


def test_analysis_rejects_duplicate_row_any_step(tmp_path):
    plan_path, plan, run_root = _small_runs(tmp_path)
    cell = _cell(plan, "M3", "stress_075")
    # Duplicate at step 1, outside the evaluation window.
    _rewrite_rows(run_root, cell, lambda rows: rows + [dict(rows[0])])
    with pytest.raises(BenchError, match="duplicate telemetry row at step 1"):
        analyze_plan(plan_path, run_root, out_dir=tmp_path / "out")


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r.update(controller_metrics=None),
        lambda r: r.update(controller_metrics={}),
        lambda r: r.update(
            controller_metrics={"optimizer_update_applied": None}
        ),
        lambda r: r.pop("controller_metrics"),
    ],
)
def test_analysis_requires_optimizer_update_applied_true(
    tmp_path, mutate
):
    plan_path, plan, run_root = _small_runs(tmp_path)
    _tamper_row(run_root, _cell(plan, "M3", "stress_075"), mutate)
    with pytest.raises(
        BenchError, match="optimizer_update_applied=True|requires controller_metrics"
    ):
        analyze_plan(plan_path, run_root, out_dir=tmp_path / "out")


def test_analysis_paired_batch_tokens_must_match(tmp_path):
    plan_path, plan, run_root = _small_runs(tmp_path)

    def halve_batch(row):
        # Internally consistent row (mass balance + exact capacity)
        # presenting half the paired batch.
        row.update(
            batch_tokens=1024,
            capacity_rows=[1024],
            requested_counts=[256] * 8,
            admitted_counts=[192] * 8,
            capacity_counts=[192] * 8,
            rejected_counts=[64] * 8,
            dropped_total=512,
            clipped_experts=8,
            all_experts_saturated=True,
        )

    _tamper_row(run_root, _cell(plan, "M3", "stress_075"), halve_batch)
    with pytest.raises(BenchError, match="paired batch_tokens mismatch"):
        analyze_plan(plan_path, run_root, out_dir=tmp_path / "out")


def test_analysis_extra_directory_without_state_counted(tmp_path):
    plan_path, plan, run_root = _small_runs(tmp_path)
    (run_root / "stray-run").mkdir()
    (run_root / "stray-run" / "partial.json").write_text(
        "{}", encoding="utf-8"
    )
    inventory = load_run_inventory(plan, run_root)
    assert inventory["summary"]["extra_directories"] == ["stray-run"]
    assert inventory["summary"]["directories_without_state"] == ["stray-run"]
    analysis = analyze_plan(plan_path, run_root, out_dir=tmp_path / "out")
    assert analysis["run_inventory"]["extra_directories"] == ["stray-run"]
    assert (
        analysis["primary_contrast"]["status_label"]
        != "confirmatory_complete"
    )


def test_analysis_confirmatory_rank_must_be_zero(tmp_path):
    plan_path, plan, run_root = _small_runs(tmp_path)
    cell = _cell(plan, "M3", "stress_075")
    tel_dir = run_root / cell["cell_id"] / "telemetry"
    (tel_dir / "rank00000.jsonl").rename(tel_dir / "rank00001.jsonl")
    record = json.loads(
        (tel_dir / "pairing_rank00000.json").read_text(encoding="utf-8")
    )
    record["rank"] = 1
    (tel_dir / "pairing_rank00000.json").unlink()
    (tel_dir / "pairing_rank00001.json").write_text(
        json.dumps(record), encoding="utf-8"
    )
    with pytest.raises(BenchError, match="requires rank 0"):
        analyze_plan(plan_path, run_root, out_dir=tmp_path / "out")


@pytest.mark.parametrize("world_size", [2, 0, True, "1", 1.0])
def test_analysis_confirmatory_world_size_must_be_one(tmp_path, world_size):
    plan_path, plan, run_root = _small_runs(tmp_path)
    cell = _cell(plan, "M3", "stress_075")
    runtime = (
        run_root / cell["cell_id"] / "telemetry" / "adapter_runtime.json"
    )
    runtime.write_text(
        json.dumps({"world_size": world_size}), encoding="utf-8"
    )
    with pytest.raises(BenchError, match="world_size"):
        analyze_plan(plan_path, run_root, out_dir=tmp_path / "out")


def test_analysis_world_size_one_accepted(tmp_path):
    plan_path, plan, run_root = _small_runs(tmp_path)
    for cell in plan["cells"]:
        runtime = (
            run_root / cell["cell_id"] / "telemetry" / "adapter_runtime.json"
        )
        runtime.write_text(json.dumps({"world_size": 1}), encoding="utf-8")
    analysis = analyze_plan(plan_path, run_root, out_dir=tmp_path / "out")
    assert analysis["primary_contrast"]["effect"]["status"] == "ok"


# --- L1: primary inference explicit not_computable --------------------------


def test_primary_inference_not_computable_single_seed(tmp_path):
    plan_path, plan, run_root = _small_runs(tmp_path)  # one seed
    analysis = analyze_plan(plan_path, run_root, out_dir=tmp_path / "out")
    inference = analysis["primary_contrast"]["effect"]["inference"]
    assert inference["status"] == "not_computable"
    assert "at least 2" in inference["detail"]
    report = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert "Primary inference: not computable" in report


def test_primary_inference_computable_status_ok():
    inference = primary_contrast_inference(
        [0.10, 0.12, 0.09, 0.11, 0.13],
        bootstrap_replicates=200,
        bootstrap_seed=0,
    )
    assert inference["status"] == "ok"
    assert inference["paired_t"]["n"] == 5
    with pytest.raises(BenchError):
        primary_contrast_inference(
            [0.5, 0.5, 0.5], bootstrap_replicates=200, bootstrap_seed=0
        )


# --- L2: protocol type strictness -------------------------------------------


def test_protocol_from_dict_sequence_fields_list_only():
    base = default_protocol(seeds=(1,)).to_dict()
    assert type(base["arm_ids"]) is list
    assert type(base["capacity_names"]) is list
    for field_name in (
        "arm_ids",
        "capacity_names",
        "seeds",
        "supporting_metrics",
        "evaluation_window",
    ):
        for bad in (
            tuple(base[field_name]),
            "M0,M2,M3",
            {"M0": 1},
            123,
            None,
        ):
            payload = copy.deepcopy(base)
            payload[field_name] = bad
            with pytest.raises(BenchError, match="must be a list"):
                ExperimentProtocol.from_dict(payload)


@pytest.mark.parametrize("payload", [[], 123, "protocol", None, True])
def test_protocol_from_dict_non_object_bench_error(payload):
    with pytest.raises(BenchError):
        ExperimentProtocol.from_dict(payload)


def test_protocol_from_dict_arm_params_and_model_types():
    base = default_protocol(seeds=(1,)).to_dict()
    for field_name, bad in (
        ("arm_params", []),
        ("arm_params", "M0"),
        ("model", []),
        ("model", "small"),
    ):
        payload = copy.deepcopy(base)
        payload[field_name] = bad
        with pytest.raises(BenchError):
            ExperimentProtocol.from_dict(payload).validate()


def test_protocol_validate_malformed_nested_types_bench_error():
    base = default_protocol(seeds=(1,))
    # Non-string arm_params key.
    bad = dataclasses.replace(base, arm_params={1: {}, **base.arm_params})
    with pytest.raises(BenchError, match="arm_params keys"):
        bad.validate()
    assert bad.complete is False
    # Non-string unknown parameter key inside an arm.
    params = copy.deepcopy(base.arm_params)
    params["M0"][7] = "x"
    with pytest.raises(BenchError, match="unknown parameter keys"):
        dataclasses.replace(base, arm_params=params).validate()
    # Gate checklist entry with unhashable capacity_name.
    dev = default_protocol(
        plan_kind="dev", arm_ids=("M0", "M2", "M3", "M4")
    )
    params = copy.deepcopy(dev.arm_params)
    params["M4"]["gate_evidence"]["gpu_smoke_checklist"][0][
        "capacity_name"
    ] = ["stress_075"]
    with pytest.raises(BenchError, match="gpu_smoke_checklist"):
        dataclasses.replace(dev, arm_params=params).validate()
    # complete never leaks on malformed fields.
    assert dataclasses.replace(base, arm_ids=123).complete is False
    assert dataclasses.replace(base, arm_params=[]).complete is False


@pytest.mark.parametrize(
    "kwargs",
    [
        {"arm_ids": "M0,M2,M3"},
        {"arm_ids": ("M0", "M2", "ZZ")},
        {"arm_ids": ("M0", "M2", 3)},
        {"seeds": 17},
        {"seeds": "17"},
        {"capacity_names": "disabled"},
        {"capacity_names": ("disabled", 7)},
        {"gated_arms": "M4"},
        {"gate_evidence": []},
        {"gate_evidence": {"M4": "passed"}},
    ],
)
def test_default_protocol_malformed_inputs_bench_error(kwargs):
    with pytest.raises(BenchError):
        default_protocol(**kwargs)


@pytest.mark.parametrize(
    "payload",
    [
        [],
        123,
        "cell",
        {
            "cell_id": "x",
            "arm_id": ["M3"],
            "capacity_name": "stress_075",
            "capacity_factor": 0.75,
            "seed": 1,
            "is_primary_cell": True,
        },
        {
            "cell_id": "x",
            "arm_id": "M3",
            "capacity_name": ["stress_075"],
            "capacity_factor": 0.75,
            "seed": 1,
            "is_primary_cell": True,
        },
    ],
)
def test_run_cell_from_dict_malformed_bench_error(payload):
    with pytest.raises(BenchError):
        RunCell.from_dict(payload)


def test_load_plan_malformed_containers_bench_error(tmp_path):
    plan_path = tmp_path / "plan.json"
    write_plan(default_protocol(seeds=(1,)), plan_path)
    payload = json.loads(plan_path.read_text(encoding="utf-8"))
    for field_name, bad in (
        ("cells", {}),
        ("cells", "cells"),
        ("cell_count", True),
        ("cell_count", "6"),
        ("protocol", []),
        ("protocol_hash", 123),
    ):
        edited = copy.deepcopy(payload)
        edited[field_name] = bad
        edited_path = tmp_path / f"edited-{field_name}-{type(bad).__name__}.json"
        edited_path.write_text(json.dumps(edited), encoding="utf-8")
        with pytest.raises(BenchError):
            load_plan(edited_path)


def test_write_plan_and_plan_matrix_wrong_type_bench_error(tmp_path):
    with pytest.raises(BenchError):
        write_plan({"protocol": {}}, tmp_path / "plan.json")
    with pytest.raises(BenchError):
        plan_matrix({"arm_ids": []})
    bad = dataclasses.replace(default_protocol(seeds=(1,)), arm_ids="M0M2M3")
    with pytest.raises(BenchError):
        plan_matrix(bad)
