"""Protocol validation and deterministic plan generation."""

from __future__ import annotations

import pytest

from moe_bench.bench.protocol import (
    ARM_SPECS,
    MATCHED_ARM,
    PRIMARY_ARM,
    default_protocol,
    load_plan,
    plan_matrix,
    protocol_hash_of,
    write_plan,
)
from moe_bench.data.errors import BenchError


def test_default_matrix_expands_to_ungated_cells():
    # The default lineup is the ungated arms only (M0, M2, M3): gated arms
    # cannot enter a plan until their method-admission gate is recorded
    # (comparison design section 3), so the 9-arm / 180-cell matrix is
    # available only via explicit gated_arms once gates pass.
    protocol = default_protocol()
    cells = plan_matrix(protocol)
    assert len(ARM_SPECS) == 9
    assert protocol.arm_ids == ("M0", "M2", "M3")
    assert len(protocol.capacity_names) == 4
    assert len(protocol.seeds) == 5
    assert len(cells) == 3 * 4 * 5
    assert len({cell.cell_id for cell in cells}) == len(cells)
    # The primary contrast cells are M2/M3 at the 0.75 stress factor.
    primary = [cell for cell in cells if cell.is_primary_cell]
    assert {cell.arm_id for cell in primary} == {MATCHED_ARM, PRIMARY_ARM}
    assert all(cell.capacity_factor == 0.75 for cell in primary)
    assert len(primary) == 2 * 5


def test_matrix_is_deterministic_and_content_addressed():
    protocol = default_protocol()
    first = plan_matrix(protocol)
    second = plan_matrix(protocol)
    assert first == second
    assert protocol_hash_of(protocol) == protocol_hash_of(
        default_protocol(seeds=protocol.seeds)
    )
    other = plan_matrix(default_protocol(seeds=(1, 2)))
    assert {cell.cell_id for cell in other}.isdisjoint(
        {cell.cell_id for cell in first}
    )


def test_matched_pair_params_must_be_identical():
    import dataclasses

    # M0 must be present: it is a required arm, so a matched-pair-only
    # protocol cannot validate. The identical-params check is unaffected.
    protocol = default_protocol(
        seeds=(1,), arm_ids=("M0", MATCHED_ARM, PRIMARY_ARM)
    )
    mutated = dataclasses.replace(
        protocol,
        arm_params={
            **protocol.arm_params,
            PRIMARY_ARM: {**protocol.arm_params[PRIMARY_ARM], "bias_update_rate": 0.5},
        },
    )
    with pytest.raises(BenchError, match="identical"):
        mutated.validate()


def test_required_arms_enforced():
    with pytest.raises(BenchError, match="required"):
        default_protocol(seeds=(1,), arm_ids=("M0", "M1", "M4"))


def test_gated_arm_requires_its_gate():
    with pytest.raises(BenchError, match="method-admission gate"):
        default_protocol(seeds=(1,), arm_ids=("M0", "M2", "M3", "M4"))
    protocol = default_protocol(
        seeds=(1,),
        arm_ids=("M0", "M2", "M3", "M4"),
        gated_arms=("M4",),
    )
    protocol.validate()
    assert protocol.arm_params["M4"]["gate_passed"] is True


def test_capacity_conditions_require_the_no_drop_control():
    with pytest.raises(BenchError, match="negative control"):
        default_protocol(seeds=(1,), capacity_names=("stress_075",))


def test_plan_roundtrip_and_tamper_detection(tmp_path):
    protocol = default_protocol(seeds=(1, 2), arm_ids=("M0", "M2", "M3"))
    plan_path = tmp_path / "plan.json"
    plan = write_plan(protocol, plan_path)
    assert plan["cell_count"] == 3 * 2 * 4  # 3 arms, 2 seeds, 4 capacities
    assert plan["complete"] is False  # budget/manifest unfrozen by default
    loaded = load_plan(plan_path)
    assert loaded["protocol_hash"] == plan["protocol_hash"]

    with pytest.raises(BenchError, match="immutable"):
        write_plan(protocol, plan_path)

    # Tampering with the cells breaks the deterministic re-expansion check.
    import json

    payload = json.loads(plan_path.read_text(encoding="utf-8"))
    payload["cells"][0]["seed"] = 999
    plan_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(BenchError, match="re-expansion"):
        load_plan(plan_path)


def test_protocol_hash_binding_in_plan(tmp_path):
    protocol = default_protocol(seeds=(1,), arm_ids=("M0", "M2", "M3"))
    plan_path = tmp_path / "plan.json"
    plan = write_plan(protocol, plan_path)
    import json

    payload = json.loads(plan_path.read_text(encoding="utf-8"))
    payload["protocol"]["token_budget"] = 123
    plan_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(BenchError, match="protocol hash"):
        load_plan(plan_path)


def test_complete_protocol_flag():
    import dataclasses

    incomplete = default_protocol(seeds=(1,))
    assert incomplete.complete is False
    complete = dataclasses.replace(
        incomplete,
        token_budget=1000,
        data_manifest_sha256="a" * 64,
        seed_provenance="power-calculated",
    )
    complete.validate()
    assert complete.complete is True


def test_malformed_payloads_fail_with_typed_errors():
    from moe_bench.bench.protocol import ExperimentProtocol, RunCell

    with pytest.raises(BenchError, match="model"):
        ExperimentProtocol.from_dict(
            {**default_protocol(seeds=(1,)).to_dict(), "model": {"experts": 8}}
        )
    with pytest.raises(BenchError, match="malformed"):
        RunCell.from_dict({"cell_id": "x"})


def test_m4_and_m6_contract_validation_and_hash_sensitivity():
    import dataclasses

    m4_base = default_protocol(
        seeds=(1,),
        arm_ids=("M0", "M2", "M3", "M4"),
        gated_arms=("M4",),
    )
    assert m4_base.arm_params["M4"]["histogram_bins"] == 1000
    m4_other_bins = dataclasses.replace(
        m4_base,
        arm_params={
            **m4_base.arm_params,
            "M4": {**m4_base.arm_params["M4"], "histogram_bins": 500},
        },
    )
    m4_other_bins.validate()
    assert protocol_hash_of(m4_base) != protocol_hash_of(m4_other_bins)

    for bad_m4 in (
        {**m4_base.arm_params["M4"], "score_space": "softmax"},
        {**m4_base.arm_params["M4"], "histogram_bins": 0},
        {**m4_base.arm_params["M4"], "histogram_bins": True},
    ):
        bad = dataclasses.replace(
            m4_base, arm_params={**m4_base.arm_params, "M4": bad_m4}
        )
        with pytest.raises(BenchError, match="M4 gate"):
            bad.validate()

    # M6 defaults have None gains so gated_arms=("M6",) must fail until gains are frozen.
    with pytest.raises(BenchError, match="M6-R gate requires frozen numeric"):
        default_protocol(
            seeds=(1,),
            arm_ids=("M0", "M2", "M3", "M6"),
            gated_arms=("M6",),
        )

    m6_base = default_protocol(
        seeds=(1,),
        arm_ids=("M0", "M2", "M3"),
    )
    m6_params_valid = {
        **m6_base.arm_params,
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
    }
    m6_proto = dataclasses.replace(
        m6_base,
        arm_ids=("M0", "M2", "M3", "M6"),
        arm_params=m6_params_valid,
    )
    m6_proto.validate()
    m6_diff_gain = dataclasses.replace(
        m6_proto,
        arm_params={
            **m6_params_valid,
            "M6": {**m6_params_valid["M6"], "integral_gain": 0.01},
        },
    )
    m6_diff_gain.validate()
    assert protocol_hash_of(m6_proto) != protocol_hash_of(m6_diff_gain)

    for bad_m6 in (
        {**m6_params_valid["M6"], "input_signal": "admitted"},
        {**m6_params_valid["M6"], "integral_gain": True},
        {**m6_params_valid["M6"], "integral_gain": -0.1},
        {**m6_params_valid["M6"], "integral_gain": 0.0, "derivative_gain": 0.0},
    ):
        bad = dataclasses.replace(
            m6_proto, arm_params={**m6_params_valid, "M6": bad_m6}
        )
        with pytest.raises(BenchError, match="M6-R"):
            bad.validate()
