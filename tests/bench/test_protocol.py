"""Protocol validation and deterministic plan generation."""

from __future__ import annotations

import pytest

from moe_bench.bench.protocol import (
    ARM_SPECS,
    CONFIRMATORY_SEEDS,
    DEV_SEED,
    MATCHED_ARM,
    PRIMARY_ARM,
    SEED_PAIRING_STATEMENT,
    default_protocol,
    load_plan,
    m4_pending_gate_evidence,
    plan_matrix,
    protocol_hash_of,
    write_plan,
)
from moe_bench.data.errors import BenchError


def _passed_gate_evidence(arm="M4"):
    """Fixture simulating reviewed, passed GPU-smoke evidence."""
    evidence = m4_pending_gate_evidence()
    evidence["status"] = "passed"
    for entry in evidence["gpu_smoke_checklist"]:
        entry["status"] = "passed"
        entry["evidence_ref"] = f"runs/{arm}-dev999-{entry['capacity_name']}"
    return evidence


def _passed_m4_evidence():
    return _passed_gate_evidence("M4")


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
    # Step 2 seed freeze: single source, old 17-21 set retired.
    assert protocol.seeds == CONFIRMATORY_SEEDS == (17, 23, 42, 101, 202)
    assert protocol.plan_kind == "confirmatory"
    assert protocol.seed_pairing == SEED_PAIRING_STATEMENT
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
    # The rate is equality-frozen (0.001) as well as identical across
    # the pair; either check refusing is the contract.
    with pytest.raises(BenchError, match="bias_update_rate is frozen|identical"):
        mutated.validate()


def test_required_arms_enforced():
    with pytest.raises(BenchError, match="required"):
        default_protocol(seeds=(1,), arm_ids=("M0", "M1", "M4"))


def test_gated_arm_requires_its_gate():
    # Locked design: gated arm sits in confirmatory plan with pending
    # evidence. This subset plan (seed 1) is incomplete on seeds alone;
    # pending evidence itself blocks neither completeness nor launch
    # (locked-plan dry-runs in test_locked_plan.py).
    pending = default_protocol(seeds=(1,), arm_ids=("M0", "M2", "M3", "M4"))
    assert pending.arm_params["M4"]["gate_evidence"]["status"] == "pending"
    assert pending.complete is False
    # Recording the gate on pending evidence is a fake pass: refused.
    with pytest.raises(BenchError, match="still pending"):
        default_protocol(
            seeds=(1,),
            arm_ids=("M0", "M2", "M3", "M4"),
            gated_arms=("M4",),
        )
    protocol = default_protocol(
        seeds=(1,),
        arm_ids=("M0", "M2", "M3", "M4"),
        gated_arms=("M4",),
        gate_evidence={"M4": _passed_m4_evidence()},
    )
    protocol.validate()
    assert protocol.arm_params["M4"]["gate_passed"] is True
    # A dev plan may carry the gated arm before its gate passes (that is
    # how the gate smoke runs), and is never complete.
    dev = default_protocol(plan_kind="dev", arm_ids=("M0", "M2", "M3", "M4"))
    assert dev.seeds == (DEV_SEED,)
    assert dev.arm_params["M4"]["gate_evidence"]["status"] == "pending"
    assert dev.complete is False


def test_capacity_conditions_require_the_no_drop_control():
    with pytest.raises(BenchError, match="negative control"):
        default_protocol(seeds=(1,), capacity_names=("stress_075",))


def test_plan_roundtrip_and_tamper_detection(tmp_path):
    protocol = default_protocol(seeds=(1, 2), arm_ids=("M0", "M2", "M3"))
    plan_path = tmp_path / "plan.json"
    plan = write_plan(protocol, plan_path)
    assert plan["cell_count"] == 3 * 2 * 4  # 3 arms, 2 seeds, 4 capacities
    # Completeness is validator output, never stored in the plan file.
    assert "complete" not in plan
    import json as _json

    assert "complete" not in _json.loads(plan_path.read_text(encoding="utf-8"))
    loaded = load_plan(plan_path)
    # load_plan attaches the derived verdict in memory only.
    assert loaded["complete"] is False  # budget/manifest unfrozen by default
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


def test_stored_complete_claim_never_trusted(tmp_path):
    """Legacy files may carry complete; forged claims are rejected."""
    import json

    protocol = default_protocol(seeds=(1, 2), arm_ids=("M0", "M2", "M3"))
    assert protocol.complete is False
    plan_path = tmp_path / "plan.json"
    write_plan(protocol, plan_path)
    payload = json.loads(plan_path.read_text(encoding="utf-8"))
    assert "complete" not in payload

    # Legacy file with the correct derived value still loads.
    payload["complete"] = False
    plan_path.write_text(json.dumps(payload), encoding="utf-8")
    assert load_plan(plan_path)["complete"] is False

    # Forged complete=true is rejected, never trusted.
    payload["complete"] = True
    plan_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(BenchError, match="completeness cannot be asserted"):
        load_plan(plan_path)


def test_protocol_hash_binding_in_plan(tmp_path):
    protocol = default_protocol(seeds=(1,), arm_ids=("M0", "M2", "M3"))
    plan_path = tmp_path / "plan.json"
    write_plan(protocol, plan_path)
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
    # Subset plan with every frozen value present: still never complete
    # (seeds/capacities are not the exact confirmatory freeze).
    subset = dataclasses.replace(
        incomplete,
        token_budget=4096,
        data_manifest_sha256="a" * 64,
        seed_provenance="power-calculated",
    )
    subset.validate()
    assert subset.complete is False
    # Exact confirmatory freeze: frozen seeds, all four capacities.
    complete = default_protocol(
        token_budget=4096,
        data_manifest_sha256="a" * 64,
        seed_provenance="power-calculated",
    )
    complete.validate()
    assert complete.seeds == CONFIRMATORY_SEEDS
    assert len(complete.capacity_names) == 4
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
        gate_evidence={"M4": _passed_m4_evidence()},
    )
    assert m4_base.arm_params["M4"]["histogram_bins"] == 1000
    assert m4_base.arm_params["M4"]["bias_space"] == (
        "sigmoid_score_plus_bias_selection_only"
    )
    # Histogram bins are equality-frozen now (Step 3), not just positive.
    m4_other_bins = dataclasses.replace(
        m4_base,
        arm_params={
            **m4_base.arm_params,
            "M4": {**m4_base.arm_params["M4"], "histogram_bins": 500},
        },
    )
    with pytest.raises(BenchError, match="M4 gate"):
        m4_other_bins.validate()
    assert protocol_hash_of(m4_base) != protocol_hash_of(m4_other_bins)

    for bad_m4 in (
        {**m4_base.arm_params["M4"], "score_space": "softmax"},
        {**m4_base.arm_params["M4"], "bias_space": "logit_plus_bias"},
        {**m4_base.arm_params["M4"], "histogram_scope": "per_microbatch"},
        {**m4_base.arm_params["M4"], "histogram_bins": 0},
        {**m4_base.arm_params["M4"], "histogram_bins": True},
    ):
        bad = dataclasses.replace(
            m4_base, arm_params={**m4_base.arm_params, "M4": bad_m4}
        )
        with pytest.raises(BenchError, match="score_space|M4 gate"):
            bad.validate()

    # M6 gains are frozen in the protocol (Ki=Kd=0.006, sigmoid space),
    # so the gated arm validates with its recorded gate.
    m6_proto = default_protocol(
        seeds=(1,),
        arm_ids=("M0", "M2", "M3", "M6"),
        gated_arms=("M6",),
        gate_evidence={"M6": _passed_gate_evidence("M6")},
    )
    assert m6_proto.arm_params["M6"]["integral_gain"] == 0.006
    assert m6_proto.arm_params["M6"]["derivative_gain"] == 0.006
    assert m6_proto.arm_params["M6"]["input_signal"] == "requested"
    assert m6_proto.arm_params["M6"]["score_space"] == "sigmoid"
    m6_params_valid = m6_proto.arm_params
    m6_diff_gain = dataclasses.replace(
        m6_proto,
        arm_params={
            **m6_params_valid,
            "M6": {**m6_params_valid["M6"], "integral_gain": 0.01},
        },
    )
    with pytest.raises(BenchError, match="M6-R"):
        m6_diff_gain.validate()
    assert protocol_hash_of(m6_proto) != protocol_hash_of(m6_diff_gain)

    for bad_m6 in (
        {**m6_params_valid["M6"], "input_signal": "admitted"},
        {**m6_params_valid["M6"], "score_space": "softmax"},
        {**m6_params_valid["M6"], "integral_gain": True},
        {**m6_params_valid["M6"], "integral_gain": None},
        {**m6_params_valid["M6"], "derivative_gain": 0.0},
        {**m6_params_valid["M6"], "previous_error_init": "ones"},
    ):
        bad = dataclasses.replace(
            m6_proto, arm_params={**m6_params_valid, "M6": bad_m6}
        )
        with pytest.raises(BenchError, match="score_space|M6-R"):
            bad.validate()


def test_seed_design_confirmatory_rejects_dev_seed_and_dev_is_explicit():
    with pytest.raises(BenchError, match="reserved for development"):
        default_protocol(seeds=(17, DEV_SEED))
    with pytest.raises(BenchError, match="dev seed only"):
        default_protocol(plan_kind="dev", seeds=(17,))
    with pytest.raises(BenchError, match="plan_kind"):
        default_protocol(plan_kind="exploratory")
    dev = default_protocol(plan_kind="dev")
    assert dev.seeds == (DEV_SEED,)
    # Even with every other frozen value present, dev is never complete.
    import dataclasses

    dev_frozen = dataclasses.replace(
        dev,
        token_budget=4096,
        data_manifest_sha256="a" * 64,
        seed_provenance="power-calculated",
    )
    dev_frozen.validate()
    assert dev_frozen.complete is False


def test_score_space_and_m1_contract_equality_frozen_every_arm():
    import dataclasses

    base = default_protocol(seeds=(1,))
    for arm_id in base.arm_ids:
        bad = dataclasses.replace(
            base,
            arm_params={
                **base.arm_params,
                arm_id: {**base.arm_params[arm_id], "score_space": "softmax"},
            },
        )
        with pytest.raises(BenchError, match="score_space is frozen"):
            bad.validate()
    # M0 measurement-only bias mode is frozen.
    bad_m0 = dataclasses.replace(
        base,
        arm_params={
            **base.arm_params,
            "M0": {**base.arm_params["M0"], "expert_bias_mode": "off"},
        },
    )
    with pytest.raises(BenchError, match="expert_bias_mode is frozen"):
        bad_m0.validate()

    m1 = default_protocol(plan_kind="dev", arm_ids=("M0", "M1", "M2", "M3"))
    assert m1.arm_params["M1"]["aux_loss_coeff"] == 0.01
    assert m1.arm_params["M1"]["aux_loss_scope"] == "per_microbatch_forward"
    for key, value in (
        ("aux_loss_coeff", None),
        ("aux_loss_coeff", 0.001),
        ("aux_loss_scope", "global_batch"),
        ("load_balancing_type", "none"),
    ):
        bad = dataclasses.replace(
            m1,
            arm_params={
                **m1.arm_params,
                "M1": {**m1.arm_params["M1"], key: value},
            },
        )
        with pytest.raises(BenchError, match="M1 gate"):
            bad.validate()


def test_m4_gate_evidence_never_fakes_a_pass():
    import copy
    import dataclasses

    dev = default_protocol(plan_kind="dev", arm_ids=("M0", "M2", "M3", "M4"))
    evidence = dev.arm_params["M4"]["gate_evidence"]
    assert evidence["status"] == "pending"
    checklist = evidence["gpu_smoke_checklist"]
    assert [(e["seed"], e["capacity_factor"]) for e in checklist] == [
        (DEV_SEED, 0.75),
        (DEV_SEED, None),
        (DEV_SEED, 1.0),
        (DEV_SEED, 1.25),
    ]
    assert all(e["status"] == "pending" for e in checklist)

    def with_evidence(mutated, gate_passed=False):
        params = {
            **dev.arm_params,
            "M4": {
                **dev.arm_params["M4"],
                "gate_evidence": mutated,
                "gate_passed": gate_passed,
            },
        }
        return dataclasses.replace(dev, arm_params=params)

    # Claimed passed with pending entries.
    claimed = copy.deepcopy(evidence)
    claimed["status"] = "passed"
    with pytest.raises(BenchError, match="never a pass"):
        with_evidence(claimed).validate()
    # Passed entry without an evidence reference.
    no_ref = copy.deepcopy(evidence)
    no_ref["gpu_smoke_checklist"][0]["status"] = "passed"
    with pytest.raises(BenchError, match="evidence_ref"):
        with_evidence(no_ref).validate()
    # Smoke on a confirmatory seed instead of the reserved dev seed.
    wrong_seed = copy.deepcopy(evidence)
    wrong_seed["gpu_smoke_checklist"][0]["seed"] = 17
    with pytest.raises(BenchError, match="reserved dev seed"):
        with_evidence(wrong_seed).validate()
    # Missing capacity entry.
    short = copy.deepcopy(evidence)
    short["gpu_smoke_checklist"] = short["gpu_smoke_checklist"][:3]
    with pytest.raises(BenchError, match="incomplete"):
        with_evidence(short).validate()
    # Fully passed evidence but gate not recorded: inconsistent.
    with pytest.raises(BenchError, match="record the gate"):
        with_evidence(_passed_m4_evidence()).validate()


def test_legacy_plan_migration_never_manufactures_compliance(tmp_path):
    import copy
    import json

    from moe_bench.bench.protocol import ExperimentProtocol
    from moe_bench.data import hashing, jsonlio

    # Legacy payload missing contract fields (score_space stripped,
    # M1 coeff / M6 gains None placeholders): migration must NOT fill
    # frozen values for gated arms or score_space/expert_bias_mode.
    # Validation fails explicitly instead of manufacturing compliance.
    legacy = default_protocol(
        plan_kind="dev", arm_ids=("M0", "M1", "M2", "M3", "M6")
    ).to_dict()
    legacy = copy.deepcopy(legacy)
    del legacy["plan_kind"]
    del legacy["seed_pairing"]
    for params in legacy["arm_params"].values():
        params.pop("score_space", None)
    legacy["arm_params"]["M1"]["aux_loss_coeff"] = None
    legacy["arm_params"]["M6"]["integral_gain"] = None
    migrated = ExperimentProtocol.from_dict(legacy)
    # Plan-kind marking still migrates (seed 999 -> explicitly dev)...
    assert migrated.plan_kind == "dev"
    assert migrated.seed_pairing == SEED_PAIRING_STATEMENT
    # ...but no contract field was filled in.
    assert "score_space" not in migrated.arm_params["M0"]
    assert migrated.arm_params["M1"]["aux_loss_coeff"] is None
    assert migrated.arm_params["M6"]["integral_gain"] is None
    with pytest.raises(BenchError, match="score_space is frozen"):
        migrated.validate()

    # Gated legacy arm with score_space present but gate evidence /
    # coeff absent: still explicit failure, never a filled pass.
    legacy_gated = default_protocol(
        plan_kind="dev", arm_ids=("M0", "M1", "M2", "M3")
    ).to_dict()
    legacy_gated = copy.deepcopy(legacy_gated)
    del legacy_gated["plan_kind"]
    del legacy_gated["arm_params"]["M1"]["gate_evidence"]
    legacy_gated["arm_params"]["M1"]["aux_loss_coeff"] = None
    migrated_gated = ExperimentProtocol.from_dict(legacy_gated)
    with pytest.raises(BenchError, match="gate_evidence|M1 gate"):
        migrated_gated.validate()

    # A legacy payload that DOES carry every contract field migrates
    # its markings and validates (outcome hierarchy / plan kind only).
    legacy_conf = default_protocol(seeds=(17,)).to_dict()
    legacy_conf = copy.deepcopy(legacy_conf)
    del legacy_conf["plan_kind"]
    del legacy_conf["seed_pairing"]
    migrated_conf = ExperimentProtocol.from_dict(legacy_conf)
    assert migrated_conf.plan_kind == "confirmatory"
    migrated_conf.validate()

    # A legacy plan FILE missing contract fields fails load explicitly,
    # even with a correct hash over the legacy payload.
    protocol = default_protocol(seeds=(17, 23))
    plan_path = tmp_path / "legacy-plan.json"
    write_plan(protocol, plan_path)
    payload = json.loads(plan_path.read_text(encoding="utf-8"))
    del payload["plan_kind"]
    del payload["protocol"]["plan_kind"]
    del payload["protocol"]["seed_pairing"]
    for params in payload["protocol"]["arm_params"].values():
        params.pop("score_space", None)
        params.pop("expert_bias_mode", None)
    payload["protocol_hash"] = hashing.sha256_text(
        jsonlio.dumps_json_canonical(payload["protocol"])
    )
    legacy_protocol = ExperimentProtocol.from_dict(payload["protocol"])
    payload["cells"] = [
        cell.to_dict()
        for cell in plan_matrix(
            legacy_protocol, protocol_hash=payload["protocol_hash"]
        )
    ]
    plan_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(BenchError, match="score_space is frozen"):
        load_plan(plan_path)


def test_bare_gate_passed_refused_for_every_gated_arm():
    # HIGH: no gated arm (M1/M5/M6/M7/M8 included) may self-declare.
    for arm in ("M1", "M4", "M5", "M6", "M7", "M8"):
        with pytest.raises(BenchError, match="still pending|gate_evidence"):
            default_protocol(
                seeds=(1,),
                arm_ids=("M0", "M2", "M3", arm),
                gated_arms=(arm,),
            )
        # With distinct-ref passed evidence the same arm validates.
        protocol = default_protocol(
            seeds=(1,),
            arm_ids=("M0", "M2", "M3", arm),
            gated_arms=(arm,),
            gate_evidence={arm: _passed_gate_evidence(arm)},
        )
        assert protocol.arm_params[arm]["gate_passed"] is True


def test_gate_evidence_refs_must_be_distinct_and_capacity_strict_typed():
    import copy
    import dataclasses

    base = default_protocol(
        seeds=(1,),
        arm_ids=("M0", "M2", "M3", "M4"),
        gated_arms=("M4",),
        gate_evidence={"M4": _passed_m4_evidence()},
    )

    def with_evidence(mutated):
        return dataclasses.replace(
            base,
            arm_params={
                **base.arm_params,
                "M4": {**base.arm_params["M4"], "gate_evidence": mutated},
            },
        )

    # Duplicated evidence_ref across capacities: one run cannot
    # evidence four separate smoke conditions.
    duplicated = copy.deepcopy(base.arm_params["M4"]["gate_evidence"])
    for entry in duplicated["gpu_smoke_checklist"]:
        entry["evidence_ref"] = "runs/same-ref"
    with pytest.raises(BenchError, match="distinct"):
        with_evidence(duplicated).validate()
    # Strict capacity_factor type: int 1 / bool True are not float 1.0.
    for bad_factor in (1, True, "1.0"):
        mutated = copy.deepcopy(base.arm_params["M4"]["gate_evidence"])
        for entry in mutated["gpu_smoke_checklist"]:
            if entry["capacity_name"] == "nominal_100":
                entry["capacity_factor"] = bad_factor
        with pytest.raises(BenchError, match="capacity_factor"):
            with_evidence(mutated).validate()
    # Evidence deleted entirely but gate_passed kept: bare declaration.
    stripped = dataclasses.replace(
        base,
        arm_params={
            **base.arm_params,
            "M4": {
                k: v
                for k, v in base.arm_params["M4"].items()
                if k != "gate_evidence"
            },
        },
    )
    with pytest.raises(BenchError, match="bare gate_passed"):
        stripped.validate()


def test_confirmatory_freeze_complete_requires_exact_design():
    import dataclasses

    frozen = dict(
        token_budget=4096,
        data_manifest_sha256="a" * 64,
        seed_provenance="power-calculated",
    )
    assert default_protocol(**frozen).complete is True
    # Each deviation alone makes it incomplete (subset plans may exist,
    # never complete).
    variants = [
        default_protocol(seeds=(17, 23, 42, 101), **frozen),
        default_protocol(seeds=(17, 23, 42, 101, 203), **frozen),
        default_protocol(
            capacity_names=("disabled", "slack_125", "nominal_100"), **frozen
        ),
        default_protocol(
            capacity_names=("disabled", "nominal_100", "stress_075"), **frozen
        ),
        default_protocol(token_budget=None, data_manifest_sha256="a" * 64,
                         seed_provenance="power-calculated"),
        default_protocol(token_budget=4096, data_manifest_sha256=None,
                         seed_provenance="power-calculated"),
        default_protocol(token_budget=4096, data_manifest_sha256="a" * 64,
                         seed_provenance="dev-default"),
    ]
    for variant in variants:
        variant.validate()
        assert variant.complete is False
    # Manifest digest format and token budget type are validated, not
    # merely non-null.
    for bad_sha in ("a" * 63, "A" * 64, "g" * 64, 123):
        bad = dataclasses.replace(
            default_protocol(**frozen), data_manifest_sha256=bad_sha
        )
        with pytest.raises(BenchError, match="sha256"):
            bad.validate()
        assert bad.complete is False
    for bad_budget in (0, -5, True, 1000.0, "1000"):
        bad = dataclasses.replace(
            default_protocol(**frozen), token_budget=bad_budget
        )
        with pytest.raises(BenchError, match="token_budget"):
            bad.validate()
        assert bad.complete is False
    # M2/M3 bias contract equality-frozen in every plan kind.
    for arm in ("M2", "M3"):
        for key, value in (
            ("bias_update_rate", 0.002),
            ("bias_update_rate", 1),
            ("bias_init", "ones"),
            ("bias_init", None),
        ):
            base = default_protocol()
            bad = dataclasses.replace(
                base,
                arm_params={
                    **base.arm_params,
                    arm: {**base.arm_params[arm], key: value},
                },
            )
            with pytest.raises(BenchError, match="frozen"):
                bad.validate()


def test_unknown_arm_param_keys_rejected():
    import dataclasses

    base = default_protocol(plan_kind="dev", arm_ids=("M0", "M2", "M3", "M6"))
    for arm, key in (("M0", "surprise"), ("M6", "learning_rate"),
                     ("M2", "gate_passed"), ("M3", "gate_evidence")):
        bad = dataclasses.replace(
            base,
            arm_params={
                **base.arm_params,
                arm: {**base.arm_params[arm], key: True},
            },
        )
        with pytest.raises(BenchError, match="unknown parameter keys"):
            bad.validate()


def test_run_cell_capacity_factor_strict_type():
    from moe_bench.bench.protocol import RunCell

    cell = {
        "cell_id": "x",
        "arm_id": "M3",
        "capacity_name": "nominal_100",
        "capacity_factor": 1.0,
        "seed": 17,
        "is_primary_cell": False,
    }
    assert RunCell.from_dict(cell).capacity_factor == 1.0
    for bad_factor in (1, True, "1.0", None):
        with pytest.raises(BenchError, match="capacity_factor"):
            RunCell.from_dict({**cell, "capacity_factor": bad_factor})


def test_gate_evidence_refs_distinct_across_arms():
    evidence = _passed_gate_evidence("M4")
    with pytest.raises(BenchError, match="duplicated across arms"):
        default_protocol(
            seeds=(1,),
            arm_ids=("M0", "M2", "M3", "M4", "M6"),
            gated_arms=("M4", "M6"),
            gate_evidence={"M4": evidence, "M6": evidence},
        )
