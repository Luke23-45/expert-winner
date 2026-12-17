"""Typed experiment protocol and deterministic plan generation.

This is the single source of truth for the confirmatory candidate matrix
(experiment comparison design, sections 3-4): nine scientific arms (M0-M8),
four capacity conditions (no-drop negative control, 1.25 slack, 1.0
nominal, 0.75 theorem-aligned stress), and the independent-seed set. The
plan generator expands the matrix deterministically into run cells whose
identities are content-addressed, writes a reviewable ``plan.json``, and
refuses to produce a plan that violates the design invariants:

* the causal signal pair (M2 admitted, M3 requested) and the M0 control
  must be present;
* M2 and M3 must carry IDENTICAL parameters — the intervention is only the
  count signal (section 3, "Same rate and selection rule for both arms");
* every candidate method (M1, M4-M8) is gated: it cannot enter a plan until
  its method-admission gate is recorded as passed (section 3 gates);
* duplicate cell identities and empty seed sets fail closed.

The plan is generated before any run and is the only thing the launcher and
analyzer consume; they never rebuild the matrix themselves.
"""

from __future__ import annotations

import dataclasses
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from moe_bench import __version__
from moe_bench.data import hashing, jsonlio
from moe_bench.data.errors import BenchError
from moe_bench.data.manifest import utc_now_iso

logger = logging.getLogger(__name__)

PROTOCOL_NAME = "moe-feedback-bench-v1"

PRIMARY_ARM = "M3"  # requested-count signed bias (proposed treatment)
MATCHED_ARM = "M2"  # admitted-count signed bias (matched causal control)
CONTROL_ARM = "M0"  # no balancing
PRIMARY_CAPACITY = 0.75  # theorem-aligned scarcity stress (section 4)
REQUIRED_ARMS = (CONTROL_ARM, MATCHED_ARM, PRIMARY_ARM)


@dataclass(frozen=True)
class ArmSpec:
    """One scientific arm of the comparison (comparison design, section 3)."""

    id: str
    name: str
    role: str  # "control" | "matched_signal" | "baseline" | "candidate"
    input_signal: str  # what the controller observes: "none" | "requested" |
    #                     "admitted" | "aux_loss" | "score_margin" | ...
    requires_gate: bool  # method-admission gate must pass before planning
    default_params: Mapping[str, Any] = field(default_factory=dict)


ARM_SPECS: tuple[ArmSpec, ...] = (
    ArmSpec("M0", "no_balancing", "control", "none", False),
    ArmSpec("M1", "switch_stmoe_aux_loss", "baseline", "aux_loss", True,
            {"aux_loss_coeff": None}),
    ArmSpec(MATCHED_ARM, "admitted_count_signed_bias", "matched_signal", "admitted", False,
            {"bias_update_rate": 0.001, "bias_init": "zero"}),
    ArmSpec(PRIMARY_ARM, "requested_count_signed_bias", "matched_signal", "requested", False,
            {"bias_update_rate": 0.001, "bias_init": "zero"}),
    ArmSpec(
        "M4",
        "kimi_quantile_balancing",
        "candidate",
        "score_margin",
        True,
        {
            "implementation": "kimi_k3_global_histogram",
            "algorithm_version": "kimi_k3_report_v2",
            "score_space": "sigmoid",
            "aggregation_scope": "global_batch",
            "reduction_group": "pinned_tp_dp_cp",
            "cutoff": "top_k_plus_one_biased_score",
            "tie_policy": "pinned_torch_topk",
            "quantile_estimator": "pooled_histogram_linear_within_bin",
            "rank_convention": "first_bin_cdf_at_least_ceil_target",
            "padding_mask": "excluded_from_histogram",
            "bias_centering": "zero_mean",
            "update_interval": "global_training_step",
            "histogram_bins": 1000,
            "bias_init": "zero",
        },
    ),
    ArmSpec("M5", "exact_quantile_balancing", "candidate", "score_margin", True, {}),
    ArmSpec(
        "M6",
        "id_balancing",
        "candidate",
        "integral_derivative",
        True,
        {
            "algorithm_version": "id_balancing_v2",
            "input_signal": "requested",
            "aggregation_scope": "global_training_step",
            "reduction_group": "pinned_tp_dp_cp",
            "error_definition": "(mean_count_minus_count)_over_mean_count",
            "derivative_gate": "previous_error_times_delta_positive",
            "bias_centering": "zero_mean",
            "empty_batch": "preserve_state",
            "update_interval": "global_training_step",
            "integral_gain": None,
            "derivative_gain": None,
            "bias_init": "zero",
            "previous_error_init": "zero",
        },
    ),
    ArmSpec("M7", "phi_balancing", "candidate", "population_load", True, {}),
    ArmSpec("M8", "load_error_injection", "candidate", "score_gradient", True, {}),
)
ARM_BY_ID = {spec.id: spec for spec in ARM_SPECS}


@dataclass(frozen=True)
class CapacityCondition:
    """One capacity factor level (benchmark protocol section 5)."""

    name: str
    factor: float | None  # None = dropping disabled (negative control)
    role: str


CAPACITY_CONDITIONS: tuple[CapacityCondition, ...] = (
    CapacityCondition("disabled", None, "no_drop_negative_control"),
    CapacityCondition("slack_125", 1.25, "slack_operating_point"),
    CapacityCondition("nominal_100", 1.0, "nominal_operating_point"),
    CapacityCondition("stress_075", 0.75, "theorem_aligned_scarcity_stress"),
)
CAPACITY_BY_NAME = {condition.name: condition for condition in CAPACITY_CONDITIONS}


@dataclass(frozen=True)
class ModelConfig:
    """The controlled initial training model (benchmark protocol 4.1)."""

    experts: int = 8
    top_k: int = 2
    moe_layers: int = 12
    hidden_size: int = 768
    sequence_length: int = 2048


@dataclass(frozen=True)
class ExperimentProtocol:
    """The full frozen design; serialized into every plan and run manifest."""

    protocol_name: str
    model: ModelConfig
    arm_ids: tuple[str, ...]
    arm_params: dict[str, dict[str, Any]]
    capacity_names: tuple[str, ...]
    seeds: tuple[int, ...]
    seed_provenance: str  # "dev-default" until a power calculation freezes N
    token_budget: int | None
    data_manifest_sha256: str | None
    primary_outcome: str
    bootstrap_replicates: int
    bootstrap_seed: int

    def validate(self) -> None:
        if self.protocol_name != PROTOCOL_NAME:
            raise BenchError(f"protocol_name must be {PROTOCOL_NAME!r}.")
        if not (1 <= self.model.top_k <= self.model.experts):
            raise BenchError("model requires 1 <= top_k <= experts.")
        for required in REQUIRED_ARMS:
            if required not in self.arm_ids:
                raise BenchError(
                    f"arm {required} is required by the design (control, matched "
                    "admitted arm, requested treatment)."
                )
        if len(set(self.arm_ids)) != len(self.arm_ids):
            raise BenchError("duplicate arm ids in the protocol.")
        for arm_id in self.arm_ids:
            spec = ARM_BY_ID.get(arm_id)
            if spec is None:
                raise BenchError(f"unknown arm {arm_id!r}.")
            if spec.requires_gate:
                params = self.arm_params.get(arm_id, {})
                if not params.get("gate_passed", False):
                    raise BenchError(
                        f"arm {arm_id} ({spec.name}) has not passed its "
                        "method-admission gate; it cannot enter a plan "
                        "(comparison design section 3)."
                    )
                if arm_id == "M4":
                    expected = {
                        "implementation": "kimi_k3_global_histogram",
                        "algorithm_version": "kimi_k3_report_v2",
                        "score_space": "sigmoid",
                        "aggregation_scope": "global_batch",
                        "reduction_group": "pinned_tp_dp_cp",
                        "cutoff": "top_k_plus_one_biased_score",
                        "tie_policy": "pinned_torch_topk",
                        "quantile_estimator": "pooled_histogram_linear_within_bin",
                        "rank_convention": "first_bin_cdf_at_least_ceil_target",
                        "padding_mask": "excluded_from_histogram",
                        "bias_centering": "zero_mean",
                        "update_interval": "global_training_step",
                        "bias_init": "zero",
                    }
                    mismatched = {
                        key: (params.get(key), value)
                        for key, value in expected.items()
                        if params.get(key) != value
                    }
                    bins = params.get("histogram_bins")
                    if mismatched or type(bins) is not int or bins < 1:
                        raise BenchError(
                            "M4 gate requires the implemented Kimi QB contract "
                            f"and a positive histogram_bins value; mismatches={mismatched}, "
                            f"histogram_bins={bins!r}."
                        )
                if arm_id == "M6":
                    expected = {
                        "algorithm_version": "id_balancing_v2",
                        "input_signal": "requested",
                        "aggregation_scope": "global_training_step",
                        "reduction_group": "pinned_tp_dp_cp",
                        "error_definition": "(mean_count_minus_count)_over_mean_count",
                        "derivative_gate": "previous_error_times_delta_positive",
                        "bias_centering": "zero_mean",
                        "empty_batch": "preserve_state",
                        "update_interval": "global_training_step",
                        "bias_init": "zero",
                        "previous_error_init": "zero",
                    }
                    mismatched = {
                        key: (params.get(key), value)
                        for key, value in expected.items()
                        if params.get(key) != value
                    }
                    if mismatched:
                        raise BenchError(f"M6-R gate contract mismatch: {mismatched}.")
                    if params.get("input_signal") != "requested":
                        raise BenchError("M6 is selected as M6-R and must use requested counts.")
                    if params.get("bias_init") != "zero" or params.get("previous_error_init") != "zero":
                        raise BenchError("M6-R bias and previous-error state must initialize to zero.")
                    gains = (params.get("integral_gain"), params.get("derivative_gain"))
                    if any(type(gain) not in (int, float) for gain in gains):
                        raise BenchError("M6-R gate requires frozen numeric integral_gain and derivative_gain.")
                    if any(not math.isfinite(gain) or gain < 0 for gain in gains):
                        raise BenchError("M6-R gains must be finite and nonnegative.")
                    if sum(gains) == 0:
                        raise BenchError("At least one M6-R gain must be positive.")
        # The matched pair must share parameters exactly.
        if self.arm_params.get(MATCHED_ARM) != self.arm_params.get(PRIMARY_ARM):
            raise BenchError(
                f"{MATCHED_ARM} and {PRIMARY_ARM} parameters must be identical: "
                "the intervention is only the count signal."
            )
        unknown_params = set(self.arm_params) - set(self.arm_ids)
        if unknown_params:
            raise BenchError(f"parameters given for unknown arms: {sorted(unknown_params)}.")
        if not self.capacity_names:
            raise BenchError("at least one capacity condition is required.")
        unknown = [name for name in self.capacity_names if name not in CAPACITY_BY_NAME]
        if unknown:
            raise BenchError(f"unknown capacity conditions: {unknown}.")
        if len(set(self.capacity_names)) != len(self.capacity_names):
            raise BenchError("duplicate capacity conditions.")
        if "disabled" not in self.capacity_names:
            raise BenchError(
                "the no-drop negative control capacity ('disabled') is mandatory."
            )
        if not self.seeds:
            raise BenchError("at least one seed is required.")
        if len(set(self.seeds)) != len(self.seeds):
            raise BenchError("seeds must be unique.")
        if any(type(seed) is not int or seed < 0 for seed in self.seeds):
            raise BenchError("seeds must be nonnegative integers.")
        if self.seed_provenance not in ("dev-default", "power-calculated"):
            raise BenchError(
                "seed_provenance must be 'dev-default' or 'power-calculated'."
            )
        if self.token_budget is not None and self.token_budget < 1:
            raise BenchError("token_budget must be null or a positive integer.")
        if self.bootstrap_replicates < 1:
            raise BenchError("bootstrap_replicates must be positive.")

    @property
    def complete(self) -> bool:
        """A protocol is complete when no frozen-value placeholder remains
        (the same rule as the dataset manifest, protocol section 8)."""
        return (
            self.token_budget is not None
            and self.data_manifest_sha256 is not None
            and self.seed_provenance == "power-calculated"
        )

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, obj: Mapping[str, Any]) -> "ExperimentProtocol":
        return _protocol_from_dict(obj)


def _protocol_from_dict(obj: Mapping[str, Any]) -> ExperimentProtocol:
    expected = {f.name for f in dataclasses.fields(ExperimentProtocol)}
    unknown = set(obj) - expected
    missing = expected - set(obj)
    if unknown or missing:
        raise BenchError(
            f"ExperimentProtocol: unknown keys {sorted(unknown)}, missing {sorted(missing)}."
        )
    payload = dict(obj)
    try:
        model_payload = payload["model"]
        if not isinstance(model_payload, dict):
            raise BenchError("ExperimentProtocol.model must be an object.")
        model_fields = {f.name for f in dataclasses.fields(ModelConfig)}
        model_keys = set(model_payload)
        if model_keys != model_fields:
            raise BenchError(
                f"ExperimentProtocol.model: unknown keys {sorted(model_keys - model_fields)}, "
                f"missing keys {sorted(model_fields - model_keys)}."
            )
        payload["model"] = ModelConfig(**model_payload)
        payload["arm_ids"] = tuple(payload["arm_ids"])
        payload["capacity_names"] = tuple(payload["capacity_names"])
        payload["seeds"] = tuple(payload["seeds"])
        return ExperimentProtocol(**payload)
    except BenchError:
        raise
    except (TypeError, KeyError, ValueError) as exc:
        raise BenchError(f"ExperimentProtocol payload is malformed: {exc}") from exc


def default_protocol(
    *,
    seeds: tuple[int, ...] = (17, 18, 19, 20, 21),
    arm_ids: tuple[str, ...] | None = None,
    capacity_names: tuple[str, ...] = tuple(c.name for c in CAPACITY_CONDITIONS),
    token_budget: int | None = None,
    data_manifest_sha256: str | None = None,
    seed_provenance: str = "dev-default",
    bootstrap_replicates: int = 10000,
    bootstrap_seed: int = 0,
    gated_arms: tuple[str, ...] = (),
) -> ExperimentProtocol:
    """Build a protocol with the design defaults (section 3 candidate lineup).

    The default arm lineup is the UNGATED arms only (M0, M2, M3): gated
    arms cannot enter a plan until their method-admission gate is recorded
    as passed, so a default that included them could never validate (and
    ``bench plan`` with no ``--arms`` could never produce a plan).
    ``gated_arms`` sets the serialized ``gate_passed`` status for a method.
    This helper does not verify or attach the required gate evidence; callers
    must not set it until the comparison-design evidence has been reviewed.
    """
    if arm_ids is None:
        arm_ids = tuple(spec.id for spec in ARM_SPECS if not spec.requires_gate)
    arm_params = {
        arm_id: dict(ARM_BY_ID[arm_id].default_params) for arm_id in arm_ids
    }
    for arm_id in gated_arms:
        if arm_id not in arm_params:
            raise BenchError(f"cannot record a gate for unknown arm {arm_id!r}.")
        arm_params[arm_id]["gate_passed"] = True
    protocol = ExperimentProtocol(
        protocol_name=PROTOCOL_NAME,
        model=ModelConfig(),
        arm_ids=tuple(arm_ids),
        arm_params=arm_params,
        capacity_names=tuple(capacity_names),
        seeds=tuple(seeds),
        seed_provenance=seed_provenance,
        token_budget=token_budget,
        data_manifest_sha256=data_manifest_sha256,
        primary_outcome="validation_nll_at_fixed_token_budget",
        bootstrap_replicates=bootstrap_replicates,
        bootstrap_seed=bootstrap_seed,
    )
    protocol.validate()
    return protocol


# ---------------------------------------------------------------------------
# deterministic matrix expansion
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RunCell:
    """One expanded run of the matrix."""

    cell_id: str
    arm_id: str
    capacity_name: str
    capacity_factor: float | None
    seed: int
    is_primary_cell: bool  # primary contrast cell (M2/M3 at the stress factor)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, obj: Mapping[str, Any]) -> "RunCell":
        try:
            cell = cls(**obj)
        except TypeError as exc:
            raise BenchError(f"RunCell payload is malformed: {exc}") from exc
        if type(cell.seed) is not int or cell.seed < 0:
            raise BenchError(f"RunCell seed must be a nonnegative integer.")
        if not isinstance(cell.cell_id, str) or not cell.cell_id:
            raise BenchError("RunCell cell_id must be a non-empty string.")
        return cell


def plan_matrix(protocol: ExperimentProtocol) -> tuple[RunCell, ...]:
    """Deterministically expand the protocol into run cells.

    Cell identity is the sha256 of (protocol hash, arm, capacity, seed),
    truncated to 16 hex chars: the same protocol always produces the same
    cells, on every machine, in the same order.
    """
    protocol_hash = protocol_hash_of(protocol)
    cells: list[RunCell] = []
    for arm_id in protocol.arm_ids:
        for capacity_name in protocol.capacity_names:
            condition = CAPACITY_BY_NAME[capacity_name]
            for seed in protocol.seeds:
                is_primary = (
                    arm_id in (PRIMARY_ARM, MATCHED_ARM)
                    and condition.factor == PRIMARY_CAPACITY
                )
                identity = hashing.sha256_text(
                    jsonlio.dumps_json_canonical(
                        {
                            "protocol_hash": protocol_hash,
                            "arm": arm_id,
                            "capacity": capacity_name,
                            "seed": seed,
                        }
                    )
                )[:16]
                cells.append(
                    RunCell(
                        cell_id=identity,
                        arm_id=arm_id,
                        capacity_name=capacity_name,
                        capacity_factor=condition.factor,
                        seed=seed,
                        is_primary_cell=is_primary,
                    )
                )
    cell_ids = [cell.cell_id for cell in cells]
    if len(set(cell_ids)) != len(cell_ids):
        raise BenchError("cell identity collision; refusing to emit the plan.")
    return tuple(sorted(cells, key=lambda cell: cell.cell_id))


def protocol_hash_of(protocol: ExperimentProtocol) -> str:
    return hashing.sha256_text(jsonlio.dumps_json_canonical(protocol.to_dict()))


# ---------------------------------------------------------------------------
# plan persistence
# ---------------------------------------------------------------------------

PLAN_FILENAME = "plan.json"


def write_plan(protocol: ExperimentProtocol, out_path) -> dict:
    """Write the reviewable plan; refuses to overwrite an existing plan."""
    protocol.validate()
    cells = plan_matrix(protocol)
    plan = {
        "protocol": protocol.to_dict(),
        "protocol_hash": protocol_hash_of(protocol),
        "complete": protocol.complete,
        "cells": [cell.to_dict() for cell in cells],
        "cell_count": len(cells),
        "moe_bench_version": __version__,
        "generated_at_utc": utc_now_iso(),
    }
    out_path = Path(out_path)
    if out_path.exists():
        raise BenchError(f"plan already exists at {out_path}; plans are immutable.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    jsonlio.write_json_atomic(out_path, plan)
    logger.info(
        "plan written: %d cells (%s)", len(cells), "complete" if plan["complete"] else "incomplete"
    )
    return plan


def load_plan(path) -> dict:
    """Load a plan and re-derive its matrix to verify determinism."""
    plan = jsonlio.read_json(path)
    for required in ("protocol", "protocol_hash", "cells", "cell_count"):
        if required not in plan:
            raise BenchError(f"plan at {path} is missing {required!r}.")
    protocol = _protocol_from_dict(plan["protocol"])
    protocol.validate()
    recomputed_hash = protocol_hash_of(protocol)
    if recomputed_hash != plan["protocol_hash"]:
        raise BenchError(
            "plan protocol hash does not match its protocol payload; the plan "
            "file was edited or is corrupt."
        )
    recomputed_cells = plan_matrix(protocol)
    stored_cells = [RunCell.from_dict(cell) for cell in plan["cells"]]
    if stored_cells != list(recomputed_cells):
        raise BenchError(
            "plan cells differ from the deterministic re-expansion; the plan "
            "file was edited or is corrupt."
        )
    if plan["cell_count"] != len(stored_cells):
        raise BenchError("plan cell_count disagrees with the cells list.")
    return plan
