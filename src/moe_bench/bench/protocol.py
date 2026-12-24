"""Load the JSON experiment definition and deterministically expand its plan.

``benchmark_protocol.json`` is the source of truth for the model, arm lineup,
capacity conditions, defaults, and primary contrast. This module validates
that manifest, enforces scientific invariants that must not be weakened by
editing JSON, and expands it into content-addressed run cells.

The plan generator refuses to produce a plan that violates the design rules:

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
import json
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

PROTOCOL_DEFINITION_PATH = Path(__file__).with_name("benchmark_protocol.json")
PROTOCOL_DEFINITION_SCHEMA_VERSION = 1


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


@dataclass(frozen=True)
class CapacityCondition:
    """One capacity factor level (benchmark protocol section 5)."""

    name: str
    factor: float | None  # None = dropping disabled (negative control)
    role: str


@dataclass(frozen=True)
class ModelConfig:
    """The controlled initial training model (benchmark protocol 4.1)."""

    experts: int
    top_k: int
    moe_layers: int
    hidden_size: int
    sequence_length: int


def load_protocol_definition() -> dict:
    """Read and strictly validate the versioned experiment source manifest."""
    source_path = PROTOCOL_DEFINITION_PATH
    try:
        raw_bytes = source_path.read_bytes()
        raw = json.loads(raw_bytes.decode("utf-8"))
    except OSError as exc:
        raise BenchError(f"cannot read protocol definition {source_path}: {exc}") from exc
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BenchError(f"protocol definition {source_path} is not valid UTF-8 JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise BenchError(f"protocol definition {source_path} must be a JSON object.")

    expected_top = {
        "schema_version", "protocol_name", "description", "model", "design",
        "arms", "capacity_conditions", "defaults",
    }
    if set(raw) != expected_top:
        raise BenchError(
            f"protocol definition keys differ: unknown={sorted(set(raw) - expected_top)}, "
            f"missing={sorted(expected_top - set(raw))}."
        )
    if type(raw["schema_version"]) is not int or raw["schema_version"] != PROTOCOL_DEFINITION_SCHEMA_VERSION:
        raise BenchError(
            f"protocol definition schema_version must be {PROTOCOL_DEFINITION_SCHEMA_VERSION}."
        )
    if not isinstance(raw["protocol_name"], str) or not raw["protocol_name"].strip():
        raise BenchError("protocol definition protocol_name must be a non-empty string.")
    if not isinstance(raw["description"], str) or not raw["description"].strip():
        raise BenchError("protocol definition description must be a non-empty string.")

    model = raw["model"]
    model_fields = {item.name for item in dataclasses.fields(ModelConfig)}
    if not isinstance(model, dict) or set(model) != model_fields:
        actual = set(model) if isinstance(model, dict) else set()
        raise BenchError(
            f"protocol definition model keys differ: unknown={sorted(actual - model_fields)}, "
            f"missing={sorted(model_fields - actual)}."
        )
    if any(type(value) is not int or value < 1 for value in model.values()):
        raise BenchError("all protocol model dimensions must be positive integers.")
    model_config = ModelConfig(**model)
    if model_config.top_k > model_config.experts:
        raise BenchError("protocol model top_k cannot exceed experts.")

    design = raw["design"]
    design_fields = {
        "required_arm_ids", "control_arm", "matched_arm", "primary_arm",
        "primary_capacity_factor",
    }
    if not isinstance(design, dict) or set(design) != design_fields:
        actual = set(design) if isinstance(design, dict) else set()
        raise BenchError(
            f"protocol definition design keys differ: unknown={sorted(actual - design_fields)}, "
            f"missing={sorted(design_fields - actual)}."
        )
    required_arm_ids = design["required_arm_ids"]
    if (
        not isinstance(required_arm_ids, list)
        or not required_arm_ids
        or any(not isinstance(item, str) or not item for item in required_arm_ids)
        or len(set(required_arm_ids)) != len(required_arm_ids)
    ):
        raise BenchError("design.required_arm_ids must be a non-empty unique string list.")
    for key in ("control_arm", "matched_arm", "primary_arm"):
        if not isinstance(design[key], str) or not design[key]:
            raise BenchError(f"design.{key} must be a non-empty string.")
    primary_factor = design["primary_capacity_factor"]
    if type(primary_factor) not in (int, float) or not math.isfinite(primary_factor):
        raise BenchError("design.primary_capacity_factor must be a finite number.")

    arms_raw = raw["arms"]
    if not isinstance(arms_raw, list) or not arms_raw:
        raise BenchError("protocol definition arms must be a non-empty list.")
    arm_specs = []
    arm_ids = set()
    arm_fields = {"id", "name", "role", "input_signal", "requires_gate", "default_params"}
    for item in arms_raw:
        if not isinstance(item, dict) or set(item) != arm_fields:
            raise BenchError("each protocol arm must have exactly the declared arm fields.")
        for key in ("id", "name", "role", "input_signal"):
            if not isinstance(item[key], str) or not item[key].strip():
                raise BenchError(f"arm {item.get('id', '?')!r}: {key} must be a non-empty string.")
        if item["role"] not in ("control", "matched_signal", "baseline", "candidate"):
            raise BenchError(f"arm {item['id']!r} has an unsupported role {item['role']!r}.")
        if item["input_signal"] not in {
            "none", "requested", "admitted", "aux_loss", "score_margin",
            "integral_derivative", "population_load", "score_gradient",
        }:
            raise BenchError(
                f"arm {item['id']!r} has unsupported input_signal {item['input_signal']!r}."
            )
        if item["id"] in arm_ids:
            raise BenchError(f"duplicate arm id {item['id']!r} in protocol definition.")
        arm_ids.add(item["id"])
        if type(item["requires_gate"]) is not bool:
            raise BenchError(f"arm {item['id']} requires_gate must be a boolean.")
        if not isinstance(item["default_params"], dict):
            raise BenchError(f"arm {item['id']} default_params must be an object.")
        arm_specs.append(ArmSpec(**item))

    if set(required_arm_ids) - arm_ids:
        raise BenchError("design.required_arm_ids references an undeclared arm.")
    if (design["control_arm"], design["matched_arm"], design["primary_arm"]) != tuple(required_arm_ids):
        raise BenchError(
            "required_arm_ids must be ordered [control_arm, matched_arm, primary_arm]."
        )
    arm_by_id = {spec.id: spec for spec in arm_specs}
    defaults = raw["defaults"]
    default_fields = {
        "arm_ids", "capacity_names", "seeds", "seed_provenance", "token_budget",
        "data_manifest_sha256", "primary_outcome", "bootstrap_replicates", "bootstrap_seed",
    }
    if not isinstance(defaults, dict) or set(defaults) != default_fields:
        actual = set(defaults) if isinstance(defaults, dict) else set()
        raise BenchError(
            f"protocol definition defaults keys differ: unknown={sorted(actual - default_fields)}, "
            f"missing={sorted(default_fields - actual)}."
        )
    for key in ("arm_ids", "capacity_names"):
        value = defaults[key]
        if not isinstance(value, list) or not value or any(not isinstance(v, str) for v in value):
            raise BenchError(f"defaults.{key} must be a non-empty string list.")
        if len(set(value)) != len(value):
            raise BenchError(f"defaults.{key} must not contain duplicates.")
    if set(defaults["arm_ids"]) - arm_ids:
        raise BenchError("defaults.arm_ids references an undeclared arm.")
    if set(required_arm_ids) - set(defaults["arm_ids"]):
        raise BenchError("defaults.arm_ids must include every required design arm.")
    if any(arm_by_id[arm_id].requires_gate for arm_id in defaults["arm_ids"]):
        raise BenchError("default arm selection cannot include a gated arm.")
    if arm_by_id[design["control_arm"]].role != "control":
        raise BenchError("design.control_arm must refer to an arm with role 'control'.")
    if any(
        arm_by_id[arm_id].role != "matched_signal"
        for arm_id in (design["matched_arm"], design["primary_arm"])
    ):
        raise BenchError("design matched_arm and primary_arm must have role 'matched_signal'.")
    if (
        arm_by_id[design["matched_arm"]].default_params
        != arm_by_id[design["primary_arm"]].default_params
    ):
        raise BenchError("matched and primary arm defaults must be identical in the source JSON.")
    seeds = defaults["seeds"]
    if (
        not isinstance(seeds, list)
        or not seeds
        or any(type(seed) is not int or seed < 0 for seed in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise BenchError("defaults.seeds must be a non-empty list of unique nonnegative integers.")
    if defaults["seed_provenance"] not in ("dev-default", "power-calculated"):
        raise BenchError("defaults.seed_provenance is invalid.")
    token_budget = defaults["token_budget"]
    if token_budget is not None and (type(token_budget) is not int or token_budget < 1):
        raise BenchError("defaults.token_budget must be null or a positive integer.")
    data_sha = defaults["data_manifest_sha256"]
    if data_sha is not None and (
        not isinstance(data_sha, str)
        or len(data_sha) != 64
        or any(char not in "0123456789abcdef" for char in data_sha)
    ):
        raise BenchError("defaults.data_manifest_sha256 must be null or a lowercase SHA-256.")
    if not isinstance(defaults["primary_outcome"], str) or not defaults["primary_outcome"]:
        raise BenchError("defaults.primary_outcome must be a non-empty string.")
    for key in ("bootstrap_replicates", "bootstrap_seed"):
        if type(defaults[key]) is not int or defaults[key] < (1 if key == "bootstrap_replicates" else 0):
            raise BenchError(f"defaults.{key} has an invalid integer value.")

    capacities_raw = raw["capacity_conditions"]
    if not isinstance(capacities_raw, list) or not capacities_raw:
        raise BenchError("protocol definition capacity_conditions must be a non-empty list.")
    capacity_fields = {"name", "factor", "role"}
    capacity_conditions = []
    capacity_names = set()
    capacity_factors = set()
    no_drop_conditions = 0
    for item in capacities_raw:
        if not isinstance(item, dict) or set(item) != capacity_fields:
            raise BenchError("each capacity condition must have exactly name, factor, and role.")
        if any(not isinstance(item[key], str) or not item[key] for key in ("name", "role")):
            raise BenchError("capacity names and roles must be non-empty strings.")
        if item["name"] in capacity_names:
            raise BenchError(f"duplicate capacity name {item['name']!r}.")
        capacity_names.add(item["name"])
        factor = item["factor"]
        if factor is None:
            no_drop_conditions += 1
        else:
            if type(factor) not in (int, float) or not math.isfinite(factor) or factor <= 0:
                raise BenchError(
                    f"capacity {item['name']} factor must be null or positive finite number."
                )
            if factor in capacity_factors:
                raise BenchError(f"duplicate capacity factor {factor!r}.")
            capacity_factors.add(factor)
        capacity_conditions.append(CapacityCondition(**item))
    if no_drop_conditions != 1:
        raise BenchError("capacity_conditions must declare exactly one no-drop condition.")
    if set(defaults["capacity_names"]) - capacity_names:
        raise BenchError("defaults.capacity_names references an undeclared capacity.")
    if "disabled" not in defaults["capacity_names"]:
        raise BenchError("defaults.capacity_names must include the disabled control.")
    primary_conditions = [
        condition for condition in capacity_conditions if condition.factor == primary_factor
    ]
    if len(primary_conditions) != 1:
        raise BenchError(
            "design.primary_capacity_factor must identify exactly one capacity condition."
        )
    if primary_conditions[0].name not in defaults["capacity_names"]:
        raise BenchError("defaults.capacity_names must include the primary capacity condition.")
    return {
        "protocol_name": raw["protocol_name"],
        "model": model_config,
        "design": dict(design),
        "arms": tuple(arm_specs),
        "capacity_conditions": tuple(capacity_conditions),
        "defaults": dict(defaults),
        "source_manifest_name": source_path.name,
        "source_manifest_sha256": hashing.sha256_file(source_path),
    }


PROTOCOL_DEFINITION = load_protocol_definition()
PROTOCOL_NAME = PROTOCOL_DEFINITION["protocol_name"]
PRIMARY_ARM = PROTOCOL_DEFINITION["design"]["primary_arm"]
MATCHED_ARM = PROTOCOL_DEFINITION["design"]["matched_arm"]
CONTROL_ARM = PROTOCOL_DEFINITION["design"]["control_arm"]
PRIMARY_CAPACITY = float(PROTOCOL_DEFINITION["design"]["primary_capacity_factor"])
REQUIRED_ARMS = tuple(PROTOCOL_DEFINITION["design"]["required_arm_ids"])
ARM_SPECS: tuple[ArmSpec, ...] = PROTOCOL_DEFINITION["arms"]
ARM_BY_ID = {spec.id: spec for spec in ARM_SPECS}
CAPACITY_CONDITIONS: tuple[CapacityCondition, ...] = PROTOCOL_DEFINITION[
    "capacity_conditions"
]
CAPACITY_BY_NAME = {condition.name: condition for condition in CAPACITY_CONDITIONS}


def _ensure_protocol_source_unchanged() -> None:
    current_sha = hashing.sha256_file(PROTOCOL_DEFINITION_PATH)
    if current_sha != PROTOCOL_DEFINITION["source_manifest_sha256"]:
        raise BenchError(
            "protocol-definition JSON changed after it was loaded; restart the "
            "command so the source and in-memory design cannot diverge."
        )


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
    source_manifest_sha256: str | None = None
    source_manifest_name: str | None = None

    def validate(self) -> None:
        if self.protocol_name != PROTOCOL_NAME:
            raise BenchError(f"protocol_name must be {PROTOCOL_NAME!r}.")
        if not isinstance(self.model, ModelConfig):
            raise BenchError("model must be a ModelConfig instance.")
        model_values = dataclasses.asdict(self.model)
        if any(type(value) is not int or value < 1 for value in model_values.values()):
            raise BenchError("all model dimensions must be positive integers.")
        if not (1 <= self.model.top_k <= self.model.experts):
            raise BenchError("model requires 1 <= top_k <= experts.")
        if not isinstance(self.arm_ids, tuple) or any(
            not isinstance(arm_id, str) or not arm_id for arm_id in self.arm_ids
        ):
            raise BenchError("arm_ids must be a tuple of non-empty strings.")
        if not isinstance(self.arm_params, dict) or any(
            not isinstance(key, str) or not isinstance(value, dict)
            for key, value in self.arm_params.items()
        ):
            raise BenchError("arm_params must map arm ids to parameter objects.")
        if not isinstance(self.capacity_names, tuple) or any(
            not isinstance(name, str) or not name for name in self.capacity_names
        ):
            raise BenchError("capacity_names must be a tuple of non-empty strings.")
        if not isinstance(self.seeds, tuple) or any(
            type(seed) is not int or seed < 0 for seed in self.seeds
        ):
            raise BenchError("seeds must be a tuple of nonnegative integers.")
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
        if self.token_budget is not None and (
            type(self.token_budget) is not int or self.token_budget < 1
        ):
            raise BenchError("token_budget must be null or a positive integer.")
        if not isinstance(self.seed_provenance, str) or not isinstance(self.primary_outcome, str):
            raise BenchError("seed_provenance and primary_outcome must be strings.")
        if type(self.bootstrap_replicates) is not int or self.bootstrap_replicates < 1:
            raise BenchError("bootstrap_replicates must be positive.")
        if type(self.bootstrap_seed) is not int or self.bootstrap_seed < 0:
            raise BenchError("bootstrap_seed must be a nonnegative integer.")
        if self.data_manifest_sha256 is not None and (
            not isinstance(self.data_manifest_sha256, str)
            or len(self.data_manifest_sha256) != 64
            or any(char not in "0123456789abcdef" for char in self.data_manifest_sha256)
        ):
            raise BenchError("data_manifest_sha256 must be null or a lowercase SHA-256.")
        if self.source_manifest_sha256 is not None and (
            not isinstance(self.source_manifest_sha256, str)
            or len(self.source_manifest_sha256) != 64
            or any(char not in "0123456789abcdef" for char in self.source_manifest_sha256)
        ):
            raise BenchError("source_manifest_sha256 must be a lowercase SHA-256 or null.")
        if self.source_manifest_name is not None and (
            not isinstance(self.source_manifest_name, str)
            or not self.source_manifest_name.strip()
        ):
            raise BenchError("source_manifest_name must be a non-empty string or null.")
        if (self.source_manifest_sha256 is None) != (self.source_manifest_name is None):
            raise BenchError("source manifest name and SHA-256 must either both be present or both be null.")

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
    if not isinstance(obj, Mapping):
        raise BenchError("ExperimentProtocol payload must be an object.")
    expected = {f.name for f in dataclasses.fields(ExperimentProtocol)}
    optional_source_fields = {"source_manifest_sha256", "source_manifest_name"}
    unknown = set(obj) - expected
    missing = (expected - optional_source_fields) - set(obj)
    if unknown or missing:
        raise BenchError(
            f"ExperimentProtocol: unknown keys {sorted(unknown)}, missing {sorted(missing)}."
        )
    payload = dict(obj)
    payload.setdefault("source_manifest_sha256", None)
    payload.setdefault("source_manifest_name", None)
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
        if not isinstance(payload["arm_ids"], (list, tuple)):
            raise BenchError("ExperimentProtocol.arm_ids must be a list.")
        if not isinstance(payload["capacity_names"], (list, tuple)):
            raise BenchError("ExperimentProtocol.capacity_names must be a list.")
        if not isinstance(payload["seeds"], (list, tuple)):
            raise BenchError("ExperimentProtocol.seeds must be a list.")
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
    seeds: tuple[int, ...] | None = None,
    arm_ids: tuple[str, ...] | None = None,
    capacity_names: tuple[str, ...] | None = None,
    token_budget: int | None = None,
    data_manifest_sha256: str | None = None,
    seed_provenance: str | None = None,
    bootstrap_replicates: int | None = None,
    bootstrap_seed: int | None = None,
    gated_arms: tuple[str, ...] = (),
) -> ExperimentProtocol:
    """Build a plan protocol from the versioned JSON source of truth.

    Optional arguments select plan-specific deviations from the declared
    defaults. The produced plan records the exact source-manifest hash.
    """
    _ensure_protocol_source_unchanged()
    definition = PROTOCOL_DEFINITION
    defaults = definition["defaults"]
    seeds = tuple(defaults["seeds"] if seeds is None else seeds)
    if arm_ids is None:
        arm_ids = tuple(defaults["arm_ids"])
    if capacity_names is None:
        capacity_names = tuple(defaults["capacity_names"])
    if seed_provenance is None:
        seed_provenance = defaults["seed_provenance"]
    if bootstrap_replicates is None:
        bootstrap_replicates = defaults["bootstrap_replicates"]
    if bootstrap_seed is None:
        bootstrap_seed = defaults["bootstrap_seed"]
    if token_budget is None:
        token_budget = defaults["token_budget"]
    if data_manifest_sha256 is None:
        data_manifest_sha256 = defaults["data_manifest_sha256"]
    unknown_arms = set(arm_ids) - set(ARM_BY_ID)
    if unknown_arms:
        raise BenchError(f"unknown arm ids requested: {sorted(unknown_arms)}.")
    arm_params = {
        arm_id: dict(ARM_BY_ID[arm_id].default_params) for arm_id in arm_ids
    }
    for arm_id in gated_arms:
        if arm_id not in arm_params:
            raise BenchError(f"cannot record a gate for unknown arm {arm_id!r}.")
        arm_params[arm_id]["gate_passed"] = True
    protocol = ExperimentProtocol(
        protocol_name=definition["protocol_name"],
        model=definition["model"],
        arm_ids=tuple(arm_ids),
        arm_params=arm_params,
        capacity_names=tuple(capacity_names),
        seeds=tuple(seeds),
        seed_provenance=seed_provenance,
        token_budget=token_budget,
        data_manifest_sha256=data_manifest_sha256,
        primary_outcome=defaults["primary_outcome"],
        bootstrap_replicates=bootstrap_replicates,
        bootstrap_seed=bootstrap_seed,
        source_manifest_sha256=definition["source_manifest_sha256"],
        source_manifest_name=definition["source_manifest_name"],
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
    payload = protocol.to_dict()
    # Preserve hashes of plans written before source-manifest binding was added.
    if payload.get("source_manifest_sha256") is None:
        payload.pop("source_manifest_sha256", None)
        payload.pop("source_manifest_name", None)
    return hashing.sha256_text(jsonlio.dumps_json_canonical(payload))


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
        "protocol_source": (
            {
                "name": protocol.source_manifest_name,
                "sha256": protocol.source_manifest_sha256,
            }
            if protocol.source_manifest_sha256 is not None
            else None
        ),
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
    _ensure_protocol_source_unchanged()
    plan = jsonlio.read_json(path)
    for required in ("protocol", "protocol_hash", "cells", "cell_count"):
        if required not in plan:
            raise BenchError(f"plan at {path} is missing {required!r}.")
    protocol = _protocol_from_dict(plan["protocol"])
    if (
        protocol.source_manifest_sha256 is not None
        and protocol.source_manifest_sha256
        != PROTOCOL_DEFINITION["source_manifest_sha256"]
    ):
        raise BenchError(
            "plan was created from a different protocol-definition JSON. "
            "Restore the matching versioned source manifest before loading this plan."
        )
    protocol.validate()
    source = plan.get("protocol_source")
    if protocol.source_manifest_sha256 is not None and source != {
        "name": protocol.source_manifest_name,
        "sha256": protocol.source_manifest_sha256,
    }:
        raise BenchError("plan protocol_source does not match its protocol payload.")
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
