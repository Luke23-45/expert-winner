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
* every candidate method (M1, M4-M8) is gated: it cannot enter a
  confirmatory plan until its method-admission gate is recorded as passed
  WITH evidence — a seed-999 GPU-smoke checklist covering all four
  capacity conditions, each entry passed with a distinct evidence
  reference. A bare ``gate_passed=True`` self-declaration is refused for
  every gated arm (section 3 gates);
* duplicate cell identities and empty seed sets fail closed.

Seed design (Step 2 freeze, D8): the confirmatory seed set is
``CONFIRMATORY_SEEDS`` and seed 999 is reserved for development. A plan is
explicitly ``plan_kind="confirmatory"`` or ``plan_kind="dev"``; a
confirmatory plan may never contain the dev seed, and a dev plan uses the
dev seed only, is never complete, and is the only plan kind in which a
gated arm may appear before its method-admission gate passes (that is how
the gate smoke itself is run). D8 pairing: a seed is a joint
initialization + data-order replicate — every arm and every capacity
condition is paired within the same seed, so seed-level differences are
paired contrasts, never independent samples across arms.

Completeness (confirmatory freeze): a plan is ``complete`` only when it is
confirmatory AND carries exactly the frozen seed set
``CONFIRMATORY_SEEDS``, all four capacity conditions (including 0.75), a
positive-integer token budget, a sha256-hex data-manifest digest,
power-calculated seed provenance, and the equality-frozen M2/M3 bias
contract. Subset plans (fewer seeds/capacities, dev plans) may exist for
smokes and wiring checks, but they are never complete and never
confirmatory-complete, whatever values they carry.

Legacy migration never manufactures compliance: absent/None arm
parameters are not filled from frozen defaults (not for gated arms, not
for ``score_space``/``expert_bias_mode``, not for the M2/M3 bias
contract). A legacy gated or confirmatory payload missing contract
fields fails validation explicitly; only the outcome-hierarchy and
plan-kind markings migrate.

The plan is generated before any run and is the only thing the launcher and
analyzer consume; they never rebuild the matrix themselves.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from moe_bench import __version__
from moe_bench.data import hashing, jsonlio
from moe_bench.data.errors import BenchError
from moe_bench.data.manifest import utc_now_iso

logger = logging.getLogger(__name__)

PROTOCOL_DEFINITION_PATH = Path(__file__).with_name("benchmark_protocol.json")
PROTOCOL_DEFINITION_SCHEMA_VERSION = 1

# Frozen design identity (Steps 1-7). benchmark_protocol.json mirrors
# these values and is cross-validated against them at load; editing the
# JSON cannot weaken the frozen specification.
PROTOCOL_NAME = "moe-feedback-bench-v1"
PRIMARY_ARM = "M3"  # requested-count signed bias (proposed treatment)
MATCHED_ARM = "M2"  # admitted-count signed bias (matched causal control)
CONTROL_ARM = "M0"  # no balancing
PRIMARY_CAPACITY = 0.75  # theorem-aligned scarcity stress
REQUIRED_ARMS = (CONTROL_ARM, MATCHED_ARM, PRIMARY_ARM)

# Step 1 outcome hierarchy (frozen 24 Dec 2026): mechanism primary,
# validation NLL as non-inferiority/preservation check.
PRIMARY_OUTCOME = "requested_tv_m2_minus_m3_cf_075"
SECONDARY_OUTCOME = "validation_nll_non_inferiority"
SUPPORTING_METRICS = (
    "requested_max_vio",
    "requested_min_vio",
    "requested_cv",
    "utr",
    "der",
    "drop_rate",
    "saturation_fraction",
    "bias_divergence",
    "bias_activity",
)
EVALUATION_WINDOW = (51, 100)  # inclusive optimizer steps, late-run window

# Step 4 eval freeze (24 Dec 2026): validation only, at steps 50 and 100
# of the 100-step run; the test split is never touched by a confirmatory
# launch (no --test-data-path, no --split; explicit --valid-data-path).
EVAL_INTERVAL = 50
EVAL_ITERS = 10
EVAL_DATA_POLICY = "validation_only_test_untouched"

# LR schedule freeze (24 Dec 2026, Krishna): 100-step runs get 10 warmup
# steps then cosine decay over the full 100 steps. A warmup sized for a
# long run would leave LR near zero for the whole run (the pilot sat at
# LR 0 at step 10). Peak/min LR and cosine are the older pinned launcher's
# design (experiments/megatron_feedback/run_matrix.py: --lr 3e-4,
# --min-lr 3e-5, --lr-decay-style cosine, warmup steps//10 = 10 and
# decay-iters = steps = 100 at 100 steps); the newer builder emitted
# none of them and left --lr operator-supplied, so all five are now
# equality-frozen here and builder-owned.
LEARNING_RATE = 3e-4
MIN_LEARNING_RATE = 3e-5
LR_WARMUP_ITERS = 10
LR_DECAY_ITERS = 100
LR_DECAY_STYLE = "cosine"

# Step 5 analysis freeze: the single confirmatory test is directional
# (H1: mean d_s > 0) at alpha 0.05, unadjusted; every other comparison
# is Holm-adjusted or explicitly exploratory.
# Builder-completeness freeze (24 Dec 2026, Krishna): the newer launch
# builder emitted none of the model/optimizer/batch geometry below, so
# Megatron defaults would have applied silently. Values are the older
# pinned launcher paper profile (experiments/megatron_feedback/
# run_matrix.py), except micro-batch: paper profile said 2, the
# GPU-validated winner (15 Dec 2026) is micro-batch 1 (mb2 OOMs on
# fp32 logits) with SDPA + no recompute, so mb1 wins. Global batch
# stays 64 (gb16 is a Wave 0 decision, not made here). Train iters
# 100 x gb64 x seq 2048 = 13,107,200 tokens/run.
NUM_ATTENTION_HEADS = 12
MAX_POSITION_EMBEDDINGS = 2048
FFN_HIDDEN_SIZE = 3072
MOE_FFN_HIDDEN_SIZE = 3072
MICRO_BATCH_SIZE = 1
GLOBAL_BATCH_SIZE = 64
TRAIN_ITERS = 100
TRANSFORMER_IMPL = "local"
WEIGHT_DECAY = 0.1
CLIP_GRAD = 1.0
HIDDEN_DROPOUT = 0.1
ATTENTION_DROPOUT = 0.1
ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.999
ADAM_EPS = 1e-8
INIT_METHOD_STD = 0.02
POSITION_EMBEDDING_TYPE = "learned_absolute"
MOE_TOKEN_DISPATCHER_TYPE = "allgather"
MOE_TOKEN_DROP_POLICY = "probs"
LOG_INTERVAL = 10

PRIMARY_ALPHA = 0.05
PRIMARY_HYPOTHESIS = "mean_d_greater_than_zero"

# Step 6 anti-peeking rule, serialized into every plan.
ANTI_PEEKING_STATEMENT = (
    "anti-peeking: once Wave 1 passes the technical gates, all 5 "
    "confirmatory seeds run to completion; never stop early because "
    "early seeds look good or bad. Only the hard technical abort "
    "rules (disabled M2!=M3 identity, skipped_iters>0, requested-count "
    "sum mismatch, no saturation at cf 0.75) may stop the sweep."
)

# Step 2 seed freeze: single source of truth for the seed design. The old
# consecutive 17-21 set is retired; do not reintroduce it anywhere (CLI
# defaults derive from these constants).
CONFIRMATORY_SEEDS = (17, 23, 42, 101, 202)
DEV_SEED = 999  # reserved for development/smoke; never confirmatory
PLAN_KIND_CONFIRMATORY = "confirmatory"
PLAN_KIND_DEV = "dev"
PLAN_KINDS = (PLAN_KIND_CONFIRMATORY, PLAN_KIND_DEV)
# D8 pairing statement, serialized into every plan (schema field
# ``seed_pairing``) so the pairing unit cannot drift from the design.
SEED_PAIRING_STATEMENT = (
    "D8: a seed is a joint initialization + data-order replicate; all arms "
    "and all capacity conditions are paired within the same seed."
)

# Step 3 frozen method constants (equality-frozen by validate()).
SCORE_SPACE = "sigmoid"  # every arm, no exceptions
AUX_LOSS_COEFF = 0.01  # M1 Switch/ST-MoE aux loss
AUX_LOSS_SCOPE = "per_microbatch_forward"
ID_INTEGRAL_GAIN = 0.006  # M6 Ki, sigmoid score space
ID_DERIVATIVE_GAIN = 0.006  # M6 Kd, sigmoid score space
QB_HISTOGRAM_BINS = 1000  # M4 pooled histogram resolution
# Measurement-only expert bias (M0/M1): zero-init bias state exists so the
# adapter can record requested/admitted telemetry; it is never updated.
EXPERT_BIAS_MEASUREMENT_ONLY = "zero_init_measurement_only_never_updated"
QB_BIAS_SPACE = "sigmoid_score_plus_bias_selection_only"
BIAS_UPDATE_RATE = 0.001  # M2/M3 equality-frozen signed-bias rate
BIAS_INIT = "zero"  # M2/M3 equality-frozen bias initialization
# Gate GPU smoke checklist (every gated arm): seed 999 at every capacity.
GATE_SMOKE_CAPACITIES = (
    ("stress_075", 0.75),
    ("disabled", None),
    ("nominal_100", 1.0),
    ("slack_125", 1.25),
)


# Backwards-compatible alias (M4 was the first arm with recorded evidence).
M4_GATE_SMOKE_CAPACITIES = GATE_SMOKE_CAPACITIES


def pending_gate_evidence() -> dict:
    """Explicit pending gate evidence (never a fake pass).

    The checklist is the GPU smoke that must actually run on the reserved
    dev seed before ``gate_passed`` may be recorded for any gated arm;
    validate() refuses ``gate_passed=True`` while this evidence is still
    pending, and refuses a bare ``gate_passed`` with no evidence at all.
    """
    return {
        "status": "pending",
        "gpu_smoke_checklist": [
            {
                "seed": DEV_SEED,
                "capacity_name": name,
                "capacity_factor": factor,
                "status": "pending",
                "evidence_ref": None,
            }
            for name, factor in GATE_SMOKE_CAPACITIES
        ],
    }


def m4_pending_gate_evidence() -> dict:
    """Alias: M4 pending gate evidence (see pending_gate_evidence)."""
    return pending_gate_evidence()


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
    ArmSpec(
        "M0", "no_balancing", "control", "none", False,
        {"score_space": SCORE_SPACE, "expert_bias_mode": EXPERT_BIAS_MEASUREMENT_ONLY},
    ),
    ArmSpec(
        "M1", "switch_stmoe_aux_loss", "baseline", "aux_loss", True,
        {
            "score_space": SCORE_SPACE,
            "aux_loss_coeff": AUX_LOSS_COEFF,
            "load_balancing_type": "aux_loss",
            # Megatron computes the Switch aux loss inside each microbatch
            # forward (per MoE layer); it is not a global-batch statistic.
            # Declared here so M1 is never described as global-batch.
            "aux_loss_scope": AUX_LOSS_SCOPE,
            "expert_bias_mode": EXPERT_BIAS_MEASUREMENT_ONLY,
            "gate_evidence": pending_gate_evidence(),
        },
    ),
    ArmSpec(MATCHED_ARM, "admitted_count_signed_bias", "matched_signal", "admitted", False,
            {"score_space": SCORE_SPACE, "bias_update_rate": BIAS_UPDATE_RATE,
             "bias_init": BIAS_INIT}),
    ArmSpec(PRIMARY_ARM, "requested_count_signed_bias", "matched_signal", "requested", False,
            {"score_space": SCORE_SPACE, "bias_update_rate": BIAS_UPDATE_RATE,
             "bias_init": BIAS_INIT}),
    ArmSpec(
        "M4",
        "kimi_quantile_balancing",
        "candidate",
        "score_margin",
        True,
        {
            "implementation": "kimi_k3_global_histogram",
            "algorithm_version": "kimi_k3_report_v2",
            "score_space": SCORE_SPACE,
            # Bias lives in sigmoid-score space: added to sigmoid scores
            # for Top-K selection only, excluded from mixture weights.
            "bias_space": QB_BIAS_SPACE,
            "mixture_weights": "unbiased_sigmoid_scores",
            "aggregation_scope": "global_batch",
            "reduction_group": "pinned_tp_dp_cp",
            "cutoff": "top_k_plus_one_biased_score",
            "required_bias_definition": (
                "top_k_plus_one_biased_score_cutoff_minus_sigmoid_score"
            ),
            "tie_policy": "pinned_torch_topk",
            "quantile_estimator": "pooled_histogram_linear_within_bin",
            "rank_convention": "first_bin_cdf_at_least_ceil_target",
            "padding_mask": "excluded_from_histogram",
            "bias_centering": "zero_mean",
            "update_interval": "global_training_step",
            "histogram_bins": QB_HISTOGRAM_BINS,
            "histogram_bounds": "current_bias_min_minus_1_to_current_bias_max_plus_1",
            "histogram_bin_width": "(bias_max_minus_bias_min_plus_2)_over_histogram_bins",
            "histogram_scope": "pooled_global_batch_tp_dp_cp",
            "bias_init": "zero",
            "gate_evidence": pending_gate_evidence(),
        },
    ),
    ArmSpec("M5", "exact_quantile_balancing", "candidate", "score_margin", True,
            {"score_space": SCORE_SPACE,
             "gate_evidence": pending_gate_evidence()}),
    ArmSpec(
        "M6",
        "id_balancing",
        "candidate",
        "integral_derivative",
        True,
        {
            "algorithm_version": "id_balancing_v2",
            "input_signal": "requested",
            "score_space": SCORE_SPACE,
            "bias_space": QB_BIAS_SPACE,
            "aggregation_scope": "global_training_step",
            "reduction_group": "pinned_tp_dp_cp",
            "error_definition": "(mean_count_minus_count)_over_mean_count",
            # Derivative term fires only when the error is worsening
            # (previous_error * delta_error > 0); e_prev initializes to 0,
            # so the gate is closed on the first update by construction.
            "derivative_gate": "previous_error_times_delta_positive",
            "bias_centering": "zero_mean",
            "empty_batch": "preserve_state",
            "update_interval": "global_training_step",
            "integral_gain": ID_INTEGRAL_GAIN,
            "derivative_gain": ID_DERIVATIVE_GAIN,
            "bias_init": "zero",
            "previous_error_init": "zero",
            "checkpoint_state": "persistent_previous_error_buffer_fp32",
            "gate_evidence": pending_gate_evidence(),
        },
    ),
    ArmSpec("M7", "phi_balancing", "candidate", "population_load", True,
            {"score_space": SCORE_SPACE,
             "gate_evidence": pending_gate_evidence()}),
    ArmSpec("M8", "load_error_injection", "candidate", "score_gradient", True,
            {"score_space": SCORE_SPACE,
             "gate_evidence": pending_gate_evidence()}),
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


def _validate_definition_against_frozen(definition: dict) -> None:
    """benchmark_protocol.json must mirror the frozen Steps 1-7 spec.

    The JSON is the reviewable source manifest (remote sweep runner);
    the frozen constants above are authoritative. Any divergence --
    seeds, primary outcome, arm identity/gates, frozen numeric params,
    capacities, model -- fails closed at import.
    """
    def fail(what: str) -> None:
        raise BenchError(
            f"benchmark_protocol.json diverges from the frozen specification: {what}."
        )

    if definition["protocol_name"] != PROTOCOL_NAME:
        fail("protocol_name")
    if definition["model"] != ModelConfig():
        fail("model")
    design = definition["design"]
    if tuple(design["required_arm_ids"]) != REQUIRED_ARMS:
        fail("design.required_arm_ids")
    if (design["control_arm"], design["matched_arm"], design["primary_arm"]) != (
        CONTROL_ARM, MATCHED_ARM, PRIMARY_ARM,
    ):
        fail("design arms")
    if float(design["primary_capacity_factor"]) != PRIMARY_CAPACITY:
        fail("design.primary_capacity_factor")
    json_arms = definition["arms"]
    if [spec.id for spec in json_arms] != [spec.id for spec in ARM_SPECS]:
        fail("arm lineup")
    for json_spec, frozen in zip(json_arms, ARM_SPECS):
        if (json_spec.name, json_spec.role, json_spec.input_signal,
                json_spec.requires_gate) != (
                frozen.name, frozen.role, frozen.input_signal, frozen.requires_gate):
            fail(f"arm {frozen.id} identity/gate")
        for key, value in json_spec.default_params.items():
            if frozen.default_params.get(key) != value:
                fail(f"arm {frozen.id} default_params[{key!r}]")
    if definition["capacity_conditions"] != CAPACITY_CONDITIONS:
        fail("capacity_conditions")
    defaults = definition["defaults"]
    if tuple(defaults["seeds"]) != CONFIRMATORY_SEEDS:
        fail("defaults.seeds (frozen confirmatory set)")
    if defaults["primary_outcome"] != PRIMARY_OUTCOME:
        fail("defaults.primary_outcome (Step 1 freeze)")
    if tuple(defaults["arm_ids"]) != tuple(
        spec.id for spec in ARM_SPECS if not spec.requires_gate
    ):
        fail("defaults.arm_ids (ungated default lineup)")
    if tuple(defaults["capacity_names"]) != tuple(
        condition.name for condition in CAPACITY_CONDITIONS
    ):
        fail("defaults.capacity_names")


PROTOCOL_DEFINITION = load_protocol_definition()
_validate_definition_against_frozen(PROTOCOL_DEFINITION)


def _ensure_protocol_source_unchanged() -> None:
    current_sha = hashing.sha256_file(PROTOCOL_DEFINITION_PATH)
    if current_sha != PROTOCOL_DEFINITION["source_manifest_sha256"]:
        raise BenchError(
            "protocol-definition JSON changed after it was loaded; restart the "
            "command so the source and in-memory design cannot diverge."
        )


def _validate_gate_evidence(
    arm_id: str, params: Mapping[str, Any], *, gate_passed: bool
) -> list[str]:
    """Gate evidence must be explicit for EVERY gated arm; pending never passes.

    ``gate_passed=True`` is only accepted with a passed GPU-smoke
    checklist: seed 999 at cf 0.75 / disabled / 1.0 / 1.25, each entry
    passed with a non-empty, DISTINCT evidence reference (run dir /
    artifact). A bare ``gate_passed`` self-declaration with no (or
    pending, or duplicated-ref) evidence fails closed. Capacity factors
    are strict-typed: a float factor must be a float (``1`` and ``True``
    are not ``1.0``), and the disabled condition must be exactly None.
    """
    evidence = params.get("gate_evidence")
    if not isinstance(evidence, Mapping):
        raise BenchError(
            f"arm {arm_id} requires explicit gate_evidence (pending GPU "
            "smoke checklist or passed evidence); a bare gate_passed "
            "self-declaration is refused. It is missing or malformed."
        )
    unknown_evidence_keys = set(evidence) - {"status", "gpu_smoke_checklist"}
    if unknown_evidence_keys:
        raise BenchError(
            f"arm {arm_id} gate_evidence has unknown keys "
            f"{sorted(unknown_evidence_keys, key=repr)}."
        )
    status = evidence.get("status")
    if status not in ("pending", "passed"):
        raise BenchError(
            f"arm {arm_id} gate_evidence status must be pending/passed, "
            f"got {status!r}."
        )
    checklist = evidence.get("gpu_smoke_checklist")
    if not isinstance(checklist, (list, tuple)):
        raise BenchError(
            f"arm {arm_id} gate_evidence requires a gpu_smoke_checklist list."
        )
    expected = dict(GATE_SMOKE_CAPACITIES)  # capacity_name -> factor
    seen: set[str] = set()
    passed_refs: list[str] = []
    for entry in checklist:
        if not isinstance(entry, Mapping):
            raise BenchError(
                f"arm {arm_id} gpu_smoke_checklist entries must be objects."
            )
        unknown_entry_keys = set(entry) - {
            "seed", "capacity_name", "capacity_factor", "status", "evidence_ref",
        }
        if unknown_entry_keys:
            raise BenchError(
                f"arm {arm_id} gpu_smoke_checklist entry has unknown keys "
                f"{sorted(unknown_entry_keys, key=repr)}."
            )
        name = entry.get("capacity_name")
        if not isinstance(name, str) or name not in expected or name in seen:
            raise BenchError(
                f"arm {arm_id} gpu_smoke_checklist must cover exactly "
                f"{sorted(expected)}; bad/duplicate entry {name!r}."
            )
        seen.add(name)
        factor = entry.get("capacity_factor")
        expected_factor = expected[name]
        if expected_factor is None:
            factor_ok = factor is None
        else:
            # Strict type: reject bool/int for a float capacity factor.
            factor_ok = type(factor) is float and factor == expected_factor
        if not factor_ok:
            raise BenchError(
                f"arm {arm_id} gpu_smoke_checklist capacity_factor for "
                f"{name!r} must be {expected_factor!r} "
                f"({'None' if expected_factor is None else 'a float'}), "
                f"got {factor!r}."
            )
        if entry.get("seed") != DEV_SEED or type(entry.get("seed")) is not int:
            raise BenchError(
                f"arm {arm_id} gate smoke runs on the reserved dev seed "
                f"{DEV_SEED} only."
            )
        entry_status = entry.get("status")
        if entry_status not in ("pending", "passed"):
            raise BenchError(
                f"arm {arm_id} gpu_smoke_checklist entry status must be "
                f"pending/passed, got {entry_status!r}."
            )
        if entry_status == "passed":
            ref = entry.get("evidence_ref")
            if not isinstance(ref, str) or not ref.strip():
                raise BenchError(
                    f"a passed {arm_id} gate smoke entry requires a "
                    "non-empty evidence_ref (run directory or artifact)."
                )
            passed_refs.append(ref.strip())
        elif entry.get("evidence_ref") is not None:
            raise BenchError(
                f"a pending {arm_id} gate smoke entry must not carry an "
                "evidence_ref; record the pass explicitly or leave it pending."
            )
    if seen != set(expected):
        raise BenchError(
            f"arm {arm_id} gpu_smoke_checklist is incomplete: missing "
            f"{sorted(set(expected) - seen)}."
        )
    if len(set(passed_refs)) != len(passed_refs):
        raise BenchError(
            f"arm {arm_id} gate evidence_ref values must be distinct per "
            "capacity condition; a duplicated reference does not evidence "
            "separate smoke runs."
        )
    all_passed = all(entry.get("status") == "passed" for entry in checklist)
    if status == "passed" and not all_passed:
        raise BenchError(
            f"arm {arm_id} gate_evidence claims passed but the GPU smoke "
            "checklist has pending entries; pending evidence is never a pass."
        )
    if gate_passed and not (status == "passed" and all_passed):
        raise BenchError(
            f"arm {arm_id} gate_passed=True requires passed gate evidence "
            "(GPU smoke on seed 999 at cf 0.75/disabled/1.0/1.25 with "
            "distinct evidence refs); the recorded evidence is still pending."
        )
    if status == "passed" and not gate_passed:
        raise BenchError(
            f"arm {arm_id} gate_evidence is passed but gate_passed is "
            "false; record the gate explicitly or keep the evidence pending."
        )
    return passed_refs


def _frozen_value_mismatch(actual: Any, expected: Any) -> bool:
    """Equality-frozen check with strict numeric types.

    ``1000.0 == 1000`` and ``True == 1`` in Python, so a plain ``!=``
    would accept a float/bool histogram_bins (or gain/coeff) as the
    frozen int/float. Numeric frozen values require the exact type.
    """
    if type(expected) in (int, float) and type(actual) is not type(expected):
        return True
    return actual != expected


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
    secondary_outcome: str = SECONDARY_OUTCOME
    supporting_metrics: tuple[str, ...] = SUPPORTING_METRICS
    evaluation_window: tuple[int, int] = EVALUATION_WINDOW
    plan_kind: str = PLAN_KIND_CONFIRMATORY  # "confirmatory" | "dev" (Step 2)
    seed_pairing: str = SEED_PAIRING_STATEMENT  # D8, equality-frozen
    eval_interval: int = EVAL_INTERVAL  # Step 4, equality-frozen
    eval_iters: int = EVAL_ITERS  # Step 4, equality-frozen
    eval_data_policy: str = EVAL_DATA_POLICY  # Step 4, equality-frozen
    learning_rate: float = LEARNING_RATE  # LR freeze, equality-frozen
    min_learning_rate: float = MIN_LEARNING_RATE  # LR freeze
    lr_warmup_iters: int = LR_WARMUP_ITERS  # LR freeze, equality-frozen
    lr_decay_iters: int = LR_DECAY_ITERS  # LR freeze, equality-frozen
    lr_decay_style: str = LR_DECAY_STYLE  # LR freeze, equality-frozen
    primary_alpha: float = PRIMARY_ALPHA  # Step 5, equality-frozen
    primary_hypothesis: str = PRIMARY_HYPOTHESIS  # Step 5, equality-frozen
    stopping_rule: str = ANTI_PEEKING_STATEMENT  # Step 6, equality-frozen
    num_attention_heads: int = NUM_ATTENTION_HEADS
    max_position_embeddings: int = MAX_POSITION_EMBEDDINGS
    ffn_hidden_size: int = FFN_HIDDEN_SIZE
    moe_ffn_hidden_size: int = MOE_FFN_HIDDEN_SIZE
    micro_batch_size: int = MICRO_BATCH_SIZE
    global_batch_size: int = GLOBAL_BATCH_SIZE
    train_iters: int = TRAIN_ITERS
    transformer_impl: str = TRANSFORMER_IMPL
    weight_decay: float = WEIGHT_DECAY
    clip_grad: float = CLIP_GRAD
    hidden_dropout: float = HIDDEN_DROPOUT
    attention_dropout: float = ATTENTION_DROPOUT
    adam_beta1: float = ADAM_BETA1
    adam_beta2: float = ADAM_BETA2
    adam_eps: float = ADAM_EPS
    init_method_std: float = INIT_METHOD_STD
    position_embedding_type: str = POSITION_EMBEDDING_TYPE
    moe_token_dispatcher_type: str = MOE_TOKEN_DISPATCHER_TYPE
    moe_token_drop_policy: str = MOE_TOKEN_DROP_POLICY
    log_interval: int = LOG_INTERVAL
    bootstrap_replicates: int = 10000
    bootstrap_seed: int = 0
    source_manifest_sha256: str | None = None
    source_manifest_name: str | None = None

    def validate(self) -> None:
        # Every malformed payload must surface as BenchError, never as a
        # leaked TypeError/AttributeError from a comparison or iteration
        # over a wrongly-typed field (raw dicts reach here via from_dict
        # and dataclasses.replace in tests/tools).
        if self.protocol_name != PROTOCOL_NAME:
            raise BenchError(f"protocol_name must be {PROTOCOL_NAME!r}.")
        if not isinstance(self.model, ModelConfig):
            raise BenchError("model must be a ModelConfig object.")
        for field_name in (
            "experts", "top_k", "moe_layers", "hidden_size", "sequence_length",
        ):
            value = getattr(self.model, field_name)
            if type(value) is not int or value < 1:
                raise BenchError(
                    f"model {field_name} must be a positive integer "
                    f"(strict int, not bool/float/str); got {value!r}."
                )
        if not (1 <= self.model.top_k <= self.model.experts):
            raise BenchError("model requires 1 <= top_k <= experts.")
        for field_name, value in (
            ("arm_ids", self.arm_ids),
            ("capacity_names", self.capacity_names),
            ("seeds", self.seeds),
            ("supporting_metrics", self.supporting_metrics),
            ("evaluation_window", self.evaluation_window),
        ):
            if isinstance(value, (str, bytes)) or not isinstance(
                value, (tuple, list)
            ):
                raise BenchError(
                    f"{field_name} must be a list/tuple; got {value!r}."
                )
        if not isinstance(self.arm_params, Mapping):
            raise BenchError("arm_params must be an object keyed by arm id.")
        if any(not isinstance(key, str) for key in self.arm_params):
            raise BenchError(
                f"arm_params keys must be arm-id strings; got "
                f"{list(self.arm_params)!r}."
            )
        if any(not isinstance(arm_id, str) for arm_id in self.arm_ids):
            raise BenchError(f"arm_ids must be strings; got {self.arm_ids!r}.")
        if any(not isinstance(name, str) for name in self.capacity_names):
            raise BenchError(
                f"capacity_names must be strings; got {self.capacity_names!r}."
            )
        for required in REQUIRED_ARMS:
            if required not in self.arm_ids:
                raise BenchError(
                    f"arm {required} is required by the design (control, matched "
                    "admitted arm, requested treatment)."
                )
        if len(set(self.arm_ids)) != len(self.arm_ids):
            raise BenchError("duplicate arm ids in the protocol.")
        if self.plan_kind not in PLAN_KINDS:
            raise BenchError(
                f"plan_kind must be one of {PLAN_KINDS}, got {self.plan_kind!r}."
            )
        if self.seed_pairing != SEED_PAIRING_STATEMENT:
            raise BenchError(
                "seed_pairing must equal the frozen D8 pairing statement: "
                f"{SEED_PAIRING_STATEMENT!r}."
            )
        gate_refs_seen: dict[str, str] = {}
        for arm_id in self.arm_ids:
            spec = ARM_BY_ID.get(arm_id)
            if spec is None:
                raise BenchError(f"unknown arm {arm_id!r}.")
            if arm_id not in self.arm_params:
                raise BenchError(
                    f"arm {arm_id} parameters are missing; absent contract "
                    "fields are never filled from frozen defaults."
                )
            params = self.arm_params[arm_id]
            if not isinstance(params, Mapping):
                raise BenchError(f"arm {arm_id} parameters must be an object.")
            allowed_keys = set(spec.default_params)
            if spec.requires_gate:
                allowed_keys.add("gate_passed")
            unknown_keys = set(params) - allowed_keys
            if unknown_keys:
                raise BenchError(
                    f"arm {arm_id} has unknown parameter keys "
                    f"{sorted(unknown_keys, key=repr)}; allowed keys are "
                    f"{sorted(allowed_keys, key=repr)}."
                )
            # Score space is equality-frozen for EVERY arm (Step 3): the
            # comparison never mixes sigmoid arms with softmax arms.
            if params.get("score_space") != SCORE_SPACE:
                raise BenchError(
                    f"arm {arm_id} score_space is frozen at {SCORE_SPACE!r}; "
                    f"got {params.get('score_space')!r}."
                )
            gate_passed = params.get("gate_passed", False)
            if type(gate_passed) is not bool:
                raise BenchError(f"arm {arm_id} gate_passed must be a boolean.")
            if spec.requires_gate:
                # Every gated arm, in dev plans too: explicit pending or
                # passed evidence; bare gate_passed is refused. Refs are
                # distinct within an arm and across arms: one smoke run
                # cannot evidence two methods.
                for ref in _validate_gate_evidence(
                    arm_id, params, gate_passed=gate_passed
                ):
                    if ref in gate_refs_seen:
                        raise BenchError(
                            f"gate evidence_ref {ref!r} is duplicated "
                            f"across arms {gate_refs_seen[ref]} and "
                            f"{arm_id}; refs must be distinct."
                        )
                    gate_refs_seen[ref] = arm_id
            if spec.requires_gate and not gate_passed:
                if self.plan_kind != PLAN_KIND_DEV:
                    raise BenchError(
                        f"arm {arm_id} ({spec.name}) has not passed its "
                        "method-admission gate; it cannot enter a "
                        "confirmatory plan (comparison design section 3). "
                        "A dev plan (plan_kind='dev', seed 999) may carry "
                        "it for the gate smoke itself."
                    )
            # Arm contracts are equality-frozen in dev plans too: the gate
            # smoke must exercise exactly the frozen method, not a variant.
            if arm_id in ("M0", "M1"):
                if params.get("expert_bias_mode") != EXPERT_BIAS_MEASUREMENT_ONLY:
                    raise BenchError(
                        f"arm {arm_id} expert_bias_mode is frozen at "
                        f"{EXPERT_BIAS_MEASUREMENT_ONLY!r} (zero-init bias "
                        "for telemetry, never updated)."
                    )
            if arm_id == "M1":
                expected_m1 = {
                    "aux_loss_coeff": AUX_LOSS_COEFF,
                    "load_balancing_type": "aux_loss",
                    "aux_loss_scope": AUX_LOSS_SCOPE,
                }
                mismatched = {
                    key: (params.get(key), value)
                    for key, value in expected_m1.items()
                    if _frozen_value_mismatch(params.get(key), value)
                }
                if mismatched:
                    raise BenchError(
                        "M1 gate requires the frozen Switch aux-loss "
                        f"contract (coeff {AUX_LOSS_COEFF}, per-microbatch "
                        f"scope); mismatches={mismatched}."
                    )
            if arm_id == "M4":
                expected = {
                    "implementation": "kimi_k3_global_histogram",
                    "algorithm_version": "kimi_k3_report_v2",
                    "score_space": SCORE_SPACE,
                    "bias_space": QB_BIAS_SPACE,
                    "mixture_weights": "unbiased_sigmoid_scores",
                    "aggregation_scope": "global_batch",
                    "reduction_group": "pinned_tp_dp_cp",
                    "cutoff": "top_k_plus_one_biased_score",
                    "required_bias_definition": (
                        "top_k_plus_one_biased_score_cutoff_minus_sigmoid_score"
                    ),
                    "tie_policy": "pinned_torch_topk",
                    "quantile_estimator": "pooled_histogram_linear_within_bin",
                    "rank_convention": "first_bin_cdf_at_least_ceil_target",
                    "padding_mask": "excluded_from_histogram",
                    "bias_centering": "zero_mean",
                    "update_interval": "global_training_step",
                    "histogram_bins": QB_HISTOGRAM_BINS,
                    "histogram_bounds": (
                        "current_bias_min_minus_1_to_current_bias_max_plus_1"
                    ),
                    "histogram_bin_width": (
                        "(bias_max_minus_bias_min_plus_2)_over_histogram_bins"
                    ),
                    "histogram_scope": "pooled_global_batch_tp_dp_cp",
                    "bias_init": "zero",
                }
                mismatched = {
                    key: (params.get(key), value)
                    for key, value in expected.items()
                    if _frozen_value_mismatch(params.get(key), value)
                }
                if mismatched:
                    raise BenchError(
                        "M4 gate requires the frozen Kimi QB contract "
                        f"(sigmoid bias space, pooled global histogram, "
                        f"{QB_HISTOGRAM_BINS} bins); mismatches={mismatched}."
                    )
            if arm_id == "M6":
                expected = {
                    "algorithm_version": "id_balancing_v2",
                    "input_signal": "requested",
                    "score_space": SCORE_SPACE,
                    "bias_space": QB_BIAS_SPACE,
                    "aggregation_scope": "global_training_step",
                    "reduction_group": "pinned_tp_dp_cp",
                    "error_definition": "(mean_count_minus_count)_over_mean_count",
                    "derivative_gate": "previous_error_times_delta_positive",
                    "bias_centering": "zero_mean",
                    "empty_batch": "preserve_state",
                    "update_interval": "global_training_step",
                    "integral_gain": ID_INTEGRAL_GAIN,
                    "derivative_gain": ID_DERIVATIVE_GAIN,
                    "bias_init": "zero",
                    "previous_error_init": "zero",
                    "checkpoint_state": "persistent_previous_error_buffer_fp32",
                }
                mismatched = {
                    key: (params.get(key), value)
                    for key, value in expected.items()
                    if _frozen_value_mismatch(params.get(key), value)
                }
                if mismatched:
                    raise BenchError(
                        "M6-R gate requires the frozen requested-signal "
                        f"contract (Ki=Kd={ID_INTEGRAL_GAIN} in sigmoid "
                        f"score space); mismatches={mismatched}."
                    )
        # M2/M3 bias contract is equality-frozen (not merely identical to
        # each other): rate 0.001, zero init, strict float type.
        for arm_id in (MATCHED_ARM, PRIMARY_ARM):
            params = self.arm_params[arm_id]
            rate = params.get("bias_update_rate")
            if type(rate) is not float or rate != BIAS_UPDATE_RATE:
                raise BenchError(
                    f"arm {arm_id} bias_update_rate is frozen at "
                    f"{BIAS_UPDATE_RATE} (a float); got {rate!r}."
                )
            if params.get("bias_init") != BIAS_INIT:
                raise BenchError(
                    f"arm {arm_id} bias_init is frozen at {BIAS_INIT!r}; "
                    f"got {params.get('bias_init')!r}."
                )
        # The matched pair must share parameters exactly.
        if self.arm_params.get(MATCHED_ARM) != self.arm_params.get(PRIMARY_ARM):
            raise BenchError(
                f"{MATCHED_ARM} and {PRIMARY_ARM} parameters must be identical: "
                "the intervention is only the count signal."
            )
        unknown_params = set(self.arm_params) - set(self.arm_ids)
        if unknown_params:
            raise BenchError(
                "parameters given for unknown arms: "
                f"{sorted(unknown_params, key=repr)}."
            )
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
        if any(type(seed) is not int or seed < 0 for seed in self.seeds):
            raise BenchError("seeds must be nonnegative integers.")
        if len(set(self.seeds)) != len(self.seeds):
            raise BenchError("seeds must be unique.")
        if self.plan_kind == PLAN_KIND_CONFIRMATORY and DEV_SEED in self.seeds:
            raise BenchError(
                f"seed {DEV_SEED} is reserved for development; a "
                "confirmatory plan must not contain it. Use "
                "plan_kind='dev' for seed-999 smoke/development plans."
            )
        if self.plan_kind == PLAN_KIND_DEV and tuple(self.seeds) != (DEV_SEED,):
            raise BenchError(
                f"a dev plan uses the reserved dev seed only: seeds must "
                f"be ({DEV_SEED},), got {tuple(self.seeds)}."
            )
        if self.seed_provenance not in ("dev-default", "power-calculated"):
            raise BenchError(
                "seed_provenance must be 'dev-default' or 'power-calculated'."
            )
        if self.token_budget is not None and (
            type(self.token_budget) is not int or self.token_budget < 1
        ):
            raise BenchError(
                "token_budget must be null or a positive integer "
                f"(strict int, not bool/float/str); got {self.token_budget!r}."
            )
        if (
            self.token_budget is not None
            and self.token_budget < self.model.sequence_length
        ):
            # Sanity floor: the budget must cover at least one full
            # sequence (train_samples = token_budget // sequence_length
            # would otherwise be 0 and no global batch could ever run).
            raise BenchError(
                f"token_budget {self.token_budget} is below one sequence "
                f"({self.model.sequence_length} tokens); it cannot form "
                "even a single training sample/global batch."
            )
        if self.data_manifest_sha256 is not None and not (
            isinstance(self.data_manifest_sha256, str)
            and len(self.data_manifest_sha256) == 64
            and all(c in "0123456789abcdef" for c in self.data_manifest_sha256)
        ):
            raise BenchError(
                "data_manifest_sha256 must be null or a 64-character "
                f"lowercase sha256 hex digest; got {self.data_manifest_sha256!r}."
            )
        if type(self.bootstrap_replicates) is not int or (
            self.bootstrap_replicates < 100
        ):
            raise BenchError(
                "bootstrap_replicates must be a strict integer >= 100 "
                f"(not bool/float/str); got {self.bootstrap_replicates!r}."
            )
        if type(self.bootstrap_seed) is not int or self.bootstrap_seed < 0:
            raise BenchError(
                "bootstrap_seed must be a nonnegative strict integer "
                f"(not bool/float/str); got {self.bootstrap_seed!r}."
            )
        if self.primary_outcome != PRIMARY_OUTCOME:
            raise BenchError(
                f"primary_outcome must be {PRIMARY_OUTCOME!r} (Step 1 freeze); "
                f"got {self.primary_outcome!r}."
            )
        if self.secondary_outcome != SECONDARY_OUTCOME:
            raise BenchError(f"secondary_outcome must be {SECONDARY_OUTCOME!r}.")
        if tuple(self.supporting_metrics) != SUPPORTING_METRICS:
            raise BenchError(
                "supporting_metrics must equal the frozen Step 1 metric set "
                f"{SUPPORTING_METRICS}."
            )
        if tuple(self.evaluation_window) != EVALUATION_WINDOW or any(
            type(v) is not int for v in self.evaluation_window
        ):
            raise BenchError(
                f"evaluation_window is frozen at {EVALUATION_WINDOW} "
                f"(Step 1); got {self.evaluation_window!r}."
            )
        # Steps 4-6 + LR freezes, strict types (50.0/True must not pass).
        for field_name, expected in (
            ("eval_interval", EVAL_INTERVAL),
            ("eval_iters", EVAL_ITERS),
            ("eval_data_policy", EVAL_DATA_POLICY),
            ("learning_rate", LEARNING_RATE),
            ("min_learning_rate", MIN_LEARNING_RATE),
            ("lr_warmup_iters", LR_WARMUP_ITERS),
            ("lr_decay_iters", LR_DECAY_ITERS),
            ("lr_decay_style", LR_DECAY_STYLE),
            ("primary_alpha", PRIMARY_ALPHA),
            ("primary_hypothesis", PRIMARY_HYPOTHESIS),
            ("stopping_rule", ANTI_PEEKING_STATEMENT),
            ("num_attention_heads", NUM_ATTENTION_HEADS),
            ("max_position_embeddings", MAX_POSITION_EMBEDDINGS),
            ("ffn_hidden_size", FFN_HIDDEN_SIZE),
            ("moe_ffn_hidden_size", MOE_FFN_HIDDEN_SIZE),
            ("micro_batch_size", MICRO_BATCH_SIZE),
            ("global_batch_size", GLOBAL_BATCH_SIZE),
            ("train_iters", TRAIN_ITERS),
            ("transformer_impl", TRANSFORMER_IMPL),
            ("weight_decay", WEIGHT_DECAY),
            ("clip_grad", CLIP_GRAD),
            ("hidden_dropout", HIDDEN_DROPOUT),
            ("attention_dropout", ATTENTION_DROPOUT),
            ("adam_beta1", ADAM_BETA1),
            ("adam_beta2", ADAM_BETA2),
            ("adam_eps", ADAM_EPS),
            ("init_method_std", INIT_METHOD_STD),
            ("position_embedding_type", POSITION_EMBEDDING_TYPE),
            ("moe_token_dispatcher_type", MOE_TOKEN_DISPATCHER_TYPE),
            ("moe_token_drop_policy", MOE_TOKEN_DROP_POLICY),
            ("log_interval", LOG_INTERVAL),
        ):
            actual = getattr(self, field_name)
            if _frozen_value_mismatch(actual, expected):
                raise BenchError(
                    f"{field_name} is frozen at {expected!r} "
                    f"(Steps 4-6 / LR freeze); got {actual!r}."
                )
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
        """Confirmatory-complete: the full frozen design, nothing subset.

        Requires ALL of: confirmatory plan kind; exactly the frozen seed
        set ``CONFIRMATORY_SEEDS``; all four capacity conditions
        (disabled, 1.25, 1.0, 0.75); a positive-integer token budget; a
        sha256-hex data-manifest digest; power-calculated seed
        provenance; and a protocol that validates (which equality-
        freezes the M2/M3 bias contract and every gated arm's evidence).
        Subset plans may exist for smokes/wiring, but are never complete
        and never confirmatory-complete; a dev plan is never complete.
        """
        try:
            self.validate()
        except (BenchError, TypeError, ValueError, AttributeError, KeyError):
            # Malformed types are never complete; validate() is
            # written to raise BenchError, this is the fail-closed net.
            return False
        return (
            self.plan_kind == PLAN_KIND_CONFIRMATORY
            and set(self.seeds) == set(CONFIRMATORY_SEEDS)
            and len(self.seeds) == len(CONFIRMATORY_SEEDS)
            and set(self.capacity_names)
            == {condition.name for condition in CAPACITY_CONDITIONS}
            and len(self.capacity_names) == len(CAPACITY_CONDITIONS)
            and type(self.token_budget) is int
            and self.token_budget >= 1
            and self.data_manifest_sha256 is not None
            and self.seed_provenance == "power-calculated"
        )

    def to_dict(self) -> dict:
        payload = dataclasses.asdict(self)
        # Serialized form is JSON-shaped: sequence fields are lists,
        # matching from_dict's list-only contract (dataclass fields
        # themselves stay tuples). Canonical-JSON hashing is
        # unaffected (tuples already serialized as arrays).
        for field_name in (
            "arm_ids",
            "capacity_names",
            "seeds",
            "supporting_metrics",
            "evaluation_window",
        ):
            value = payload.get(field_name)
            if isinstance(value, tuple):
                payload[field_name] = list(value)
        return payload

    @classmethod
    def from_dict(cls, obj: Mapping[str, Any]) -> ExperimentProtocol:
        return _protocol_from_dict(obj)


def _protocol_from_dict(obj: Mapping[str, Any]) -> ExperimentProtocol:
    if not isinstance(obj, Mapping):
        raise BenchError(
            f"ExperimentProtocol payload must be an object; got {obj!r}."
        )
    # Serialized sequence fields are list-only: a string would
    # iterate into characters, a dict into keys, and a tuple is not
    # the JSON form to_dict emits. Reject before any conversion or
    # legacy migration touches them.
    for field_name in (
        "arm_ids",
        "capacity_names",
        "seeds",
        "supporting_metrics",
        "evaluation_window",
    ):
        if field_name in obj and type(obj[field_name]) is not list:
            raise BenchError(
                f"ExperimentProtocol.{field_name} must be a list in "
                f"the serialized protocol; got {obj[field_name]!r}."
            )
    if "arm_params" in obj and not isinstance(obj["arm_params"], Mapping):
        raise BenchError("ExperimentProtocol.arm_params must be an object.")
    expected = {f.name for f in dataclasses.fields(ExperimentProtocol)}
    optional_source_fields = {"source_manifest_sha256", "source_manifest_name"}
    unknown = set(obj) - expected
    legacy_optional = {
        "secondary_outcome",
        "supporting_metrics",
        "evaluation_window",
        "plan_kind",
        "seed_pairing",
        # Steps 4-6 fields: pre-freeze plans migrate to the frozen
        # values (raw payload is hash-checked in load_plan first, so
        # an edited legacy plan still rejects).
        "eval_interval",
        "eval_iters",
        "eval_data_policy",
        # LR-freeze fields: pre-freeze plans migrate to the frozen
        # schedule (same raw-hash guard as the Step 4-6 fields).
        "learning_rate",
        "min_learning_rate",
        "lr_warmup_iters",
        "lr_decay_iters",
        "lr_decay_style",
        "primary_alpha",
        "primary_hypothesis",
        "stopping_rule",
        # Builder-completeness fields: pre-freeze plans migrate to the
        # frozen winner/paper config (same raw-hash guard).
        "num_attention_heads", "max_position_embeddings",
        "ffn_hidden_size", "moe_ffn_hidden_size", "micro_batch_size",
        "global_batch_size", "train_iters", "transformer_impl",
        "weight_decay", "clip_grad", "hidden_dropout",
        "attention_dropout", "adam_beta1", "adam_beta2", "adam_eps",
        "init_method_std", "position_embedding_type",
        "moe_token_dispatcher_type", "moe_token_drop_policy",
        "log_interval",
    }
    missing = expected - set(obj) - legacy_optional - optional_source_fields
    if unknown or missing:
        raise BenchError(
            f"ExperimentProtocol: unknown keys {sorted(unknown, key=repr)}, "
            f"missing {sorted(missing, key=repr)}."
        )
    payload = dict(obj)
    # Backward compatibility: pre-Step-1 plans lack the outcome-hierarchy
    # fields and carry the old NLL primary. Migrate explicitly.
    # load_plan hash-checks the RAW legacy payload before migration, so
    # unedited legacy plans load and edited ones are rejected.
    payload.setdefault("secondary_outcome", SECONDARY_OUTCOME)
    payload.setdefault("supporting_metrics", SUPPORTING_METRICS)
    payload.setdefault("evaluation_window", EVALUATION_WINDOW)
    if payload.get("primary_outcome") == "validation_nll_at_fixed_token_budget":
        payload["primary_outcome"] = PRIMARY_OUTCOME
    # Step 2 migration: pre-Step-2 plans have no plan_kind/seed_pairing.
    # A legacy plan containing the now-reserved dev seed migrates to an
    # explicitly marked dev plan (its outcomes stay out of confirmatory
    # estimates); any other legacy plan migrates to confirmatory.
    if "plan_kind" not in payload:
        legacy_seeds = payload.get("seeds") or ()
        payload["plan_kind"] = (
            PLAN_KIND_DEV if DEV_SEED in legacy_seeds else PLAN_KIND_CONFIRMATORY
        )
    payload.setdefault("seed_pairing", SEED_PAIRING_STATEMENT)
    # NO arm-parameter migration: absent/None contract fields are never
    # filled from frozen defaults — not for gated arms, not for
    # score_space/expert_bias_mode, not for the M2/M3 bias contract.
    # Filling them would manufacture compliance the legacy plan never
    # recorded. A legacy gated/confirmatory payload missing contract
    # fields therefore fails validate() explicitly (callers validate
    # after from_dict; load_plan always does).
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
                f"ExperimentProtocol.model: unknown keys "
                f"{sorted(model_keys - model_fields, key=repr)}, "
                f"missing keys {sorted(model_fields - model_keys, key=repr)}."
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
        payload["supporting_metrics"] = tuple(payload["supporting_metrics"])
        payload["evaluation_window"] = tuple(payload["evaluation_window"])
        return ExperimentProtocol(**payload)
    except BenchError:
        raise
    except (TypeError, KeyError, ValueError) as exc:
        raise BenchError(f"ExperimentProtocol payload is malformed: {exc}") from exc


def default_protocol(
    *,
    seeds: tuple[int, ...] | None = None,
    plan_kind: str = PLAN_KIND_CONFIRMATORY,
    arm_ids: tuple[str, ...] | None = None,
    capacity_names: tuple[str, ...] | None = None,
    token_budget: int | None = None,
    data_manifest_sha256: str | None = None,
    seed_provenance: str | None = None,
    bootstrap_replicates: int | None = None,
    bootstrap_seed: int | None = None,
    gated_arms: tuple[str, ...] = (),
    gate_evidence: Mapping[str, Mapping[str, Any]] | None = None,
) -> ExperimentProtocol:
    """Build a plan protocol from the versioned JSON source of truth.

    Seeds default to the single frozen source (mirrored in benchmark_protocol.json, cross-validated at load): ``CONFIRMATORY_SEEDS`` for a
    confirmatory plan, ``(DEV_SEED,)`` for an explicitly marked dev plan.

    The default arm lineup is the UNGATED arms only (M0, M2, M3): gated
    arms cannot enter a confirmatory plan until their method-admission
    gate is recorded as passed, so a default that included them could
    never validate (and ``bench plan`` with no ``--arms`` could never
    produce a plan). A dev plan may carry gated arms before their gate
    passes — that is how the gate smoke itself is run — and is never
    complete. ``gated_arms`` sets the serialized ``gate_passed`` status;
    for EVERY gated arm validate() additionally requires passed
    ``gate_evidence`` (the seed-999 GPU smoke checklist with distinct
    evidence refs), so no gate can be recorded on pending evidence or
    as a bare self-declaration.
    """
    # Malformed constructor inputs raise BenchError, never a leaked
    # TypeError/KeyError from tuple()/dict indexing below.
    for field_name, value in (
        ("seeds", seeds),
        ("arm_ids", arm_ids),
        ("capacity_names", capacity_names),
        ("gated_arms", gated_arms),
    ):
        if value is not None and (
            isinstance(value, (str, bytes))
            or not isinstance(value, (tuple, list))
        ):
            raise BenchError(
                f"default_protocol {field_name} must be a tuple/list; "
                f"got {value!r}."
            )
    if gate_evidence is not None and not isinstance(gate_evidence, Mapping):
        raise BenchError("default_protocol gate_evidence must be an object.")
    _ensure_protocol_source_unchanged()
    definition = PROTOCOL_DEFINITION
    defaults = definition["defaults"]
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
    if seeds is None:
        seeds = (DEV_SEED,) if plan_kind == PLAN_KIND_DEV else CONFIRMATORY_SEEDS
    if arm_ids is None:
        arm_ids = tuple(spec.id for spec in ARM_SPECS if not spec.requires_gate)
    for arm_id in arm_ids:
        if not isinstance(arm_id, str) or arm_id not in ARM_BY_ID:
            raise BenchError(f"unknown arm {arm_id!r}.")
    for name in capacity_names:
        if not isinstance(name, str):
            raise BenchError(f"capacity_names must be strings; got {name!r}.")
    arm_params = {
        arm_id: copy.deepcopy(dict(ARM_BY_ID[arm_id].default_params))
        for arm_id in arm_ids
    }
    for arm_id, evidence in (gate_evidence or {}).items():
        if not isinstance(arm_id, str):
            raise BenchError(
                f"gate_evidence keys must be arm-id strings; got {arm_id!r}."
            )
        if not isinstance(evidence, Mapping):
            raise BenchError(
                f"gate evidence for arm {arm_id!r} must be an object."
            )
        if arm_id not in arm_params or not ARM_BY_ID[arm_id].requires_gate:
            raise BenchError(
                f"cannot record gate evidence for unknown/ungated arm {arm_id!r}."
            )
        arm_params[arm_id]["gate_evidence"] = copy.deepcopy(dict(evidence))
    for arm_id in gated_arms:
        # Element type first: an unhashable/non-string element must
        # surface as BenchError, never a leaked TypeError from the
        # membership test below.
        if not isinstance(arm_id, str):
            raise BenchError(
                f"gated_arms must be arm-id strings; got {arm_id!r}."
            )
        if arm_id not in arm_params or not ARM_BY_ID[arm_id].requires_gate:
            raise BenchError(
                f"cannot record a gate for unknown/ungated arm {arm_id!r}."
            )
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
        primary_outcome=PRIMARY_OUTCOME,
        plan_kind=plan_kind,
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
    def from_dict(cls, obj: Mapping[str, Any]) -> RunCell:
        if not isinstance(obj, Mapping):
            raise BenchError(f"RunCell payload must be an object; got {obj!r}.")
        try:
            cell = cls(**obj)
        except TypeError as exc:
            raise BenchError(f"RunCell payload is malformed: {exc}") from exc
        if type(cell.seed) is not int or cell.seed < 0:
            raise BenchError("RunCell seed must be a nonnegative integer.")
        if not isinstance(cell.cell_id, str) or not cell.cell_id:
            raise BenchError("RunCell cell_id must be a non-empty string.")
        if not isinstance(cell.arm_id, str) or cell.arm_id not in ARM_BY_ID:
            raise BenchError(f"RunCell arm_id {cell.arm_id!r} is unknown.")
        condition = (
            CAPACITY_BY_NAME.get(cell.capacity_name)
            if isinstance(cell.capacity_name, str)
            else None
        )
        if condition is None:
            raise BenchError(
                f"RunCell capacity_name {cell.capacity_name!r} is unknown."
            )
        # Strict type: reject bool/int for a float capacity factor.
        if condition.factor is None:
            factor_ok = cell.capacity_factor is None
        else:
            factor_ok = (
                type(cell.capacity_factor) is float
                and cell.capacity_factor == condition.factor
            )
        if not factor_ok:
            raise BenchError(
                f"RunCell capacity_factor for {cell.capacity_name!r} must "
                f"be {condition.factor!r}, got {cell.capacity_factor!r}."
            )
        expected_primary = (
            cell.arm_id in (PRIMARY_ARM, MATCHED_ARM)
            and condition.factor == PRIMARY_CAPACITY
        )
        if type(cell.is_primary_cell) is not bool or (
            cell.is_primary_cell != expected_primary
        ):
            raise BenchError(
                "RunCell is_primary_cell disagrees with its arm/capacity."
            )
        return cell


def plan_matrix(
    protocol: ExperimentProtocol, *, protocol_hash: str | None = None
) -> tuple[RunCell, ...]:
    """Deterministically expand the protocol into run cells.

    Cell identity is the sha256 of (protocol hash, arm, capacity, seed),
    truncated to 16 hex chars: the same protocol always produces the same
    cells, on every machine, in the same order.
    """
    if not isinstance(protocol, ExperimentProtocol):
        raise BenchError(
            f"plan_matrix requires an ExperimentProtocol; got {protocol!r}."
        )
    # No full validate() here: legacy-plan reconstruction expands a
    # protocol that load_plan will then reject. Only the structural
    # types expansion itself consumes are guarded, as BenchError.
    for field_name in ("arm_ids", "capacity_names", "seeds"):
        value = getattr(protocol, field_name)
        if isinstance(value, (str, bytes)) or not isinstance(
            value, (tuple, list)
        ):
            raise BenchError(
                f"protocol {field_name} must be a list/tuple; got {value!r}."
            )
    for name in protocol.capacity_names:
        if not isinstance(name, str) or name not in CAPACITY_BY_NAME:
            raise BenchError(f"unknown capacity condition {name!r}.")
    # Element validation for the other two expansion axes, same
    # fail-closed rule: unknown/non-string arms and non-strict-int
    # seeds (bool/float/str/list/None, negative) must not expand into
    # cells whose identities launder a malformed protocol.
    for arm_id in protocol.arm_ids:
        if not isinstance(arm_id, str) or arm_id not in ARM_BY_ID:
            raise BenchError(f"unknown arm {arm_id!r}.")
    for seed in protocol.seeds:
        if type(seed) is not int or seed < 0:
            raise BenchError(
                "seeds must be nonnegative strict integers "
                f"(not bool/float/str); got {seed!r}."
            )
    if protocol_hash is None:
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
    """Write the reviewable plan; refuses to overwrite an existing plan.

    The plan file is input design (source of truth) only. Completeness
    is validator output, derived from the protocol at load time; it is
    never stored in the file, so a plan can never assert its own
    completeness.
    """
    if not isinstance(protocol, ExperimentProtocol):
        raise BenchError(
            f"write_plan requires an ExperimentProtocol; got {protocol!r}."
        )
    protocol.validate()
    cells = plan_matrix(protocol)
    plan = {
        # Explicit top-level marking: a dev plan is visibly dev without
        # opening the protocol payload; load_plan cross-checks it.
        "plan_kind": protocol.plan_kind,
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
        "plan written: %d cells (%s)", len(cells), "complete" if protocol.complete else "incomplete"
    )
    return plan


def load_plan(path) -> dict:
    """Load a plan and re-derive its matrix to verify determinism."""
    _ensure_protocol_source_unchanged()
    plan = jsonlio.read_json(path)
    if not isinstance(plan, Mapping):
        raise BenchError(f"plan at {path} must be a JSON object.")
    for required in ("protocol", "protocol_hash", "cells", "cell_count"):
        if required not in plan:
            raise BenchError(f"plan at {path} is missing {required!r}.")
    if not isinstance(plan["protocol"], Mapping):
        raise BenchError(f"plan at {path} protocol must be an object.")
    if not isinstance(plan["protocol_hash"], str):
        raise BenchError(f"plan at {path} protocol_hash must be a string.")
    if type(plan["cells"]) is not list:
        raise BenchError(f"plan at {path} cells must be a list.")
    if type(plan["cell_count"]) is not int:
        raise BenchError(f"plan at {path} cell_count must be an integer.")
    # Hash-check the RAW payload first: a legacy (pre-Step-1) plan's stored
    # hash covers its legacy protocol dict, so it must verify before the
    # outcome-hierarchy migration rewrites fields. Edited payloads of any
    # vintage fail here.
    raw_hash = hashing.sha256_text(jsonlio.dumps_json_canonical(plan["protocol"]))
    if raw_hash != plan["protocol_hash"]:
        raise BenchError(
            "plan protocol hash does not match its protocol payload; the plan "
            "file was edited or is corrupt."
        )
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
    source = plan.get("protocol_source")
    expected_source = (
        {
            "name": protocol.source_manifest_name,
            "sha256": protocol.source_manifest_sha256,
        }
        if protocol.source_manifest_sha256 is not None
        else None
    )
    if source != expected_source:
        raise BenchError("plan protocol_source does not match its protocol payload.")
    protocol.validate()
    if "plan_kind" in plan and plan["plan_kind"] != protocol.plan_kind:
        raise BenchError(
            "plan plan_kind marking disagrees with its protocol payload; "
            "the plan file was edited or is corrupt."
        )
    # Cells were expanded under the stored (possibly legacy) protocol hash.
    recomputed_cells = plan_matrix(protocol, protocol_hash=plan["protocol_hash"])
    stored_cells = [RunCell.from_dict(cell) for cell in plan["cells"]]
    if stored_cells != list(recomputed_cells):
        raise BenchError(
            "plan cells differ from the deterministic re-expansion; the plan "
            "file was edited or is corrupt."
        )
    if plan["cell_count"] != len(stored_cells):
        raise BenchError("plan cell_count disagrees with the cells list.")
    # Legacy plan files stored a "complete" claim. It is never trusted:
    # cross-check it against the derived value and reject any mismatch
    # (a forged complete=true must not load). New plan files omit the
    # key entirely; completeness is validator output, not plan input.
    if "complete" in plan and plan["complete"] is not protocol.complete:
        raise BenchError(
            f"plan claims complete={plan['complete']!r} but the protocol "
            f"derives complete={protocol.complete}; completeness cannot "
            "be asserted in the plan file."
        )
    plan = dict(plan)
    plan["protocol"] = protocol.to_dict()
    plan["plan_kind"] = protocol.plan_kind
    # In-memory only, for existing consumers (analysis/preflight):
    # the derived validator verdict, never a stored claim.
    plan["complete"] = protocol.complete
    return plan
