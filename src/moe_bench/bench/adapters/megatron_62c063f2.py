"""Version-guarded feedback controllers for pinned Megatron-Core
pinned revision ``62c063f2b731b57b1c2031b2b4f4c6a769271ccb``.

Clean-room implementation of the benchmark protocol's controller hooks
(protocol sections 2 and 4.1). It instruments the pinned ``TopKRouter`` call
path for pre-drop requested and post-drop admitted assignments, and replaces
the finalizer's global-batch bias update for the signed-feedback, Kimi QB,
and ID controller arms. The M2/M3 matched pair still differs only in the
count vector entering the otherwise identical signed-bias update.

Differences from the archived exploratory adapter (``experiments/
megatron_feedback/``), which this module deliberately does not import:

* every telemetry row is validated against the versioned bench schema
  (``moe_bench.bench.telemetry``) with mass-balance invariants enforced at
  write time;
* the no-drop negative-control identity (protocol H4) is asserted at write
  time for arms that record requested counts: with dropping disabled the
  pre-drop and post-drop maps must coincide;
* the arm configuration is a typed, validated dataclass parsed from the
  environment (``MOE_BENCH_*``), not loose string reads;
* the checkout guard chains the patch verifier and the Gate-1 source audit
  before any hook is installed;
* layer identity is normalized here, at the adapter boundary: the pinned
  Megatron ``layer_number`` is 1-indexed (transformer_layer.py states it
  explicitly; routers receive it via ``set_layer_number``), while bench
  telemetry/analysis/metrics ``layer_id`` is 0-indexed
  (``0..moe_layers-1``). The adapter emits ``layer_number - 1`` and
  fail-closes on a missing/non-integer/<1 ``layer_number`` rather than
  defaulting to layer 0 (which would silently merge layers);
* every row records ``capacity_rows`` (schema v3): token rows per router
  call, in call order, including padding — the exact basis of the
  pinned per-call capacity formula, accumulated alongside the capacity
  counts themselves.

Megatron's router and training-finalization internals are not a stable
plugin API. This module targets exactly one commit; a different revision
gets a new adapter module.
"""

from __future__ import annotations

import atexit
import contextvars
import importlib
import logging
import math
import os
import sys
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from moe_bench.bench.adapters.patch import PINNED_MEGATRON_COMMIT, verify_checkout
from moe_bench.bench.adapters.source_audit import audit_pinned_source, gate_audit
from moe_bench.bench.controllers.id_balancing import update_id_bias
from moe_bench.bench.controllers.quantile_balancing import (
    estimate_qb_bias,
    routing_scores_and_histogram,
)
from moe_bench.bench.pairing import (
    PAIRING_FILENAME_PREFIX,
    hash_first_batch,
    hash_initial_weights,
    pairing_record,
    write_pairing_record,
)
from moe_bench.bench.protocol import (
    AUX_LOSS_COEFF,
    BIAS_UPDATE_RATE,
    DEV_SEED,
    ID_DERIVATIVE_GAIN,
    ID_INTEGRAL_GAIN,
    PLAN_KIND_CONFIRMATORY,
    PLAN_KIND_DEV,
    PLAN_KINDS,
    QB_HISTOGRAM_BINS,
    SCORE_SPACE,
)
from moe_bench.bench.telemetry import (
    RoutingTelemetryWriter,
    make_record,
    validate_record,
)
from moe_bench.data import hashing
from moe_bench.data.errors import BenchError

logger = logging.getLogger(__name__)

ARMS = ("requested", "admitted", "none", "aux_loss", "qb", "id_requested")
CONTROLLER_ARMS = ("requested", "admitted", "qb", "id_requested")
# Requested counts are captured for MEASUREMENT on every arm (Step 1:
# balance metrics are computed on requested counts for all arms). This
# does not change any controller's input signal: M2 still updates from
# admitted counts only; the recorded requested vector is never fed back.
REQUEST_CAPTURE_ARMS = ARMS
CONTROLLER_INPUT_ARMS = ("requested", "qb", "id_requested")
SCOPES = ("global", "local")
# Timing-only runs are deliberately outside the frozen protocol plan kinds.
# They may use only the dev seed and its two non-confirmatory neighbours, and
# their runtime record is labelled non-evidence so a short scheduling probe
# can never be mistaken for a Wave 0 gate smoke or a confirmatory cell.
PLAN_KIND_TIMING = "timing"
TIMING_SEEDS = (DEV_SEED - 1, DEV_SEED, DEV_SEED + 1)

_ACTIVE_ROUTER: contextvars.ContextVar[tuple[Any, torch.Tensor | None] | None] = (
    contextvars.ContextVar("moe_bench_active_router", default=None)
)
_INSTALLED = False
_MODULES: weakref.WeakSet[Any] = weakref.WeakSet()


@dataclass(frozen=True)
class AdapterConfig:
    """Typed run contract for one adapter process (parsed from the env)."""

    arm: str
    scope: str
    telemetry_dir: Path
    run_id: str
    seed: int
    qb_histogram_bins: int | None = None
    id_integral_gain: float | None = None
    id_derivative_gain: float | None = None
    plan_kind: str = PLAN_KIND_CONFIRMATORY
    aux_loss_coeff: float | None = None
    timing_only: bool = False

    @property
    def capture_requested(self) -> bool:
        """Whether pre-drop assignment counts are retained for this arm.

        Measurement capture for every arm; controller input is decided
        separately (CONTROLLER_INPUT_ARMS). M2's update still consumes
        admitted counts only.
        """
        return self.arm in REQUEST_CAPTURE_ARMS

    def validate(self) -> None:
        if self.arm not in ARMS:
            raise BenchError(f"arm must be one of {ARMS}, got {self.arm!r}.")
        if self.arm in CONTROLLER_ARMS and self.scope not in SCOPES:
            raise BenchError(f"scope must be one of {SCOPES}, got {self.scope!r}.")
        if self.arm in ("qb", "id_requested") and self.scope != "global":
            raise BenchError(
                f"arm {self.arm!r} currently aggregates globally and cannot be labeled local."
            )
        if self.arm not in CONTROLLER_ARMS and self.scope != "global":
            raise BenchError(
                f"arm {self.arm!r} runs no controller; scope must be 'global'."
            )
        if type(self.seed) is not int or self.seed < 0:
            raise BenchError("seed must be a nonnegative integer.")
        if type(self.timing_only) is not bool:
            raise BenchError("timing_only must be a boolean.")
        if self.plan_kind not in (*PLAN_KINDS, PLAN_KIND_TIMING):
            raise BenchError(
                f"plan_kind must be one of {(*PLAN_KINDS, PLAN_KIND_TIMING)}, "
                f"got {self.plan_kind!r}."
            )
        if self.plan_kind == PLAN_KIND_TIMING:
            if not self.timing_only:
                raise BenchError(
                    "timing plan_kind requires MOE_BENCH_TIMING_ONLY=1."
                )
            if self.seed not in TIMING_SEEDS:
                raise BenchError(
                    f"timing runs use non-confirmatory seeds {TIMING_SEEDS} "
                    f"only; got seed {self.seed}."
                )
            if not isinstance(self.run_id, str) or not self.run_id.startswith(
                "timing-"
            ):
                raise BenchError(
                    "timing run_id must start with 'timing-' so timing "
                    "artifacts cannot be mistaken for protocol runs."
                )
        elif self.timing_only:
            raise BenchError(
                "MOE_BENCH_TIMING_ONLY=1 is only valid with plan_kind 'timing'."
            )
        if self.plan_kind == PLAN_KIND_CONFIRMATORY and self.seed == DEV_SEED:
            raise BenchError(
                f"seed {DEV_SEED} is reserved for development; refusing to "
                "run it under a confirmatory plan."
            )
        if self.plan_kind == PLAN_KIND_DEV and self.seed != DEV_SEED:
            raise BenchError(
                f"a dev plan uses seed {DEV_SEED} only; got seed {self.seed}."
            )
        if self.arm == "aux_loss":
            if self.aux_loss_coeff != AUX_LOSS_COEFF or type(
                self.aux_loss_coeff
            ) is bool:
                raise BenchError(
                    f"M1 aux_loss requires the frozen coeff {AUX_LOSS_COEFF} "
                    f"(MOE_BENCH_AUX_LOSS_COEFF); got {self.aux_loss_coeff!r}. "
                    "Without it M1 would be an unlabeled copy of M0."
                )
        elif self.aux_loss_coeff is not None:
            raise BenchError(
                "MOE_BENCH_AUX_LOSS_COEFF is only valid for the aux_loss arm."
            )
        if not self.run_id:
            raise BenchError("run_id must be a non-empty string.")
        # Frozen method constants (Step 3): the adapter refuses any
        # other values, and stray gain/bin settings on other arms are
        # rejected rather than silently ignored.
        if self.arm == "qb":
            if (
                type(self.qb_histogram_bins) is not int
                or self.qb_histogram_bins != QB_HISTOGRAM_BINS
            ):
                raise BenchError(
                    f"QB histogram bins are frozen at {QB_HISTOGRAM_BINS} "
                    f"(MOE_BENCH_QB_HISTOGRAM_BINS); got "
                    f"{self.qb_histogram_bins!r}."
                )
        elif self.qb_histogram_bins is not None:
            raise BenchError(
                "MOE_BENCH_QB_HISTOGRAM_BINS is only valid for the qb arm."
            )
        if self.arm == "id_requested":
            if (
                type(self.id_integral_gain) is not float
                or self.id_integral_gain != ID_INTEGRAL_GAIN
                or type(self.id_derivative_gain) is not float
                or self.id_derivative_gain != ID_DERIVATIVE_GAIN
            ):
                raise BenchError(
                    f"M6-R gains are frozen at Ki={ID_INTEGRAL_GAIN}, "
                    f"Kd={ID_DERIVATIVE_GAIN} (sigmoid score space); got "
                    f"Ki={self.id_integral_gain!r}, "
                    f"Kd={self.id_derivative_gain!r}."
                )
        elif self.id_integral_gain is not None or self.id_derivative_gain is not None:
            raise BenchError(
                "MOE_BENCH_ID_INTEGRAL_GAIN/MOE_BENCH_ID_DERIVATIVE_GAIN "
                "are only valid for the id_requested arm."
            )


def config_from_env(env: Mapping[str, str] | None = None) -> AdapterConfig:
    """Parse and validate the adapter contract from the environment.

    Fail-closed: a missing or malformed variable aborts the run before any
    hook is installed.
    """
    env = dict(os.environ if env is None else env)
    if env.get("MOE_BENCH_EXPERIMENT") != "1":
        raise BenchError("MOE_BENCH_EXPERIMENT must be '1' to enable the adapter.")
    if "MOE_BENCH_ARM" not in env:
        raise BenchError(
            "MOE_BENCH_ARM is required (requested/admitted/none/aux_loss/qb/id_requested)."
        )
    if "MOE_BENCH_TELEMETRY_DIR" not in env:
        raise BenchError("MOE_BENCH_TELEMETRY_DIR is required.")
    if "MOE_BENCH_RUN_ID" not in env:
        raise BenchError("MOE_BENCH_RUN_ID is required (the plan cell id).")
    if "MOE_BENCH_SEED" not in env:
        raise BenchError("MOE_BENCH_SEED is required.")
    try:
        seed = int(env["MOE_BENCH_SEED"])
    except ValueError as exc:
        raise BenchError(f"MOE_BENCH_SEED must be an integer: {exc}") from exc
    def optional_float(name: str) -> float | None:
        if name not in env:
            return None
        try:
            return float(env[name])
        except ValueError as exc:
            raise BenchError(f"{name} must be numeric: {exc}") from exc

    raw_timing_only = env.get("MOE_BENCH_TIMING_ONLY")
    if raw_timing_only not in (None, "1"):
        raise BenchError(
            "MOE_BENCH_TIMING_ONLY must be unset or exactly '1'; "
            f"got {raw_timing_only!r}."
        )
    raw_bins = env.get("MOE_BENCH_QB_HISTOGRAM_BINS")
    try:
        qb_bins = None if raw_bins is None else int(raw_bins)
    except ValueError as exc:
        raise BenchError(
            f"MOE_BENCH_QB_HISTOGRAM_BINS must be an integer: {exc}"
        ) from exc

    config = AdapterConfig(
        arm=env["MOE_BENCH_ARM"],
        scope=env.get("MOE_BENCH_SCOPE", "global"),
        telemetry_dir=Path(env["MOE_BENCH_TELEMETRY_DIR"]),
        run_id=env["MOE_BENCH_RUN_ID"],
        seed=seed,
        qb_histogram_bins=qb_bins,
        id_integral_gain=optional_float("MOE_BENCH_ID_INTEGRAL_GAIN"),
        id_derivative_gain=optional_float("MOE_BENCH_ID_DERIVATIVE_GAIN"),
        plan_kind=env.get("MOE_BENCH_PLAN_KIND", PLAN_KIND_CONFIRMATORY),
        aux_loss_coeff=optional_float("MOE_BENCH_AUX_LOSS_COEFF"),
        timing_only=raw_timing_only == "1",
    )
    config.validate()
    return config


def validate_actual_router_config(config_obj: Any, arm: str) -> None:
    """Check the ACTUAL Megatron config, not just the adapter env.

    Every arm must run ``moe_router_score_function == "sigmoid"`` (the
    frozen score space) and the pinned ``moe_aux_loss_coeff``: exactly
    ``AUX_LOSS_COEFF`` for the aux_loss arm, exactly 0.0 for every other
    arm (no aux loss may leak into a non-M1 arm through a manual launch
    flag). The pinned field is ``Union[float, List[float]]``; a list is
    accepted only when every entry equals the required value. Missing
    attributes fail closed.

    ``moe_router_bias_update_rate`` is likewise arm-bound: exactly
    ``BIAS_UPDATE_RATE`` (0.001) for the signed-bias arms
    (requested/admitted, whose update consumes it), and exactly 0.0
    (native update disabled) for measurement-only none/aux_loss and
    for qb/id_requested, whose bias the adapter updates itself. The
    pinned default is 1e-3, so the builder emits 0.0 explicitly for
    the disabled arms; anything else means a manual flag drifted the
    arm's update semantics.
    """
    score_function = getattr(config_obj, "moe_router_score_function", None)
    if score_function != SCORE_SPACE:
        raise RuntimeError(
            f"arm {arm!r} requires moe_router_score_function "
            f"{SCORE_SPACE!r} on the actual Megatron config, got "
            f"{score_function!r}."
        )
    if not hasattr(config_obj, "moe_aux_loss_coeff"):
        raise RuntimeError(
            "actual Megatron config has no moe_aux_loss_coeff field; "
            "the pinned revision defines it — refusing to guess."
        )
    coeff = config_obj.moe_aux_loss_coeff
    values = list(coeff) if isinstance(coeff, (list, tuple)) else [coeff]
    expected = AUX_LOSS_COEFF if arm == "aux_loss" else 0.0
    if not values or any(
        type(value) not in (int, float)
        or isinstance(value, bool)
        or not math.isfinite(value)
        or float(value) != expected
        for value in values
    ):
        raise RuntimeError(
            f"arm {arm!r} requires moe_aux_loss_coeff == {expected} on "
            f"the actual Megatron config, got {coeff!r}."
        )
    if arm not in ARMS:
        raise RuntimeError(f"unknown arm {arm!r}; expected one of {ARMS}.")
    if not hasattr(config_obj, "moe_router_bias_update_rate"):
        raise RuntimeError(
            "actual Megatron config has no moe_router_bias_update_rate "
            "field; the pinned revision defines it — refusing to guess."
        )
    rate = config_obj.moe_router_bias_update_rate
    expected_rate = (
        BIAS_UPDATE_RATE if arm in ("requested", "admitted") else 0.0
    )
    if (
        type(rate) not in (int, float)
        or isinstance(rate, bool)
        or not math.isfinite(rate)
        or float(rate) != expected_rate
    ):
        raise RuntimeError(
            f"arm {arm!r} requires moe_router_bias_update_rate == "
            f"{expected_rate} on the actual Megatron config, got {rate!r}."
        )


def assert_no_drop_identity(requested, admitted) -> None:
    """H4 negative control, enforced at write time.

    With capacity dropping disabled, Megatron's post-drop routing map IS the
    request map, so the two count vectors must be elementwise identical. Any
    disagreement means the telemetry adapter or the experimental pairing is
    invalid and the run must not be interpreted (benchmark protocol H4).
    """
    if not torch.equal(requested, admitted):
        raise BenchError(
            "no-drop identity violated: pre-drop and post-drop counts differ "
            f"({requested.tolist()} vs {admitted.tolist()}); the telemetry "
            "adapter or pairing is invalid."
        )


def _count_routes(routing_map: torch.Tensor, padding_mask: torch.Tensor | None) -> torch.Tensor:
    """Count valid token-expert assignments for bool maps or dense top-k IDs."""
    active = _ACTIVE_ROUTER.get()
    assert active is not None
    n_experts = active[0].config.num_moe_experts
    valid_rows = None if padding_mask is None else ~padding_mask.reshape(-1).bool()
    if routing_map.dtype == torch.bool:
        selected = routing_map
        if valid_rows is not None:
            selected = selected & valid_rows.unsqueeze(-1)
        return selected.sum(dim=0, dtype=torch.int64)

    indices = routing_map.long()
    valid = indices.ge(0)
    if valid_rows is not None:
        valid &= valid_rows.unsqueeze(-1)
    safe_indices = indices.masked_fill(~valid, 0).reshape(-1)
    weights = valid.reshape(-1).to(torch.int64)
    return torch.zeros(n_experts, dtype=torch.int64, device=indices.device).scatter_add_(
        0, safe_indices, weights
    )


def _valid_token_count(padding_mask: torch.Tensor | None, num_token_rows: int) -> int:
    if padding_mask is None:
        return int(num_token_rows)
    return int((~padding_mask.reshape(-1).bool()).sum().item())


def _accumulate(module: Any, attr: str, value: torch.Tensor) -> None:
    current = getattr(module, attr, None)
    if current is None:
        setattr(module, attr, value.detach().clone())
    else:
        current.add_(value.detach())


_WRITER: RoutingTelemetryWriter | None = None
_CONFIG: AdapterConfig | None = None
_UPDATE_COUNTER = {"step": 0}
_PENDING_RECORDS: list[dict[str, Any]] = []
_IN_OPTIMIZER_STEP = False
# D8 pairing capture: first-batch hash at the first training router call,
# initial-weight checksum at the first finalize boundary (parameters are
# still initial there; the optimizer has not stepped).
_FIRST_BATCH_HASH: str | None = None
_PAIRING_WRITTEN = False
# Single-entry strong-ref cache for the converted FP16 SDPA additive mask:
# (source_mask, source_version, dtype, device, additive_fp16_mask). Holding
# the source tensor prevents allocator reuse / data_ptr aliasing while keeping
# memory bounded to at most one [1, 1, S, S] FP16 tensor (~8.4 MiB).
_SDPA_MASK_CACHE: tuple[torch.Tensor, int, torch.dtype, torch.device, torch.Tensor] | None = None
_EVALUATED_VALID_ITERS: set[int] = set()


def _parse_pad_experts_multiple() -> int:
    """Optional SM75 Tensor Core alignment padding for SequentialMLP (0/8/16)."""
    raw = os.environ.get("MOE_BENCH_PAD_EXPERTS_TO", "").strip()
    if raw in ("", "0"):
        return 0
    if raw in ("8", "16"):
        return int(raw)
    raise BenchError(
        f"MOE_BENCH_PAD_EXPERTS_TO must be unset, '0', '8', or '16'; got {raw!r}."
    )


def _cached_sdpa_additive_mask(
    attention_mask: torch.Tensor, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """Convert bool attention_mask (True=masked) once per microbatch with zero H2D copies."""
    global _SDPA_MASK_CACHE
    if attention_mask.dtype != torch.bool:
        raise RuntimeError(
            f"SDPA mask cache expected bool attention_mask (Megatron True=masked), "
            f"got {attention_mask.dtype}."
        )
    version = attention_mask._version
    if (
        _SDPA_MASK_CACHE is not None
        and _SDPA_MASK_CACHE[0] is attention_mask
        and _SDPA_MASK_CACHE[1] == version
        and _SDPA_MASK_CACHE[2] == dtype
        and _SDPA_MASK_CACHE[3] == device
    ):
        return _SDPA_MASK_CACHE[4]
    additive = torch.zeros(
        attention_mask.shape, dtype=dtype, device=device
    ).masked_fill_(attention_mask, -10000.0)
    _SDPA_MASK_CACHE = (attention_mask, version, dtype, device, additive)
    return additive


def _install_sdpa_mask_cache_hook() -> None:
    """Avoid 12x/mb torch.where + 1,536 pageable H2D scalar copies in DotProductAttention."""
    dpa_module = importlib.import_module(
        "megatron.core.transformer.dot_product_attention"
    )
    DPAClass = getattr(dpa_module, "DotProductAttention", None)
    if DPAClass is None or getattr(DPAClass, "_moe_bench_sdpa_cache_installed", False):
        return
    from torch.nn.attention import SDPBackend, sdpa_kernel

    original_forward = DPAClass.forward

    def forward_with_cached_sdpa_mask(
        self,
        query,
        key,
        value,
        attention_mask,
        attn_mask_type=None,
        attention_bias=None,
        packed_seq_params=None,
    ):
        if os.environ.get("MOE_SDPA") != "1":
            return original_forward(
                self,
                query,
                key,
                value,
                attention_mask,
                attn_mask_type=attn_mask_type,
                attention_bias=attention_bias,
                packed_seq_params=packed_seq_params,
            )
        assert packed_seq_params is None, (
            "Packed sequence is not supported by DotProductAttention."
        )
        assert attention_bias is None, (
            "Attention bias is not supported for DotProductAttention."
        )
        if (
            self.num_attention_heads_per_partition
            // self.num_query_groups_per_partition
            > 1
        ):
            repeat = (
                self.num_attention_heads_per_partition
                // self.num_query_groups_per_partition
            )
            key = key.repeat_interleave(repeat, dim=2)
            value = value.repeat_interleave(repeat, dim=2)
        q = query.permute(1, 2, 0, 3)
        k = key.permute(1, 2, 0, 3)
        v = value.permute(1, 2, 0, 3)
        attn_mask = (
            None
            if attention_mask is None
            else _cached_sdpa_additive_mask(attention_mask, q.dtype, q.device)
        )
        dropout_p = self.config.attention_dropout if self.training else 0.0
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            out = torch.nn.functional.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                dropout_p=dropout_p,
                is_causal=False,
                scale=self.softmax_scale,
            )
        return (
            out.permute(2, 0, 1, 3)
            .contiguous()
            .view(query.size(0), query.size(1), self.hidden_size_per_partition)
        )

    DPAClass.forward = forward_with_cached_sdpa_mask
    DPAClass._moe_bench_sdpa_cache_installed = True


def _install_expert_padding_hook(align: int) -> None:
    """Opt-in zero-padding of SequentialMLP expert token slices to align (8/16).

    With add_bias_linear=False and GELU(0)=0, trailing zero rows contribute
    exact zeros to forward outputs and receive zero upstream gradient after
    slicing ``output[:n]``. Targets SM75 HMMA FP16 Tensor Core alignment.
    """
    if align not in (8, 16):
        return
    experts_module = importlib.import_module("megatron.core.transformer.moe.experts")
    SeqMLP = getattr(experts_module, "SequentialMLP", None)
    if SeqMLP is None or getattr(SeqMLP, "_moe_bench_pad_installed", False):
        return
    original_forward = SeqMLP.forward

    def forward_with_aligned_slices(
        self,
        permuted_local_hidden_states: torch.Tensor,
        tokens_per_expert: torch.Tensor,
        permuted_probs: torch.Tensor,
    ):
        if (
            self.config.fp8
            or self.config.fp4
            or self.config.moe_apply_probs_on_input
            or self.num_local_experts == 1
        ):
            return original_forward(
                self, permuted_local_hidden_states, tokens_per_expert, permuted_probs
            )
        if getattr(self.config, "add_bias_linear", False):
            raise RuntimeError(
                "MOE_BENCH_PAD_EXPERTS_TO requires --disable-bias-linear so "
                "zero-padded rows remain mathematically exact zeros."
            )
        counts = tokens_per_expert.tolist()
        tokens_list = torch.split(permuted_local_hidden_states, counts)
        probs_list = torch.split(permuted_probs, counts)
        output_local_list = []
        for expert, tokens, probs in zip(self.local_experts, tokens_list, probs_list):
            n_tok = tokens.shape[0]
            pad = (align - (n_tok % align)) % align if n_tok > 0 else 0
            if pad > 0:
                padded_tokens = torch.nn.functional.pad(tokens, (0, 0, 0, pad))
                padded_probs = torch.nn.functional.pad(probs, (0, pad))
                out, _ = expert(padded_tokens, padded_probs)
                out = out[:n_tok]
            else:
                out, _ = expert(tokens, probs)
            output_local_list.append(out)
        return torch.cat(output_local_list, dim=0), None

    SeqMLP.forward = forward_with_aligned_slices
    SeqMLP._moe_bench_pad_installed = True


def _install_dedup_post_loop_eval_hook() -> None:
    """Skip Megatron's duplicate post-loop validation at the exact same iteration.

    In pinned 62c063f2, --train-iters 100 --eval-interval 50 runs validation
    in-loop at iterations 50 and 100 (training.py:5399) AND again post-loop
    at iteration 100 (training.py:2167) on identical weights.
    """
    training_module = importlib.import_module("megatron.training.training")
    original_eval = getattr(training_module, "evaluate_and_print_results", None)
    if original_eval is None or getattr(
        original_eval, "_moe_bench_dedup_installed", False
    ):
        return

    def dedup_evaluate_and_print_results(
        prefix,
        forward_step_func,
        data_iterator,
        model,
        iteration,
        *args,
        is_test=False,
        **kwargs,
    ):
        if not is_test:
            step = int(iteration)
            if prefix == f"iteration {step}":
                _EVALUATED_VALID_ITERS.add(step)
            elif (
                prefix == f"iteration {step} on validation set"
                and step in _EVALUATED_VALID_ITERS
            ):
                if int(os.environ.get("RANK", "0")) == 0:
                    print(
                        f"[moe_bench] skipping duplicate post-loop validation "
                        f"at iteration {step} (already evaluated in-loop)",
                        flush=True,
                    )
                return None
        return original_eval(
            prefix,
            forward_step_func,
            data_iterator,
            model,
            iteration,
            *args,
            is_test=is_test,
            **kwargs,
        )

    dedup_evaluate_and_print_results._moe_bench_dedup_installed = True
    training_module.evaluate_and_print_results = dedup_evaluate_and_print_results


def _collect_named_parameters(model: Any, get_wrapped: Any) -> dict[str, Any]:
    """Named parameters across model chunks (buffers excluded on purpose).

    Arm-specific buffers (M6 previous-error, M4 histogram) legitimately
    differ in presence across arms; the parameter set must not. Tied
    weights (same tensor object under two names) are hashed once.
    """
    chunks = model if isinstance(model, (list, tuple)) else [model]
    named: dict[str, Any] = {}
    seen_ids: set[int] = set()
    for index, chunk in enumerate(chunks):
        try:
            pairs = get_wrapped(chunk, "named_parameters")()
        except Exception:
            pairs = chunk.named_parameters()
        for name, param in pairs:
            if id(param) in seen_ids:
                continue
            seen_ids.add(id(param))
            named[f"chunk{index}.{name}"] = param
    if not named:
        raise RuntimeError(
            "pairing capture found no named parameters; cannot checksum "
            "initial weights."
        )
    return named


def _write_pairing_record(model: Any, get_wrapped: Any) -> None:
    """Write this rank's D8 pairing record once, at first finalize."""
    global _PAIRING_WRITTEN
    if _PAIRING_WRITTEN:
        return
    if _FIRST_BATCH_HASH is None:
        raise RuntimeError(
            "finalize reached before any training router call; first-batch "
            "pairing hash was never captured."
        )
    config = _config()
    rank = int(os.environ.get("RANK", "0"))
    record = pairing_record(
        run_id=config.run_id,
        seed=config.seed,
        rank=rank,
        first_batch_hash=_FIRST_BATCH_HASH,
        initial_weight_checksum=hash_initial_weights(
            _collect_named_parameters(model, get_wrapped)
        ),
    )
    path = config.telemetry_dir / f"{PAIRING_FILENAME_PREFIX}{rank:05d}.json"
    # Write-once: an identical record on resume is accepted, a differing
    # one raises instead of erasing the divergence evidence.
    write_pairing_record(path, record)
    _PAIRING_WRITTEN = True


def _config() -> AdapterConfig:
    """The process-wide adapter contract, parsed once at install."""
    global _CONFIG
    if _CONFIG is None:
        _CONFIG = config_from_env()
    return _CONFIG


def _get_writer(module: Any) -> RoutingTelemetryWriter:
    global _WRITER
    if _WRITER is None:
        adapter_config = _config()
        adapter_config.telemetry_dir.mkdir(parents=True, exist_ok=True)
        rank = int(os.environ.get("RANK", "0"))
        _WRITER = RoutingTelemetryWriter(
            adapter_config.telemetry_dir / f"rank{rank:05d}.jsonl",
            experts=int(module.config.num_moe_experts),
            top_k=int(module.topk),
        )
    return _WRITER


def layer_id_from_module(module: Any) -> int:
    """0-indexed bench ``layer_id`` from Megatron's 1-indexed layer_number.

    The pinned revision numbers transformer layers from 1
    (``layer_number: int = 1``; "layer_number is 1-indexed, so we need
    to subtract 1" in transformer_layer.py) and propagates that value
    to each router via ``set_layer_number``; a router that was never
    assigned carries ``layer_number = None``. Analysis/metrics bind
    ``layer_id`` to ``0..moe_layers-1``, so the normalization happens
    exactly here. Anything else (missing, bool, float, < 1) fail-closes:
    defaulting to 0 would merge distinct layers into one telemetry
    identity and corrupt every per-layer metric.
    """
    layer_number = getattr(module, "layer_number", None)
    if type(layer_number) is not int or layer_number < 1:
        raise BenchError(
            "router layer_number must be a 1-indexed positive integer "
            f"(pinned Megatron semantics); got {layer_number!r}. "
            "Refusing to guess a 0-indexed layer_id."
        )
    return layer_number - 1


def _build_record(
    module: Any,
    step: int,
    requested: torch.Tensor | None,
    admitted: torch.Tensor,
    capacity: torch.Tensor | None,
    bias_before: torch.Tensor,
    bias_after: torch.Tensor,
    batch_tokens: int,
    capacity_rows: Sequence[int],
    controller_metrics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one schema-validated rank-local row; no telemetry collective."""
    config = _config()
    requested_rows = (
        None if requested is None else [int(v) for v in requested.detach().cpu().tolist()]
    )
    admitted_rows = [int(v) for v in admitted.detach().to(torch.int64).cpu().tolist()]
    capacity_counts = (
        None
        if capacity is None
        else [int(v) for v in capacity.detach().to(torch.int64).cpu().tolist()]
    )
    return make_record(
        run_id=config.run_id,
        seed=config.seed,
        arm=config.arm,
        step=step,
        layer_id=layer_id_from_module(module),
        scope=config.scope,
        controller_input={
            "qb": "score_margin",
            "id_requested": "integral_derivative",
        }.get(config.arm, config.arm),
        batch_tokens=batch_tokens,
        capacity_rows=list(capacity_rows),
        top_k=int(module.topk),
        requested=requested_rows,
        admitted=admitted_rows,
        capacity=capacity_counts,
        bias_before=[float(v) for v in bias_before.detach().cpu().tolist()],
        bias_after=[float(v) for v in bias_after.detach().cpu().tolist()],
        controller_metrics=controller_metrics,
    )


def _stage_record(
    module: Any,
    row: dict[str, Any],
    bias_before: torch.Tensor,
    id_previous_error_before: torch.Tensor | None,
) -> None:
    # Snapshot pre-update controller state for D0 skipped-step
    # rollback: the bias (and M6 previous error) mutate in the
    # finalizer, before the optimizer reports fp16 overflow, so a
    # skipped step must restore both or the controller would have
    # moved on a step where the weights did not.
    _PENDING_RECORDS.append(
        {
            "module": module,
            "row": row,
            "bias_before": bias_before.detach().clone(),
            "id_previous_error_before": (
                None
                if id_previous_error_before is None
                else id_previous_error_before.detach().clone()
            ),
        }
    )


def _sync_update_successful(update_successful: bool) -> bool:
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return update_successful
    try:
        from megatron.core import parallel_state

        mp_group = parallel_state.get_model_parallel_group(check_initialized=False)
    except Exception:
        mp_group = None
    if mp_group is not None and torch.distributed.get_world_size(group=mp_group) > 1:
        device = torch.cuda.current_device() if torch.cuda.is_available() else "cpu"
        flag = torch.tensor(
            [1 if update_successful else 0], dtype=torch.int64, device=device
        )
        torch.distributed.all_reduce(
            flag, op=torch.distributed.ReduceOp.MIN, group=mp_group
        )
        return bool(int(flag.item()))
    return update_successful


def _resolve_pending_records(
    update_successful: bool | None,
    *,
    raise_on_skip: bool = True,
) -> int:
    """Persist staged telemetry with optimizer outcome; fail closed on skipped steps.

    Protocol policy (``protocol.yaml``) invalidates any run with skipped
    optimizer iterations rather than silently dropping telemetry or resuming
    paired comparisons. Staged rows are therefore always written (preserving
    the skip record) before raising :class:`BenchError` on ``False``.
    D0 rollback: on a skipped step the controller state mutated in the
    finalizer (expert bias, M6 previous error) is restored to its
    pre-update snapshot first, so bias never moves on a step where the
    weights did not -- even though the run is then invalidated anyway.
    """
    pending = _PENDING_RECORDS[:]
    _PENDING_RECORDS.clear()
    if update_successful is False:
        for entry in pending:
            module = entry["module"]
            with torch.no_grad():
                module.expert_bias.copy_(entry["bias_before"])
                previous_error_before = entry["id_previous_error_before"]
                if previous_error_before is not None:
                    module._moe_bench_id_previous_error.copy_(
                        previous_error_before
                    )
    for entry in pending:
        module = entry["module"]
        row = dict(entry["row"])
        metrics = dict(row["controller_metrics"] or {})
        metrics["optimizer_update_applied"] = (
            None if update_successful is None else bool(update_successful)
        )
        row["controller_metrics"] = metrics
        validate_record(
            row,
            experts=int(module.config.num_moe_experts),
            top_k=int(module.topk),
        )
        _get_writer(module).write(row)

    if update_successful is False and raise_on_skip:
        flush()
        raise BenchError(
            "optimizer step skipped (update_successful=False); run invalidated "
            "for paired comparison (skipped-step telemetry preserved)."
        )
    return len(pending)


def _wrap_optimizer_classes(optimizer_module: Any) -> None:
    """Install skipped-step detection on Megatron optimizer classes."""
    for class_name in (
        "ChainedOptimizer",
        "MixedPrecisionOptimizer",
        "FP32Optimizer",
    ):
        opt_cls = getattr(optimizer_module, class_name, None)
        if opt_cls is None or getattr(opt_cls, "_moe_bench_step_wrapped", False):
            continue
        original_step = opt_cls.step

        def guarded_step(self, *args, _orig=original_step, **kwargs):
            global _IN_OPTIMIZER_STEP
            if _IN_OPTIMIZER_STEP:
                return _orig(self, *args, **kwargs)
            _IN_OPTIMIZER_STEP = True
            try:
                result = _orig(self, *args, **kwargs)
            finally:
                _IN_OPTIMIZER_STEP = False
            update_successful = _sync_update_successful(
                bool(result[0]) if result else False
            )
            _resolve_pending_records(update_successful, raise_on_skip=True)
            return result

        opt_cls.step = guarded_step
        opt_cls._moe_bench_step_wrapped = True


def collect_router_modules(model: list, get_wrapped: Any) -> list:
    """Routers owning telemetry/controller state.

    The expert_bias filter is why M0/M1 keep zero-init bias enabled: with
    bias off the pinned router provisions no expert_bias /
    local_tokens_per_expert, this returns no modules, and the update
    hook stages no telemetry rows at all (see launch_builder's
    EXPERT_BIAS_ARMS decision record).
    """
    result = []
    for chunk in model:
        for module in get_wrapped(chunk, "modules")():
            if (
                getattr(module, "expert_bias", None) is not None
                and module.training
                and not getattr(module, "frozen_expert_bias", False)
            ):
                result.append(module)
    return result


def install() -> None:
    """Install the guarded hooks; called once per torchrun worker process."""
    global _INSTALLED, _CONFIG, _FIRST_BATCH_HASH, _PAIRING_WRITTEN, _SDPA_MASK_CACHE
    if _INSTALLED or os.environ.get("MOE_BENCH_EXPERIMENT") != "1":
        return
    config = config_from_env()
    _CONFIG = config
    _FIRST_BATCH_HASH = None
    _PAIRING_WRITTEN = False
    _SDPA_MASK_CACHE = None
    _EVALUATED_VALID_ITERS.clear()
    root = Path(os.environ["MEGATRON_ROOT"]).resolve()
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)

    # Fail-closed guards, in order: source identity, patch state, Gate-1
    # audit, SDPA gate, then the runtime requirements.
    verify_checkout(root)
    gate_audit(audit_pinned_source(root))
    if os.environ.get("MOE_SDPA") != "1":
        raise BenchError(
            "MOE_SDPA must be '1' for the single-T4 bench path; the unpatched "
            "manual fp32 softmax attention OOMs without recompute (Stage 2b)."
        )
    if not torch.cuda.is_available():
        raise BenchError(
            "CUDA is unavailable in this worker; the experiment does not "
            "permit a CPU fallback (benchmark protocol section 4.1)."
        )

    router_module = importlib.import_module("megatron.core.transformer.moe.router")
    moe_utils = importlib.import_module("megatron.core.transformer.moe.moe_utils")
    finalize_module = importlib.import_module("megatron.core.distributed.finalize_model_grads")
    transformer_module = importlib.import_module("megatron.core.transformer.module")
    optimizer_module = importlib.import_module("megatron.core.optimizer.optimizer")
    from megatron.core.utils import get_attr_wrapped_model

    mark_keep_in_fp32 = transformer_module.mark_keep_in_fp32

    RouterClass = router_module.TopKRouter
    if getattr(RouterClass, "_moe_bench_adapter_installed", False):
        _INSTALLED = True
        return
    original_init = RouterClass.__init__
    original_routing = RouterClass.routing
    original_apply_expert_bias = RouterClass._apply_expert_bias
    original_drop = router_module.apply_router_token_dropping
    original_topk_routing = router_module.topk_routing_with_score_function

    def router_init_with_controller_state(self, *args, **kwargs):
        # The pinned parser revision does not expose every controller state
        # choice as a CLI option. Provision the pinned router's own persistent
        # expert_bias buffer through its supported config fields before it is
        # constructed. M4's custom route path intentionally uses load type
        # "none" so capacity remains legal in this pinned revision.
        config_obj = kwargs.get("config", args[0] if args else None)
        if config_obj is None:
            raise RuntimeError("pinned TopKRouter constructor did not receive its config.")
        # Actual-config contract before any adapter mutation of it.
        validate_actual_router_config(config_obj, config.arm)
        # Every arm carries zero-init bias state. For M0/M1 it is
        # measurement-only (never updated; update hook raises if it is
        # ever nonzero) and is required for telemetry: without it the
        # router provisions no expert_bias/local_tokens_per_expert and
        # no telemetry rows are staged. Adding exact zeros to sigmoid
        # scores cannot change selection or mixture weights.
        config_obj.moe_router_enable_expert_bias = True
        if config.arm in ("qb", "id_requested"):
            config_obj.moe_router_load_balancing_type = "none"
        # Fail closed on load-balancing-type drift: M1 must actually run
        # the pinned aux loss, every other arm must run none (the
        # builder emits exactly this; a manual launch that disagrees
        # would silently relabel an arm).
        expected_type = "aux_loss" if config.arm == "aux_loss" else "none"
        if config_obj.moe_router_load_balancing_type != expected_type:
            raise RuntimeError(
                f"arm {config.arm!r} requires moe_router_load_balancing_type "
                f"{expected_type!r}, got "
                f"{config_obj.moe_router_load_balancing_type!r}."
            )
        # Preserve the caller's original argument form. Passing ``config_obj``
        # again positionally would duplicate it when construction used
        # ``config=...``.
        original_init(self, *args, **kwargs)
        if config.arm == "qb":
            if self.expert_bias is None:
                raise RuntimeError("M4 requires the pinned router expert_bias state buffer.")
            self.register_buffer(
                "_moe_bench_qb_histogram",
                torch.zeros(
                    self.config.num_moe_experts * config.qb_histogram_bins,
                    dtype=torch.int64,
                    device=self.expert_bias.device,
                ).view(self.config.num_moe_experts, config.qb_histogram_bins),
                persistent=False,
            )
            self.register_buffer(
                "_moe_bench_qb_token_count",
                torch.zeros((), dtype=torch.int64, device=self.expert_bias.device),
                persistent=False,
            )
        elif config.arm == "id_requested":
            if self.expert_bias is None:
                raise RuntimeError("M6-R requires the pinned router expert_bias state buffer.")
            previous_error = torch.zeros(
                self.config.num_moe_experts,
                dtype=torch.float32,
                device=self.expert_bias.device,
            )
            mark_keep_in_fp32(previous_error)
            self.register_buffer(
                "_moe_bench_id_previous_error",
                previous_error,
                persistent=True,
            )

    def topk_routing_with_qb(*args, **kwargs):
        active = _ACTIVE_ROUTER.get()
        if config.arm != "qb" or active is None:
            return original_topk_routing(*args, **kwargs)

        # The pinned TopKRouter calls this helper with logits and top-k as its
        # two positional arguments; its other routing options are keywords.
        # Refuse signature drift rather than silently applying QB to a changed
        # call shape.
        if len(args) != 2:
            raise RuntimeError(
                "M4 QB expected the pinned score helper's (logits, topk) positional call."
            )
        module, padding_mask = active
        if args[1] != module.topk:
            raise RuntimeError("M4 QB score-helper top-k disagrees with its router.")
        if module.is_hash_layer:
            raise RuntimeError("M4 QB does not support hash-routed layers.")
        if module.config.moe_router_fusion:
            raise RuntimeError("M4 QB adapter requires router fusion disabled.")
        if (
            module.config.moe_router_num_groups is not None
            or module.config.moe_router_group_topk is not None
        ):
            raise RuntimeError("M4 QB adapter does not support group-limited routing.")
        if module.score_function != "sigmoid":
            raise RuntimeError("M4 QB requires sigmoid router scores.")
        if module.config.moe_router_pre_softmax:
            raise RuntimeError("M4 QB requires sigmoid scoring without pre-softmax.")
        if kwargs.get("score_function") != "sigmoid":
            raise RuntimeError("M4 QB score-helper call must use sigmoid scoring.")
        if kwargs.get("num_groups") is not None or kwargs.get("group_topk") is not None:
            raise RuntimeError("M4 QB score-helper call cannot use group-limited routing.")
        if module.router_replay is not None:
            raise RuntimeError("M4 QB does not support router replay.")
        if (
            module.config.moe_router_force_load_balancing
            or module.config.moe_router_force_biased is not None
        ):
            raise RuntimeError("M4 QB does not support forced benchmark routing modes.")
        if kwargs.get("fused", False):
            raise RuntimeError("M4 QB requires the unfused pinned Top-K score helper.")

        logits = args[0]
        selected, histogram, token_count = routing_scores_and_histogram(
            logits,
            module.expert_bias,
            top_k=module.topk,
            bins=config.qb_histogram_bins,
            padding_mask=padding_mask,
        )
        if module.training and torch.is_grad_enabled():
            module._moe_bench_qb_histogram.add_(histogram)
            module._moe_bench_qb_token_count.add_(token_count)

        kwargs = dict(kwargs)
        kwargs["expert_bias"] = None
        kwargs["precomputed_indices"] = selected
        kwargs["router_replay"] = None
        kwargs["fused"] = False
        return original_topk_routing(*args, **kwargs)

    def routing_with_context(self, logits, padding_mask=None, *args, **kwargs):
        global _FIRST_BATCH_HASH
        if config.arm in ("qb", "id_requested") and self.is_hash_layer:
            raise RuntimeError(f"{config.arm} controller does not support hash-routed layers.")
        if (
            _FIRST_BATCH_HASH is None
            and self.training
            and torch.is_grad_enabled()
        ):
            # D8 first-batch capture: first training microbatch's router
            # logits, before any controller update (bias is zero in
            # every arm here, aux loss has not touched the forward).
            mask = (
                torch.zeros(0, dtype=torch.bool)
                if padding_mask is None
                else padding_mask.detach().reshape(-1).bool()
            )
            _FIRST_BATCH_HASH = hash_first_batch(
                {"router_logits": logits.detach(), "padding_mask": mask}
            )
        token = _ACTIVE_ROUTER.set((self, padding_mask))
        try:
            return original_routing(self, logits, padding_mask, *args, **kwargs)
        finally:
            _ACTIVE_ROUTER.reset(token)

    def drop_with_request_capture(routing_probs, routing_map, *args, **kwargs):
        active = _ACTIVE_ROUTER.get()
        if active is not None and active[0].training and torch.is_grad_enabled():
            module, padding_mask = active
            factor = module.config.moe_expert_capacity_factor
            if factor is not None:
                capacity = moe_utils.get_capacity(
                    num_tokens=routing_probs.shape[0] * module.topk,
                    num_experts=module.config.num_moe_experts,
                    capacity_factor=factor,
                )
                _accumulate(
                    module,
                    "_mb_capacity_counts",
                    torch.full(
                        (module.config.num_moe_experts,),
                        capacity,
                        dtype=torch.int64,
                        device=routing_map.device,
                    ),
                )
                module._mb_batch_tokens = (
                    getattr(module, "_mb_batch_tokens", 0)
                    + _valid_token_count(padding_mask, routing_probs.shape[0])
                )
                # Capacity basis: rows presented to THIS drop call,
                # padding included (get_capacity above consumed exactly
                # routing_probs.shape[0] * topk), in call order.
                basis = getattr(module, "_mb_capacity_rows", None)
                if basis is None:
                    basis = module._mb_capacity_rows = []
                basis.append(int(routing_probs.shape[0]))
            if config.capture_requested:
                _accumulate(
                    module,
                    "_mb_requested_counts",
                    _count_routes(routing_map, padding_mask),
                )
        return original_drop(routing_probs, routing_map, *args, **kwargs)

    def apply_bias_with_no_drop_capture(self, routing_map, padding_mask=None):
        # Step 4 eval guard: an eval/no-grad forward must not pollute
        # training telemetry or controller state. Capture hooks below
        # already require training+grad; the framework-owned
        # local_tokens_per_expert accumulator is snapshot-restored
        # here so even if the pinned _apply_expert_bias accumulates
        # under eval, the admitted counts the next training update
        # reads are exactly the training counts. Bias itself is only
        # mutated by update_router_bias, which collects training
        # modules only.
        if not (self.training and torch.is_grad_enabled()):
            admitted_before = (
                None
                if getattr(self, "local_tokens_per_expert", None) is None
                else self.local_tokens_per_expert.detach().clone()
            )
            try:
                return original_apply_expert_bias(
                    self, routing_map, padding_mask
                )
            finally:
                if admitted_before is not None:
                    self.local_tokens_per_expert.copy_(admitted_before)
        _MODULES.add(self)
        if self.config.moe_pad_expert_input_to_capacity:
            raise RuntimeError(
                "this experiment requires --moe-pad-expert-input-to-capacity "
                "to remain disabled (padded admission changes the capacity "
                "semantics the theorem assumes)"
            )
        if self.config.moe_router_fusion:
            raise RuntimeError(
                "validate the adapter with router fusion disabled before "
                "enabling fused paths (benchmark protocol section 13.3)"
            )
        if (
            self.training
            and torch.is_grad_enabled()
            and self.config.moe_expert_capacity_factor is None
        ):
            # With dropping disabled, the framework's post-drop map is also
            # the request map. Only requested-input methods retain that vector.
            if config.capture_requested:
                _accumulate(self, "_mb_requested_counts", _count_routes(routing_map, padding_mask))
            self._mb_batch_tokens = (
                getattr(self, "_mb_batch_tokens", 0)
                + _valid_token_count(padding_mask, routing_map.shape[0])
            )
            # Same basis recording as the drop path: rows per router
            # call including padding, so disabled cells carry the same
            # call structure evidence as capacity cells.
            basis = getattr(self, "_mb_capacity_rows", None)
            if basis is None:
                basis = self._mb_capacity_rows = []
            basis.append(int(routing_map.shape[0]))
        return original_apply_expert_bias(self, routing_map, padding_mask)

    RouterClass.__init__ = router_init_with_controller_state
    RouterClass.routing = routing_with_context
    RouterClass._apply_expert_bias = apply_bias_with_no_drop_capture
    if config.arm == "qb":
        router_module.topk_routing_with_score_function = topk_routing_with_qb
    # Measurement capture for every arm; accumulators are consumed and
    # reset by the update hook each optimizer step for every arm.
    router_module.apply_router_token_dropping = drop_with_request_capture
    RouterClass._moe_bench_adapter_installed = True

    # Update/telemetry hook for every arm (measurement-only arms record
    # rows with unchanged zero bias).

    def update_router_bias(model, config_obj, tp_dp_cp_group=None):
        if _PENDING_RECORDS:
            raise RuntimeError(
                "previous router update was never resolved by optimizer.step(); "
                "cannot stage a second update."
            )
        modules = collect_router_modules(model, get_attr_wrapped_model)
        if not modules:
            return
        # D8 pairing record at the first finalize boundary: parameters
        # are still at initial values (optimizer has not stepped).
        _write_pairing_record(model, get_attr_wrapped_model)
        _UPDATE_COUNTER["step"] += 1
        step = _UPDATE_COUNTER["step"]
        requested_list = [getattr(m, "_mb_requested_counts", None) for m in modules]
        if config.capture_requested and any(
            value is None for value in requested_list
        ):
            raise RuntimeError(
                "requested-input controller is missing a pre-drop count "
                "vector; the drop-capture hook did not fire for every layer."
            )
        admitted = torch.stack(
            [m.local_tokens_per_expert.detach().to(torch.int64) for m in modules]
        )
        capacity_list = [getattr(m, "_mb_capacity_counts", None) for m in modules]
        batch_tokens_list = [getattr(m, "_mb_batch_tokens", 0) for m in modules]
        capacity_rows_list = [
            getattr(m, "_mb_capacity_rows", None) for m in modules
        ]
        if any(not basis for basis in capacity_rows_list):
            raise RuntimeError(
                "a router layer recorded no capacity_rows basis this "
                "step; the drop/no-drop capture hook did not fire for "
                "every layer, so the exact capacity identity would be "
                "unverifiable."
            )
        if config.capture_requested:
            for index, module in enumerate(modules):
                if module.config.moe_expert_capacity_factor is None:
                    # Dropping is disabled: H4 identity, enforced here.
                    assert_no_drop_identity(
                        requested_list[index].cpu(), admitted[index].cpu()
                    )
        controller_input = (
            torch.stack([value for value in requested_list])
            if config.arm in CONTROLLER_INPUT_ARMS
            else admitted
        )
        bias_before = torch.stack(
            [m.expert_bias.detach().clone() for m in modules]
        )
        # Pre-update M6 state for D0 skipped-step rollback (None for
        # arms without ID state).
        id_previous_error_before = [
            (
                m._moe_bench_id_previous_error.detach().clone()
                if hasattr(m, "_moe_bench_id_previous_error")
                else None
            )
            for m in modules
        ]
        group = tp_dp_cp_group
        if group is None:
            from megatron.core import parallel_state

            group = parallel_state.get_tensor_and_data_parallel_group(
                with_context_parallel=True
            )

        distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
        controller_metrics: list[dict[str, Any] | None] = [None] * len(modules)
        if config.arm == "qb":
            histograms = torch.stack([m._moe_bench_qb_histogram for m in modules])
            token_counts = torch.stack([m._moe_bench_qb_token_count for m in modules])
            if distributed:
                torch.distributed.all_reduce(histograms, group=group)
                torch.distributed.all_reduce(token_counts, group=group)
            updated = torch.empty_like(bias_before)
            for index, module in enumerate(modules):
                estimate = estimate_qb_bias(
                    histograms[index],
                    token_counts[index],
                    bias_before[index],
                    top_k=module.topk,
                )
                updated[index].copy_(estimate.bias)
                controller_metrics[index] = {
                    "controller": "kimi_qb",
                    "score_space": "sigmoid",
                    "bias_space": "sigmoid_score_plus_bias_selection_only",
                    "mixture_weights": "unbiased_sigmoid_scores",
                    "aggregation_scope": "global_batch",
                    "histogram_scope": "pooled_global_batch_tp_dp_cp",
                    "histogram_bounds": (
                        "current_bias_min_minus_1_to_current_bias_max_plus_1"
                    ),
                    "reduction_group": "tp_dp_cp",
                    "count_semantics": "tp_dp_cp_group_total",
                    "sequence_parallel": bool(
                        getattr(module.config, "sequence_parallel", False)
                    ),
                    "estimator": "pooled_histogram",
                    "histogram_bins": config.qb_histogram_bins,
                    "global_valid_tokens": int(token_counts[index].item()),
                    "target_load": float(estimate.target_load.item()),
                    "histogram_lower_bound": float(estimate.lower_bound.item()),
                    "histogram_bin_width": float(estimate.bin_width.item()),
                    "selected_bin": [int(v) for v in estimate.selected_bin.cpu().tolist()],
                    "count_before_bin": [
                        int(v) for v in estimate.count_before_bin.cpu().tolist()
                    ],
                    "selected_bin_count": [
                        int(v) for v in estimate.selected_bin_count.cpu().tolist()
                    ],
                }
        elif config.arm == "id_requested":
            selected = controller_input.clone()
            if distributed:
                torch.distributed.all_reduce(selected, group=group)
            updated = torch.empty_like(bias_before)
            for index, module in enumerate(modules):
                result = update_id_bias(
                    selected[index],
                    bias_before[index],
                    module._moe_bench_id_previous_error,
                    integral_gain=config.id_integral_gain,
                    derivative_gain=config.id_derivative_gain,
                )
                updated[index].copy_(result.bias)
                if result.update_applied:
                    module._moe_bench_id_previous_error.copy_(result.error)
                controller_metrics[index] = {
                    "controller": "id_balancing_requested",
                    "input_signal": "requested",
                    "reduction_group": "tp_dp_cp",
                    "count_semantics": "tp_dp_cp_group_total",
                    "sequence_parallel": bool(
                        getattr(module.config, "sequence_parallel", False)
                    ),
                    "target_load": float(result.target_load.item()),
                    "normalized_error": (
                        None
                        if result.error is None
                        else [float(v) for v in result.error.cpu().tolist()]
                    ),
                    "delta_error": [float(v) for v in result.delta_error.cpu().tolist()],
                    "derivative_gate": [bool(v) for v in result.derivative_gate.cpu().tolist()],
                    "integral_gain": config.id_integral_gain,
                    "derivative_gain": config.id_derivative_gain,
                    "update_applied": result.update_applied,
                }
        elif config.arm in ("none", "aux_loss"):
            # Measurement-only arms: bias stays at its zero init, and a
            # nonzero bias (e.g. a resumed checkpoint with drifted bias)
            # would already have modified routing — fail closed.
            if bool((bias_before != 0).any()):
                raise RuntimeError(
                    f"measurement-only arm {config.arm!r} has nonzero "
                    "expert bias; routing is no longer unmodified and "
                    "the run is invalid."
                )
            updated = bias_before.clone()
        else:
            if config.scope == "global":
                selected = controller_input.clone()
                if distributed:
                    torch.distributed.all_reduce(selected, group=group)
                direction = torch.sign(
                    selected.sum(dim=-1, keepdim=True)
                    - selected * selected.shape[-1]
                )
            else:
                # Rank-local error signs, then average the sign actions so
                # replicated bias state stays synchronized without sharing
                # the raw count vector.
                direction = torch.sign(
                    controller_input.sum(dim=-1, keepdim=True)
                    - controller_input * controller_input.shape[-1]
                ).to(dtype=bias_before.dtype)
                if distributed:
                    torch.distributed.all_reduce(direction, group=group)
                    direction.div_(torch.distributed.get_world_size(group=group))

            updated = bias_before + direction.to(bias_before.dtype) * (
                config_obj.moe_router_bias_update_rate
            )
        for index, module in enumerate(modules):
            module.expert_bias.copy_(updated[index])
            row = _build_record(
                module,
                step,
                requested_list[index],
                admitted[index],
                capacity_list[index],
                bias_before[index],
                updated[index],
                int(batch_tokens_list[index]),
                list(capacity_rows_list[index]),
                controller_metrics[index],
            )
            _stage_record(
                module, row, bias_before[index], id_previous_error_before[index]
            )
            # Consume the per-global-batch accumulators; the framework
            # owns local_tokens_per_expert's reset contract.
            module._mb_requested_counts = None
            module._mb_capacity_counts = None
            module._mb_capacity_rows = None
            module._mb_batch_tokens = 0
            if config.arm == "qb":
                module._moe_bench_qb_histogram.zero_()
                module._moe_bench_qb_token_count.zero_()

    finalize_module._update_router_expert_bias = update_router_bias

    _wrap_optimizer_classes(optimizer_module)
    pad_experts_multiple = _parse_pad_experts_multiple()
    _install_sdpa_mask_cache_hook()
    if pad_experts_multiple:
        _install_expert_padding_hook(pad_experts_multiple)
    _install_dedup_post_loop_eval_hook()

    if int(os.environ.get("RANK", "0")) == 0:
        runtime = {
            "megatron_sha": PINNED_MEGATRON_COMMIT,
            "adapter_sha256": hashing.sha256_file(Path(__file__).resolve()),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "device": torch.cuda.get_device_name(),
            "world_size": int(os.environ.get("WORLD_SIZE", "1")),
            "arm": config.arm,
            "scope": config.scope,
            "run_id": config.run_id,
            "seed": config.seed,
            "plan_kind": config.plan_kind,
            "timing_only": config.timing_only,
            "evidence_status": (
                "non_evidence_timing_only"
                if config.timing_only
                else "protocol_run"
            ),
            "sdpa_mask_cache": True,
            "pad_experts_multiple": pad_experts_multiple,
            "dedup_post_loop_eval": True,
            "method_parameters": {
                "histogram_bins": config.qb_histogram_bins,
                "integral_gain": config.id_integral_gain,
                "derivative_gain": config.id_derivative_gain,
                "aux_loss_coeff": config.aux_loss_coeff,
            },
        }
        config.telemetry_dir.mkdir(parents=True, exist_ok=True)
        (config.telemetry_dir / "adapter_runtime.json").write_text(
            _runtime_json(runtime), encoding="utf-8"
        )
    atexit.register(flush)
    _INSTALLED = True
    logger.info(
        "adapter installed: arm=%s scope=%s", config.arm, config.scope
    )


def _runtime_json(runtime: dict) -> str:
    import json

    return json.dumps(runtime, indent=2, sort_keys=True) + "\n"


def flush() -> None:
    """Close the telemetry writer on interpreter shutdown."""
    global _WRITER
    try:
        if _PENDING_RECORDS:
            _resolve_pending_records(None, raise_on_skip=False)
        if _WRITER is not None:
            _WRITER.finish()
    except Exception:
        # Shutdown may race partially initialized state; the run directory
        # still records the failure through the launcher's lifecycle.
        logger.exception("telemetry flush failed at shutdown")
    finally:
        _PENDING_RECORDS.clear()
        _WRITER = None
