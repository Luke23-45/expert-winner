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
  before any hook is installed.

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
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import torch

from moe_bench.bench.adapters.patch import PINNED_MEGATRON_COMMIT, verify_checkout
from moe_bench.bench.adapters.source_audit import audit_pinned_source, gate_audit
from moe_bench.bench.controllers.id_balancing import update_id_bias
from moe_bench.bench.controllers.quantile_balancing import (
    estimate_qb_bias,
    routing_scores_and_histogram,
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
REQUEST_CAPTURE_ARMS = ("requested", "qb", "id_requested")
SCOPES = ("global", "local")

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

    @property
    def capture_requested(self) -> bool:
        """Whether pre-drop assignment counts are retained for this arm.

        The admitted arm consumes Megatron's existing post-drop counter and
        deliberately does NOT compute extra pre-drop counts. QB separately
        needs its score-margin histogram for control, and also retains request
        counts for outcome telemetry; M6-R uses request counts as its input.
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
        if not self.run_id:
            raise BenchError("run_id must be a non-empty string.")
        if self.arm == "qb" and (
            type(self.qb_histogram_bins) is not int or self.qb_histogram_bins < 1
        ):
            raise BenchError("QB requires a positive histogram-bin count.")
        if self.arm == "id_requested":
            gains = (self.id_integral_gain, self.id_derivative_gain)
            if any(gain is None for gain in gains):
                raise BenchError("M6-R requires both gains to be frozen in the plan.")
            if any(
                type(gain) not in (int, float)
                or not math.isfinite(gain)
                or gain < 0
                for gain in gains
            ):
                raise BenchError("M6-R gains must be finite and nonnegative.")
            if self.id_integral_gain == 0 and self.id_derivative_gain == 0:
                raise BenchError("At least one M6-R gain must be positive.")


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
    )
    config.validate()
    return config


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


def _build_record(
    module: Any,
    step: int,
    requested: torch.Tensor | None,
    admitted: torch.Tensor,
    capacity: torch.Tensor | None,
    bias_before: torch.Tensor,
    bias_after: torch.Tensor,
    batch_tokens: int,
    controller_metrics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one schema-validated rank-local row; no telemetry collective."""
    config = _config()
    requested_rows = (
        None if requested is None else [int(v) for v in requested.detach().cpu().tolist()]
    )
    admitted_rows = [int(v) for v in admitted.detach().to(torch.int64).cpu().tolist()]
    capacity_rows = (
        None
        if capacity is None
        else [int(v) for v in capacity.detach().to(torch.int64).cpu().tolist()]
    )
    layer = getattr(module, "layer_number", None)
    if layer is None:
        layer = 0
    return make_record(
        run_id=config.run_id,
        seed=config.seed,
        arm=config.arm,
        step=step,
        layer_id=int(layer),
        scope=config.scope,
        controller_input={
            "qb": "score_margin",
            "id_requested": "integral_derivative",
        }.get(config.arm, config.arm),
        batch_tokens=batch_tokens,
        top_k=int(module.topk),
        requested=requested_rows,
        admitted=admitted_rows,
        capacity=capacity_rows,
        bias_before=[float(v) for v in bias_before.detach().cpu().tolist()],
        bias_after=[float(v) for v in bias_after.detach().cpu().tolist()],
        controller_metrics=controller_metrics,
    )


def _stage_record(module: Any, row: dict[str, Any]) -> None:
    _PENDING_RECORDS.append({"module": module, "row": row})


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
    """
    pending = _PENDING_RECORDS[:]
    _PENDING_RECORDS.clear()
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
    global _INSTALLED, _CONFIG
    if _INSTALLED or os.environ.get("MOE_BENCH_EXPERIMENT") != "1":
        return
    config = config_from_env()
    _CONFIG = config
    root = Path(os.environ["MEGATRON_ROOT"]).resolve()

    # Fail-closed guards, in order: source identity, patch state, Gate-1
    # audit, then the runtime requirements.
    verify_checkout(root)
    gate_audit(audit_pinned_source(root))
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
        if config.arm in CONTROLLER_ARMS:
            config_obj.moe_router_enable_expert_bias = True
            if config.arm in ("qb", "id_requested"):
                config_obj.moe_router_load_balancing_type = "none"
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
        if config.arm in ("qb", "id_requested") and self.is_hash_layer:
            raise RuntimeError(f"{config.arm} controller does not support hash-routed layers.")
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
            if config.capture_requested:
                _accumulate(
                    module,
                    "_mb_requested_counts",
                    _count_routes(routing_map, padding_mask),
                )
        return original_drop(routing_probs, routing_map, *args, **kwargs)

    def apply_bias_with_no_drop_capture(self, routing_map, padding_mask=None):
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
            and config.arm in CONTROLLER_ARMS
        ):
            # With dropping disabled, the framework's post-drop map is also
            # the request map. Only requested-input methods retain that vector.
            if config.capture_requested:
                _accumulate(self, "_mb_requested_counts", _count_routes(routing_map, padding_mask))
            self._mb_batch_tokens = (
                getattr(self, "_mb_batch_tokens", 0)
                + _valid_token_count(padding_mask, routing_map.shape[0])
            )
        return original_apply_expert_bias(self, routing_map, padding_mask)

    RouterClass.__init__ = router_init_with_controller_state
    RouterClass.routing = routing_with_context
    RouterClass._apply_expert_bias = apply_bias_with_no_drop_capture
    if config.arm == "qb":
        router_module.topk_routing_with_score_function = topk_routing_with_qb
    if config.arm in CONTROLLER_ARMS:
        # The drop-capture hook owns the per-microbatch accumulators; it is
        # installed only for controller arms so non-controller runs cannot
        # accumulate unbounded pending state.
        router_module.apply_router_token_dropping = drop_with_request_capture
    RouterClass._moe_bench_adapter_installed = True

    if config.arm in CONTROLLER_ARMS:

        def update_router_bias(model, config_obj, tp_dp_cp_group=None):
            if _PENDING_RECORDS:
                raise RuntimeError(
                    "previous router update was never resolved by optimizer.step(); "
                    "cannot stage a second update."
                )
            modules = collect_router_modules(model, get_attr_wrapped_model)
            if not modules:
                return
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
            if config.capture_requested:
                for index, module in enumerate(modules):
                    if module.config.moe_expert_capacity_factor is None:
                        # Dropping is disabled: H4 identity, enforced here.
                        assert_no_drop_identity(
                            requested_list[index].cpu(), admitted[index].cpu()
                        )
            controller_input = (
                torch.stack([value for value in requested_list])
                if config.capture_requested
                else admitted
            )
            bias_before = torch.stack(
                [m.expert_bias.detach().clone() for m in modules]
            )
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
                        "aggregation_scope": "global_batch",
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
                        "count_before_bin": [int(v) for v in estimate.count_before_bin.cpu().tolist()],
                        "selected_bin_count": [int(v) for v in estimate.selected_bin_count.cpu().tolist()],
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
                    controller_metrics[index],
                )
                _stage_record(module, row)
                # Consume the per-global-batch accumulators; the framework
                # owns local_tokens_per_expert's reset contract.
                module._mb_requested_counts = None
                module._mb_capacity_counts = None
                module._mb_batch_tokens = 0
                if config.arm == "qb":
                    module._moe_bench_qb_histogram.zero_()
                    module._moe_bench_qb_token_count.zero_()

        finalize_module._update_router_expert_bias = update_router_bias

    _wrap_optimizer_classes(optimizer_module)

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
            "method_parameters": {
                "histogram_bins": config.qb_histogram_bins,
                "integral_gain": config.id_integral_gain,
                "derivative_gain": config.id_derivative_gain,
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
