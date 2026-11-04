"""Version-guarded requested/admitted feedback adapter for Megatron-Core
pinned revision ``62c063f2b731b57b1c2031b2b4f4c6a769271ccb``.

Clean-room implementation of the benchmark protocol's Track B controller
hook (protocol sections 2 and 4.1). It wraps the pinned ``TopKRouter`` call
path to record requested assignments before capacity dropping and admitted
assignments after dropping, and replaces exactly one function — the
global-batch expert-bias update at the ``finalize_model_grads`` boundary —
so that the ONLY experimental difference between the matched arms is the
count vector entering the otherwise identical signed-bias update.

Differences from the archived exploratory adapter (``experiments/
megatron_feedback/``), which this module deliberately does not import:

* every telemetry row is validated against the versioned bench schema
  (``moe_bench.bench.telemetry``) with mass-balance invariants enforced at
  write time;
* the no-drop negative-control identity (protocol H4) is asserted at write
  time, not reconstructed offline: with dropping disabled the pre-drop and
  post-drop maps must coincide;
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
import os
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import torch

from moe_bench.bench.adapters.patch import PINNED_MEGATRON_COMMIT, verify_checkout
from moe_bench.bench.adapters.source_audit import audit_pinned_source, gate_audit
from moe_bench.bench.telemetry import (
    RoutingTelemetryWriter,
    make_record,
)
from moe_bench.data import hashing
from moe_bench.data.errors import BenchError

logger = logging.getLogger(__name__)

ARMS = ("requested", "admitted", "none", "aux_loss")
CONTROLLER_ARMS = ("requested", "admitted")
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

    @property
    def capture_requested(self) -> bool:
        """Whether the pre-drop histogram is computed (requested arm only).

        The admitted arm consumes Megatron's existing post-drop counter and
        deliberately does NOT compute the extra pre-drop histogram — this
        keeps the instrumentation-symmetry property the overhead comparison
        relies on (benchmark protocol section 13.3).
        """
        return self.arm == "requested"

    def validate(self) -> None:
        if self.arm not in ARMS:
            raise BenchError(f"arm must be one of {ARMS}, got {self.arm!r}.")
        if self.arm in CONTROLLER_ARMS and self.scope not in SCOPES:
            raise BenchError(f"scope must be one of {SCOPES}, got {self.scope!r}.")
        if self.arm not in CONTROLLER_ARMS and self.scope != "global":
            raise BenchError(
                f"arm {self.arm!r} runs no controller; scope must be 'global'."
            )
        if type(self.seed) is not int or self.seed < 0:
            raise BenchError("seed must be a nonnegative integer.")
        if not self.run_id:
            raise BenchError("run_id must be a non-empty string.")


def config_from_env(env: Mapping[str, str] | None = None) -> AdapterConfig:
    """Parse and validate the adapter contract from the environment.

    Fail-closed: a missing or malformed variable aborts the run before any
    hook is installed.
    """
    env = dict(os.environ if env is None else env)
    if env.get("MOE_BENCH_EXPERIMENT") != "1":
        raise BenchError("MOE_BENCH_EXPERIMENT must be '1' to enable the adapter.")
    if "MOE_BENCH_ARM" not in env:
        raise BenchError("MOE_BENCH_ARM is required (requested/admitted/none/aux_loss).")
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
    config = AdapterConfig(
        arm=env["MOE_BENCH_ARM"],
        scope=env.get("MOE_BENCH_SCOPE", "global"),
        telemetry_dir=Path(env["MOE_BENCH_TELEMETRY_DIR"]),
        run_id=env["MOE_BENCH_RUN_ID"],
        seed=seed,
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


def _emit_record(
    module: Any,
    step: int,
    requested: torch.Tensor | None,
    admitted: torch.Tensor,
    capacity: torch.Tensor | None,
    bias_before: torch.Tensor,
    bias_after: torch.Tensor,
    batch_tokens: int,
) -> None:
    """Persist one schema-validated rank-local row; no telemetry collective."""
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
    row = make_record(
        run_id=config.run_id,
        seed=config.seed,
        arm=config.arm,
        step=step,
        layer_id=int(layer),
        scope=config.scope,
        controller_input=config.arm,
        batch_tokens=batch_tokens,
        top_k=int(module.topk),
        requested=requested_rows,
        admitted=admitted_rows,
        capacity=capacity_rows,
        bias_before=[float(v) for v in bias_before.detach().cpu().tolist()],
        bias_after=[float(v) for v in bias_after.detach().cpu().tolist()],
    )
    _get_writer(module).write(row)


def collect_router_modules(model: list, get_wrapped: Any) -> list:
    result = []
    for chunk in model:
        for module in get_wrapped(chunk, "modules")():
            if getattr(module, "expert_bias", None) is not None and module.training:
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
    from megatron.core.utils import get_attr_wrapped_model

    RouterClass = router_module.TopKRouter
    if getattr(RouterClass, "_moe_bench_adapter_installed", False):
        _INSTALLED = True
        return
    original_routing = RouterClass.routing
    original_apply_expert_bias = RouterClass._apply_expert_bias
    original_drop = router_module.apply_router_token_dropping

    def routing_with_context(self, logits, padding_mask=None, *args, **kwargs):
        token = _ACTIVE_ROUTER.set((self, padding_mask))
        try:
            return original_routing(self, logits, padding_mask, *args, **kwargs)
        finally:
            _ACTIVE_ROUTER.reset(token)

    def drop_with_request_capture(routing_probs, routing_map, *args, **kwargs):
        active = _ACTIVE_ROUTER.get()
        if active is not None and torch.is_grad_enabled():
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
            torch.is_grad_enabled()
            and self.config.moe_expert_capacity_factor is None
            and config.capture_requested
        ):
            # No-drop negative control: the framework's post-drop map is also
            # the request map, so no second histogram is needed.
            _accumulate(self, "_mb_requested_counts", _count_routes(routing_map, padding_mask))
            self._mb_batch_tokens = (
                getattr(self, "_mb_batch_tokens", 0)
                + _valid_token_count(padding_mask, routing_map.shape[0])
            )
        return original_apply_expert_bias(self, routing_map, padding_mask)

    RouterClass.routing = routing_with_context
    RouterClass._apply_expert_bias = apply_bias_with_no_drop_capture
    if config.arm in CONTROLLER_ARMS:
        # The drop-capture hook owns the per-microbatch accumulators; it is
        # installed only for controller arms so non-controller runs cannot
        # accumulate unbounded pending state.
        router_module.apply_router_token_dropping = drop_with_request_capture
    RouterClass._moe_bench_adapter_installed = True

    if config.arm in CONTROLLER_ARMS:

        def update_router_bias(model, config_obj, tp_dp_cp_group=None):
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
                    "requested-feedback controller is missing a pre-drop count "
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

            if config.scope == "global":
                selected = controller_input.clone()
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    torch.distributed.all_reduce(selected, group=group)
                direction = torch.sign(
                    selected.sum(dim=-1, keepdim=True)
                    - selected * selected.shape[-1]
                )
            else:
                # Rank-local error signs, then average the sign actions so
                # replicated bias state stays synchronized without sharing
                # the raw count vector. This is a distinct control law, not a
                # communication-free local controller.
                direction = torch.sign(
                    controller_input.sum(dim=-1, keepdim=True)
                    - controller_input * controller_input.shape[-1]
                ).to(dtype=bias_before.dtype)
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    torch.distributed.all_reduce(direction, group=group)
                    direction.div_(torch.distributed.get_world_size(group=group))

            updated = bias_before + direction.to(bias_before.dtype) * (
                config_obj.moe_router_bias_update_rate
            )
            for index, module in enumerate(modules):
                module.expert_bias.copy_(updated[index])
                _emit_record(
                    module,
                    step,
                    requested_list[index],
                    admitted[index],
                    capacity_list[index],
                    bias_before[index],
                    updated[index],
                    int(batch_tokens_list[index]),
                )
                # Consume the per-global-batch accumulators; the framework
                # owns local_tokens_per_expert's reset contract.
                module._mb_requested_counts = None
                module._mb_capacity_counts = None
                module._mb_batch_tokens = 0

        finalize_module._update_router_expert_bias = update_router_bias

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
    if _WRITER is None:
        return
    try:
        _WRITER.finish()
    except Exception:
        # Shutdown may race partially initialized state; the run directory
        # still records the failure through the launcher's lifecycle.
        logger.exception("telemetry flush failed at shutdown")
    finally:
        _WRITER = None
