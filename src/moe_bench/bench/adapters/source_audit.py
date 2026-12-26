"""Gate-1 source audit: structural assertions against the pinned Megatron.

The adapter hooks framework internals that are not a stable API. Before any
run consumes the adapter, this audit verifies — mechanically, from the
pinned checkout's own files — that the structures the adapter hooks actually
exist with the expected shape (benchmark protocol section 7, Gate 1:
"verify with source references that requested counts are counted before
token dropping, admitted counts after dropping, and global update counts use
the intended process group").

Each assertion is a (relative path, required substring) pair; the audit
fails closed listing every missing anchor. It deliberately does not parse
Python — substring anchoring is crude but robust across formatting and is
meant to catch the revision-drift case (a moved or renamed hook point),
while the adapter's own import-time version guard remains the hard gate.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from moe_bench.data.errors import BenchError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SourceAnchor:
    """One required structure of the pinned revision."""

    relative_path: str
    required_substrings: tuple[str, ...]
    rationale: str


SOURCE_ANCHORS: tuple[SourceAnchor, ...] = (
    SourceAnchor(
        "megatron/core/transformer/moe/router.py",
        (
            # Signature-level anchors (verified against the pinned
            # tree): a bare name in a comment or an unrelated method
            # must not satisfy the audit.
            "class TopKRouter(Router):",
            "def routing(\n        self,\n        logits: torch.Tensor,\n"
            "        padding_mask: Optional[torch.Tensor] = None,",
            "def _apply_expert_bias(\n"
            "        self, routing_map: torch.Tensor, "
            "padding_mask: Optional[torch.Tensor] = None\n    ):",
            "self.local_tokens_per_expert = None",
            "routing_map = apply_router_token_dropping(",
            "def apply_z_loss(self, logits, "
            "padding_mask: Optional[torch.Tensor] = None):",
            "self.quantile_balancing(logits, dense_output=dense_output)",
            "precomputed_indices=indices,",
            "expert_bias=self.expert_bias,",
            'elif self.score_function == "sigmoid":',
            "def quantile_balancing(\n"
            "        self, logits: torch.Tensor, dense_output: bool = False\n"
            "    ) -> tuple[torch.Tensor, torch.Tensor]:",
            "probs, routing_map = topk_routing_with_score_function(",
            "self.tp_dp_cp_group = pg_collection.tp_dp_cp",
            # layer_number semantics the adapter normalizes: routers
            # start unassigned (None) and receive the transformer
            # layer's 1-indexed number via set_layer_number. The
            # adapter emits layer_id = layer_number - 1 (0-indexed);
            # if this propagation moves, the audit must fail rather
            # than let telemetry layer identities shift silently.
            "self.layer_number = None",
            "def set_layer_number(self, layer_number: int):\n"
            '        """Set the layer number for the router."""\n'
            "        self.layer_number = layer_number\n"
            '        if getattr(self, "router_replay", None) is not None:',
        ),
        "router hook surface: routing, bias application, post-drop counters, "
        "the pinned sigmoid score function (expert bias requires it), and "
        "1-indexed layer_number propagation the adapter normalizes to "
        "0-indexed layer_id",
    ),
    SourceAnchor(
        "megatron/core/transformer/transformer_layer.py",
        (
            # The 1-indexed origin of layer_number, stated in the
            # pinned source itself, plus its propagation to the MLP
            # (MoE) submodule that owns the router.
            "layer_number: int = 1,",
            "# layer_number is 1-indexed, so we need to subtract 1 to "
            "get the correct index",
            "self.layer_number - 1",
            "if hasattr(self.mlp, 'set_layer_number'):\n"
            "            self.mlp.set_layer_number(self.layer_number)",
        ),
        "1-indexed layer_number origin and propagation to the MoE "
        "router; bench layer_id is layer_number - 1",
    ),
    SourceAnchor(
        "megatron/core/transformer/moe/moe_utils.py",
        (
            "def get_capacity(\n"
            "    num_tokens: int, num_experts: int, capacity_factor: float, "
            "min_capacity: Optional[int] = None\n) -> int:",
            # The ceil capacity formula the analysis binding relies on.
            "capacity = math.ceil((num_tokens / num_experts) * capacity_factor)",
            "def switch_load_balancing_loss_func(\n"
            "    probs: torch.Tensor,\n"
            "    tokens_per_expert: torch.Tensor,\n"
            "    total_num_tokens: int,",
            "def topk_routing_with_score_function(\n"
            "    logits: torch.Tensor,\n"
            "    topk: int,",
            "    precomputed_indices: Optional[torch.Tensor] = None,",
            "def apply_router_token_dropping(\n"
            "    routing_probs: torch.Tensor,\n"
            "    routing_map: torch.Tensor,\n"
            "    router_topk: int,\n"
            "    capacity_factor: float,\n"
            '    drop_policy: str = "probs",',
        ),
        "capacity arithmetic (ceil formula) and the pinned probs drop policy",
    ),
    SourceAnchor(
        "megatron/core/transformer/transformer_config.py",
        (
            # Exact dataclass field definitions. The CLI flags
            # --moe-router-score-function, --moe-router-enable-expert-bias
            # and --moe-router-bias-update-rate are GENERATED from these
            # fields by ArgumentGroupFactory(TransformerConfig) in
            # arguments.py; those flag spellings do not appear literally
            # in arguments.py at the pinned revision (verified against
            # the pinned checkout), so anchoring them there would flag a
            # correct tree. Anchor the fields that generate them.
            "moe_router_load_balancing_type: Union[str, List[str]] = \"aux_loss\"",
            "moe_router_score_function: Literal['softmax', 'sigmoid', 'sqrtsoftplus']"
            " = \"softmax\"",
            "moe_router_enable_expert_bias: bool = False",
            "moe_router_bias_update_rate: float = 1e-3",
            "moe_aux_loss_coeff: Union[float, List[float]] = 0.0",
        ),
        "dataclass fields generating the score-function / expert-bias / "
        "bias-rate CLI flags, plus the load-balancing and aux-loss fields",
    ),
    SourceAnchor(
        "megatron/core/distributed/finalize_model_grads.py",
        (
            "def _update_router_expert_bias(\n"
            "    model: List[torch.nn.Module],\n"
            "    config: TransformerConfig,\n"
            "    tp_dp_cp_group: Optional[torch.distributed.ProcessGroup] "
            "= None,\n):",
            "if config.moe_router_enable_expert_bias:",
            "def reset_model_temporary_tensors("
            "config: TransformerConfig, model: List[torch.nn.Module]):",
        ),
        "the global-batch bias update boundary the adapter replaces",
    ),
    SourceAnchor(
        "megatron/core/transformer/module.py",
        (
            "def mark_keep_in_fp32(tensor: torch.Tensor) -> torch.Tensor:",
            "def convert_module_to_dtype_except_fp32_marked(\n"
            "    module: torch.nn.Module, dtype: torch.dtype\n"
            ") -> torch.nn.Module:",
        ),
        "the fp32-buffer protection helper for Float16Module",
    ),
    SourceAnchor(
        "megatron/core/optimizer/optimizer.py",
        (
            "class ChainedOptimizer(MegatronOptimizer):",
            "class MixedPrecisionOptimizer(MegatronOptimizer):",
            "class FP32Optimizer(MegatronOptimizer):",
            "    def step(self):",
        ),
        "the optimizer step boundary used to detect skipped iterations",
    ),
    SourceAnchor(
        "megatron/training/arguments.py",
        (
            # Hand-written flags at the pinned revision (exact
            # add_argument call shapes).
            "group.add_argument('--moe-router-load-balancing-type', "
            "nargs='+', type=str,",
            "group.add_argument('--moe-aux-loss-coeff', type=float, "
            "nargs='+', default=0.0,",
            # The remaining builder flags (--moe-router-score-function,
            # --moe-router-enable-expert-bias,
            # --moe-router-bias-update-rate) are dataclass-generated:
            # ArgumentGroupFactory(TransformerConfig) emits them from
            # the transformer_config.py fields anchored above. The two
            # excluded names below are the fields excluded from
            # generation because their flags are hand-written above.
            "ArgumentGroupFactory(TransformerConfig, exclude=exclude)",
            '"moe_router_load_balancing_type",',
            '"moe_aux_loss_coeff",',
        ),
        "hand-written MoE CLI flags plus the ArgumentGroupFactory that "
        "generates the score-function/expert-bias/bias-rate flags from "
        "TransformerConfig fields (anchored in transformer_config.py)",
    ),
    SourceAnchor(
        "megatron/core/transformer/dot_product_attention.py",
        (
            "class DotProductAttention(MegatronModule):",
            "output_size = (query.size(1), query.size(2), query.size(0), key.size(0))",
        ),
        "local DotProductAttention path targeted by the env-gated SDPA patch",
    ),
    SourceAnchor(
        "megatron/core/transformer/mlp.py",
        (
            "self, hidden_states: torch.Tensor, "
            "per_token_scale: torch.Tensor | None = None, **kwargs",
            "output, output_bias = apply_module(self.linear_fc2)(",
            # verify_checkout() runs immediately before audit_pinned_source()
            # and requires megatron-mlp-view-safe-output-bias.patch to be
            # applied; anchoring the pre-patch `output += ...` line made
            # adapter.install() mathematically impossible to pass.
            "output = output + output_bias.unsqueeze(0) * "
            "per_token_scale.unsqueeze(-1)",
        ),
        "the expert-MLP path patched for the view-safe out-of-place add",
    ),
)


@dataclass(frozen=True)
class AuditResult:
    relative_path: str
    passed: bool
    missing: tuple[str, ...]
    rationale: str


def audit_pinned_source(
    root: Path, anchors: Sequence[SourceAnchor] = SOURCE_ANCHORS
) -> list[AuditResult]:
    """Run every anchor assertion against the checkout; returns results.

    Raises :class:`BenchError` only when the root does not exist; per-file
    failures are returned as failed results so the operator sees the full
    audit picture, and :func:`gate_audit` turns them into the verdict.
    """
    root = Path(root)
    if not root.is_dir():
        raise BenchError(f"megatron checkout {root} does not exist.")
    results: list[AuditResult] = []
    for anchor in anchors:
        file_path = root / anchor.relative_path
        if not file_path.is_file():
            results.append(
                AuditResult(
                    relative_path=anchor.relative_path,
                    passed=False,
                    missing=("<file missing>",),
                    rationale=anchor.rationale,
                )
            )
            continue
        text = file_path.read_text(encoding="utf-8", errors="replace")
        missing = tuple(
            substring for substring in anchor.required_substrings if substring not in text
        )
        results.append(
            AuditResult(
                relative_path=anchor.relative_path,
                passed=not missing,
                missing=missing,
                rationale=anchor.rationale,
            )
        )
    return results


def gate_audit(results: Sequence[AuditResult]) -> None:
    """Raise :class:`BenchError` when any anchor failed (Gate 1 verdict)."""
    failed = [result for result in results if not result.passed]
    if failed:
        lines = [
            f"  - {r.relative_path}: missing {list(r.missing)} ({r.rationale})"
            for r in failed
        ]
        raise BenchError(
            "pinned-source audit failed — the adapter cannot run against this "
            "revision:\n" + "\n".join(lines)
        )
    logger.info("pinned-source audit: %d anchors verified", len(results))
