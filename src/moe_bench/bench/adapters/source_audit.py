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
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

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
            "class TopKRouter",
            "def routing",
            "_apply_expert_bias",
            "local_tokens_per_expert",
            "apply_router_token_dropping",
            "apply_z_loss",
            "self.quantile_balancing",
            "precomputed_indices",
            "expert_bias",
            "sigmoid",
            "def quantile_balancing",
            "topk_routing_with_score_function",
            "tp_dp_cp_group",
        ),
        "router hook surface: routing, bias application, post-drop counters, "
        "and the pinned sigmoid score function (expert bias requires it)",
    ),
    SourceAnchor(
        "megatron/core/transformer/moe/moe_utils.py",
        (
            "def get_capacity",
            "def switch_load_balancing_loss_func",
            "probs",
        ),
        "capacity arithmetic and the pinned probs drop policy",
    ),
    SourceAnchor(
        "megatron/core/transformer/transformer_config.py",
        (
            "moe_router_enable_expert_bias",
            "moe_router_load_balancing_type",
            "moe_router_score_function",
        ),
        "configuration fields used to provision persistent controller bias and route mode",
    ),
    SourceAnchor(
        "megatron/core/distributed/finalize_model_grads.py",
        (
            "_update_router_expert_bias",
            "expert_bias",
            "config.moe_router_enable_expert_bias",
            "reset_model_temporary_tensors",
        ),
        "the global-batch bias update boundary the adapter replaces",
    ),
    SourceAnchor(
        "megatron/core/transformer/module.py",
        (
            "def mark_keep_in_fp32",
            "keep_in_fp32",
            "convert_module_to_dtype_except_fp32_marked",
        ),
        "the fp32-buffer protection helper for Float16Module",
    ),
    SourceAnchor(
        "megatron/core/optimizer/optimizer.py",
        (
            "class ChainedOptimizer",
            "class MixedPrecisionOptimizer",
            "class FP32Optimizer",
            "def step(",
        ),
        "the optimizer step boundary used to detect skipped iterations",
    ),
    SourceAnchor(
        "megatron/core/transformer/mlp.py",
        (
            "per_token_scale",
            "output_bias",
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


def audit_pinned_source(root: Path, anchors: Sequence[SourceAnchor] = SOURCE_ANCHORS) -> list[AuditResult]:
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
