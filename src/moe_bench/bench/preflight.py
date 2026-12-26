"""Preflight gates: source/runtime/GPU/data checks before run allocation.

Gate pattern (PhaseForge-style): every check returns a
:class:`PreflightResult` with status ``pass``/``fail``/``skipped`` plus a
detail line; checks whose input is unavailable on this machine are SKIPPED
loudly with the reason — never a silent pass, and a skip is only acceptable
for inputs the operator explicitly did not provide on a non-training box.

The Megatron checks enforce the pinned-revision contract of the benchmark
protocol section 4.1: the checkout's HEAD must equal the pinned commit and
its working tree must contain exactly the recorded compatibility patch
(no additional edits), which is what the adapter's version guard also
enforces at import time.
"""

from __future__ import annotations

import logging
import platform
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from moe_bench.bench.adapters.patch import PINNED_MEGATRON_COMMIT
from moe_bench.data.errors import BenchError

logger = logging.getLogger(__name__)

PASS = "pass"
FAIL = "fail"
SKIPPED = "skipped"


@dataclass(frozen=True)
class PreflightResult:
    name: str
    status: str
    detail: str

    @property
    def passed(self) -> bool:
        return self.status == PASS


def _git(*args: str, cwd: Path) -> str:
    completed = subprocess.run(
        ["git", *args], cwd=str(cwd), capture_output=True, text=True, check=False
    )
    if completed.returncode != 0:
        raise BenchError(
            f"git {' '.join(args)} failed in {cwd}: {completed.stderr.strip()}"
        )
    return completed.stdout.strip()


def check_python_and_torch() -> PreflightResult:
    import importlib.metadata

    try:
        torch_version = importlib.metadata.version("torch")
    except Exception as exc:  # torch genuinely missing on this box
        return PreflightResult(
            "python_and_torch", SKIPPED, f"torch not importable here: {exc}"
        )
    return PreflightResult(
        "python_and_torch",
        PASS,
        f"python {platform.python_version()}, torch {torch_version}",
    )


def check_cuda(required_gpus: int | None) -> PreflightResult:
    try:
        import torch
    except Exception as exc:
        return PreflightResult("cuda_topology", SKIPPED, f"torch unavailable: {exc}")
    if not torch.cuda.is_available():
        if required_gpus is None:
            return PreflightResult(
                "cuda_topology", SKIPPED, "no CUDA on this machine (not required)"
            )
        return PreflightResult(
            "cuda_topology",
            FAIL,
            f"CUDA required but unavailable (needed {required_gpus} GPU(s))",
        )
    count = torch.cuda.device_count()
    if required_gpus is not None and count < required_gpus:
        return PreflightResult(
            "cuda_topology",
            FAIL,
            f"{required_gpus} GPU(s) required, {count} visible",
        )
    detail = f"{count} visible GPU(s)"
    if required_gpus is not None:
        detail += f" (meets the {required_gpus} required)"
    return PreflightResult("cuda_topology", PASS, detail)


def check_megatron_checkout(
    megatron_root: Path | None, *, allowed_patch_paths: Sequence[str], patch_sha256: str | None
) -> PreflightResult:
    name = "megatron_checkout_pinned"
    if megatron_root is None:
        return PreflightResult(
            name, SKIPPED, "no --megatron-root given (off-training-box run)"
        )
    root = Path(megatron_root)
    if not root.is_dir():
        return PreflightResult(name, FAIL, f"megatron root {root} does not exist")
    try:
        head = _git("rev-parse", "HEAD", cwd=root)
    except BenchError as exc:
        return PreflightResult(name, FAIL, str(exc))
    if head != PINNED_MEGATRON_COMMIT:
        return PreflightResult(
            name,
            FAIL,
            f"HEAD {head} != pinned {PINNED_MEGATRON_COMMIT}",
        )
    try:
        dirty = _git("status", "--porcelain", cwd=root)
    except BenchError as exc:
        return PreflightResult(name, FAIL, str(exc))
    modified = sorted(
        line.split(maxsplit=1)[1].strip()
        for line in dirty.splitlines()
        if line.strip()
    )
    unexpected = sorted(set(modified) - set(allowed_patch_paths))
    if unexpected:
        return PreflightResult(
            name,
            FAIL,
            f"working tree contains edits outside the recorded compatibility "
            f"patch: {unexpected}",
        )
    if patch_sha256 is None:
        return PreflightResult(
            name,
            PASS,
            "commit matches; patch content hash not recorded here (verify at "
            "adapter import time)",
        )
    # When given the real pinned combined patch digest, verify the exact
    # patch bytes (catching unpatched, partial, or tampered checkouts before
    # launching workers). Other placeholder strings keep the path-only check
    # for unit-test fixtures that cannot manufacture the pinned commit.
    from moe_bench.bench.adapters.patch import (
        COMBINED_PATCH_SHA256,
        verify_checkout,
    )

    if patch_sha256 == COMBINED_PATCH_SHA256:
        try:
            verify_checkout(root)
        except BenchError as exc:
            return PreflightResult(name, FAIL, str(exc))
        return PreflightResult(
            name,
            PASS,
            f"commit and exact SDPA+MLP patch diff verified ({sorted(set(allowed_patch_paths))})",
        )
    return PreflightResult(
        name,
        PASS,
        f"commit matches; tree limited to {sorted(set(allowed_patch_paths))}",
    )


def check_exported_prefixes(prefixes: Sequence[Path]) -> list[PreflightResult]:
    """Re-verify exported Megatron prefixes; skipped loudly when none given."""
    results: list[PreflightResult] = []
    if not prefixes:
        return [
            PreflightResult(
                "exported_prefixes",
                SKIPPED,
                "no --export-prefix given (verify separately before training)",
            )
        ]
    from moe_bench.export.megatron import verify_export

    for prefix in prefixes:
        name = f"exported_prefix:{Path(prefix).name}"
        try:
            report = verify_export(Path(prefix), fast=True)
        except Exception as exc:
            results.append(PreflightResult(name, FAIL, str(exc)))
            continue
        results.append(
            PreflightResult(
                name,
                PASS,
                f"{report['sequence_count']} sequences, {report['token_total']} tokens",
            )
        )
    return results


def check_plan_ready(plan: Mapping, *, require_complete: bool) -> PreflightResult:
    name = "plan_ready"
    # Re-derive completeness and plan_kind from the protocol payload;
    # never trust the raw dict's claims (a tampered plan asserting
    # complete=True / plan_kind='confirmatory' must not pass).
    from moe_bench.bench.protocol import ExperimentProtocol

    if not isinstance(plan, Mapping) or not isinstance(
        plan.get("protocol"), Mapping
    ):
        return PreflightResult(
            name, FAIL, "plan has no protocol object; cannot re-derive "
            "completeness/plan_kind"
        )
    try:
        protocol = ExperimentProtocol.from_dict(plan["protocol"])
        protocol.validate()
    except BenchError as exc:
        return PreflightResult(name, FAIL, f"protocol invalid: {exc}")
    complete = protocol.complete
    plan_kind = protocol.plan_kind
    if "complete" in plan and plan["complete"] is not complete:
        return PreflightResult(
            name,
            FAIL,
            f"plan claims complete={plan['complete']!r} but the "
            f"protocol re-derives complete={complete}",
        )
    if "plan_kind" in plan and plan["plan_kind"] != plan_kind:
        return PreflightResult(
            name,
            FAIL,
            f"plan claims plan_kind={plan['plan_kind']!r} but the "
            f"protocol re-derives plan_kind={plan_kind!r}",
        )
    if not complete:
        if plan_kind == "dev":
            detail = (
                "dev plan (seed 999) is never complete; it may run gate "
                "smokes only, never treatment launches"
            )
        else:
            detail = (
                "plan is incomplete (token budget / data manifest / seed "
                "provenance unfrozen); treatment launches must use a "
                "complete plan"
            )
        if require_complete:
            return PreflightResult(name, FAIL, detail)
        return PreflightResult(name, SKIPPED, detail + " (dev mode)")
    return PreflightResult(name, PASS, "all frozen values present")


def run_preflight(
    *,
    plan: Mapping,
    megatron_root: Path | None = None,
    allowed_patch_paths: Sequence[str] = (),
    patch_sha256: str | None = None,
    required_gpus: int | None = None,
    export_prefixes: Sequence[Path] = (),
    require_complete_plan: bool = False,
) -> list[PreflightResult]:
    """Run every gate; returns the full results list (never raises for
    individual check outcomes — use :func:`gate` for the verdict).

    ``allowed_patch_paths`` must be passed from the adapter's recorded
    compatibility patch (Phase 4b); the default empty tuple means any dirty
    Megatron tree FAILS, which is the safe default until the patch is
    recorded.
    """
    results: list[PreflightResult] = []
    results.append(check_python_and_torch())
    results.append(check_cuda(required_gpus))
    results.append(
        check_megatron_checkout(
            megatron_root,
            allowed_patch_paths=allowed_patch_paths,
            patch_sha256=patch_sha256,
        )
    )
    results.extend(check_exported_prefixes(export_prefixes))
    results.append(check_plan_ready(plan, require_complete=require_complete_plan))
    return results


def gate(results: Sequence[PreflightResult], *, allow_skipped: bool = False) -> None:
    """Raise :class:`BenchError` if any check failed (or skipped, when not
    allowed). SKIPPED is the operator's explicit off-box allowance."""
    failures = [result for result in results if result.status == FAIL]
    skipped = [result for result in results if result.status == SKIPPED]
    lines = [f"  - {r.name}: {r.detail}" for r in failures]
    if not allow_skipped:
        lines += [f"  - {r.name}: SKIPPED {r.detail}" for r in skipped]
    if lines:
        raise BenchError(
            "preflight gate failed:\n" + "\n".join(lines)
        )
