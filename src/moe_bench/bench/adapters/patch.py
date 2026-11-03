"""Compatibility patch for the pinned Megatron checkout.

The pinned Megatron revision returns a row-parallel output as a view from a
custom autograd function, so the in-place ``output += output_bias...`` in
the expert MLP path is rejected by current PyTorch. The launcher applies
exactly one recorded patch (out-of-place add) and nothing else; this module
is the fail-closed authority for verifying and applying it.

Provenance: the patch bytes are vendored in ``patches/`` and pinned by
SHA-256 below. The clean-room adapter accepts a checkout whose HEAD matches
the pinned commit AND whose entire working-tree diff equals these bytes —
any other edit invalidates the run (benchmark protocol sections 4.1 and
13.1).
"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

from moe_bench.data import hashing
from moe_bench.data.errors import BenchError

logger = logging.getLogger(__name__)

PATCH_DIR = Path(__file__).resolve().parent / "patches"
PATCH_FILENAME = "megatron-mlp-view-safe-output-bias.patch"
PATCH_SHA256 = "ccc532382f85aea5b3383f68623ad8063845c50941877ff8d0d49ca8cd12bbc4"
PATCHED_RELATIVE_PATH = "megatron/core/transformer/mlp.py"

PINNED_MEGATRON_COMMIT = "62c063f2b731b57b1c2031b2b4f4c6a769271ccb"


def patch_bytes() -> bytes:
    """The vendored patch bytes, re-verified against the pinned digest."""
    path = PATCH_DIR / PATCH_FILENAME
    digest = hashing.sha256_file(path)
    if digest != PATCH_SHA256:
        raise BenchError(
            f"vendored patch {path} has sha256 {digest}; the pinned digest is "
            f"{PATCH_SHA256}. The adapter package is corrupt or was edited."
        )
    return path.read_bytes()


def _git(root: Path, *args: str, text: bool = True) -> str | bytes:
    completed = subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, check=False, text=text
    )
    if completed.returncode != 0:
        stderr = completed.stderr
        raise BenchError(
            f"git {' '.join(args)} failed in {root}: "
            f"{stderr.decode() if isinstance(stderr, bytes) else stderr}"
        )
    return completed.stdout


def verify_checkout(root: Path) -> str:
    """Verify the checkout state for the adapter; returns the HEAD sha.

    Fails closed unless: HEAD equals the pinned commit, the working tree is
    empty or exactly the recorded patch (same path, byte-identical diff),
    and the vendored patch digest matches.
    """
    patch_bytes()  # fail first if the vendored patch is corrupt
    root = Path(root)
    head = _git(root, "rev-parse", "HEAD").strip()
    if head != PINNED_MEGATRON_COMMIT:
        raise BenchError(
            f"unsupported Megatron checkout {head}; the adapter pins "
            f"{PINNED_MEGATRON_COMMIT}. Review source changes and update the "
            "adapter deliberately (one adapter per revision)."
        )
    status = _git(root, "status", "--porcelain", "--untracked-files=all").splitlines()
    modified = sorted(
        line.split(maxsplit=1)[1].strip() for line in status if line.strip()
    )
    if not modified:
        raise BenchError(
            "the compatibility patch is not applied; the launcher must apply "
            "it before the adapter runs (the pinned source crashes without it)."
        )
    if modified != [PATCHED_RELATIVE_PATH]:
        raise BenchError(
            f"the checkout contains edits outside the recorded patch: {modified}."
        )
    diff = _git(root, "diff", "--binary", "--no-ext-diff", text=False)
    if diff != patch_bytes():
        raise BenchError(
            "the working-tree diff does not equal the pinned patch bytes; "
            "restore the checkout and reapply the recorded patch."
        )
    logger.info("megatron checkout verified: %s with the pinned patch", head[:12])
    return head


def apply_patch(root: Path) -> None:
    """Apply the vendored patch to a clean pinned checkout (idempotent-ish:
    refuses if anything is already dirty)."""
    patch_bytes()
    root = Path(root)
    status = _git(root, "status", "--porcelain").splitlines()
    if any(line.strip() for line in status):
        raise BenchError(
            f"checkout {root} is dirty; refusing to apply the patch on top of "
            "unverified edits."
        )
    head = _git(root, "rev-parse", "HEAD").strip()
    if head != PINNED_MEGATRON_COMMIT:
        raise BenchError(
            f"checkout HEAD {head} != pinned {PINNED_MEGATRON_COMMIT}; refusing "
            "to apply the compatibility patch."
        )
    patch_file = PATCH_DIR / PATCH_FILENAME
    completed = subprocess.run(
        ["git", "-C", str(root), "apply", "--whitespace=nowarn", str(patch_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raise BenchError(
            f"git apply failed: {completed.stderr.strip()} — the pinned source "
            "does not match the patch context; audit the revision."
        )
    verify_checkout(root)
