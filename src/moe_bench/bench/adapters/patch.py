"""Compatibility patches for the pinned Megatron checkout.

The pinned Megatron revision needs exactly two recorded patches for the
single-T4 bench path:

1. ``megatron-sdpa-attention.patch`` (``dot_product_attention.py``) —
   env-gated ``MOE_SDPA=1`` path using ``SDPBackend.EFFICIENT_ATTENTION``.
   Validated on T4 (2026-12-15): 27.7 s/step with no recompute vs OOM on
   the unpatched manual fp32 softmax path (Stage 2b) and 38.3 s/step with
   selective recompute (Stage 2a).
2. ``megatron-mlp-view-safe-output-bias.patch`` (``mlp.py``) — out-of-place
   add fixing the row-parallel view error in the expert MLP path under
   current PyTorch.

Provenance: both patch files are vendored in ``patches/`` as LF bytes and
pinned by SHA-256 below. The clean-room adapter accepts a checkout whose
HEAD matches the pinned commit AND whose entire working-tree diff equals
their exact concatenation in ``git diff`` path order (``dot_product_attention.py``
before ``mlp.py``) — any other edit invalidates the run (benchmark protocol
sections 4.1 and 13.1).
"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

from moe_bench.data import hashing
from moe_bench.data.errors import BenchError

logger = logging.getLogger(__name__)

PATCH_DIR = Path(__file__).resolve().parent / "patches"

# Individual patch pins (LF bytes).
SDPA_PATCH_FILENAME = "megatron-sdpa-attention.patch"
SDPA_PATCH_SHA256 = "7657a7da349afa4d53e68423cf0d751497da7df82b84e398d93e5a722b2385af"
SDPA_PATCHED_RELATIVE_PATH = "megatron/core/transformer/dot_product_attention.py"

PATCH_FILENAME = "megatron-mlp-view-safe-output-bias.patch"
PATCH_SHA256 = "ccc532382f85aea5b3383f68623ad8063845c50941877ff8d0d49ca8cd12bbc4"
PATCHED_RELATIVE_PATH = "megatron/core/transformer/mlp.py"

# Alphabetical git-diff path order (dot_product_attention.py < mlp.py).
PATCH_SPECS: tuple[tuple[str, str, str], ...] = (
    (SDPA_PATCH_FILENAME, SDPA_PATCH_SHA256, SDPA_PATCHED_RELATIVE_PATH),
    (PATCH_FILENAME, PATCH_SHA256, PATCHED_RELATIVE_PATH),
)
PATCHED_RELATIVE_PATHS: tuple[str, ...] = tuple(path for _, _, path in PATCH_SPECS)
COMBINED_PATCH_SHA256 = "492f7a79ccbdc35ba4ef70f5e40bb709ee89f18918debfd6988ddd36aa19fc1c"

PINNED_MEGATRON_COMMIT = "62c063f2b731b57b1c2031b2b4f4c6a769271ccb"


def _verified_file_bytes(filename: str, expected_sha256: str) -> bytes:
    path = PATCH_DIR / filename
    digest = hashing.sha256_file(path)
    if digest != expected_sha256:
        raise BenchError(
            f"vendored patch {path} has sha256 {digest}; the pinned digest is "
            f"{expected_sha256}. The adapter package is corrupt or was edited."
        )
    return path.read_bytes()


def patch_bytes() -> bytes:
    """The vendored MLP compatibility patch bytes, re-verified against its digest."""
    return _verified_file_bytes(PATCH_FILENAME, PATCH_SHA256)


def sdpa_patch_bytes() -> bytes:
    """The vendored SDPA attention patch bytes, re-verified against its digest."""
    return _verified_file_bytes(SDPA_PATCH_FILENAME, SDPA_PATCH_SHA256)


def combined_patch_bytes() -> bytes:
    """Exact combined diff bytes in git-diff path order (SDPA + MLP)."""
    combined = b"".join(
        _verified_file_bytes(filename, digest) for filename, digest, _ in PATCH_SPECS
    )
    digest = hashing.sha256_bytes(combined)
    if digest != COMBINED_PATCH_SHA256:
        raise BenchError(
            f"combined vendored patches have sha256 {digest}; expected "
            f"{COMBINED_PATCH_SHA256}."
        )
    return combined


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

    Fails closed unless: HEAD equals the pinned commit, the working tree
    diff matches BOTH vendored patches byte-for-byte (no extra edits, no
    missing patch), and every vendored patch digest matches.
    """
    expected_diff = combined_patch_bytes()  # fail first if any vendored patch is corrupt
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
            "the required compatibility/SDPA patches are not applied; apply "
            "them before the adapter runs (the pinned source OOMs or crashes "
            "without them)."
        )
    expected_paths = sorted(PATCHED_RELATIVE_PATHS)
    if modified != expected_paths:
        raise BenchError(
            f"the checkout must contain exactly {expected_paths}; got {modified}."
        )
    # Pin --abbrev=9 so full and --depth=1 shallow clones emit the same index
    # line length as the vendored patches while still verifying exact blob SHAs.
    diff = _git(root, "diff", "--binary", "--no-ext-diff", "--abbrev=9", text=False)
    if diff != expected_diff:
        raise BenchError(
            "the working-tree diff does not equal the pinned patch bytes; "
            "restore the checkout and reapply the recorded patches."
        )
    logger.info(
        "megatron checkout verified: %s with pinned SDPA+MLP patches", head[:12]
    )
    return head


def apply_patch(root: Path) -> None:
    """Apply both vendored patches to a clean pinned checkout (refuses dirty trees)."""
    combined_patch_bytes()
    root = Path(root)
    status = _git(root, "status", "--porcelain").splitlines()
    if any(line.strip() for line in status):
        raise BenchError(
            f"checkout {root} is dirty; refusing to apply the patches on top of "
            "unverified edits."
        )
    head = _git(root, "rev-parse", "HEAD").strip()
    if head != PINNED_MEGATRON_COMMIT:
        raise BenchError(
            f"checkout HEAD {head} != pinned {PINNED_MEGATRON_COMMIT}; refusing "
            "to apply the compatibility patches."
        )
    for filename, _, _ in PATCH_SPECS:
        patch_file = PATCH_DIR / filename
        completed = subprocess.run(
            ["git", "-C", str(root), "apply", "--whitespace=nowarn", str(patch_file)],
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            raise BenchError(
                f"git apply {filename} failed: {completed.stderr.strip()} — "
                "the pinned source does not match the patch context; audit the revision."
            )
    verify_checkout(root)
