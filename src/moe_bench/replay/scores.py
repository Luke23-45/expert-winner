"""Saved router-score blocks: the input artifact format for Track A.

Track A replays the formal controller over *fixed* score batches captured
from a real source (a pretrained MoE checkpoint's router, or a trained
baseline model), so that both controller arms see identical exogenous inputs
and the only difference is the count signal feeding the gauge update
(benchmark protocol section 2, Track A; section 6 primary mechanism
estimand).

On-disk format (one scores directory)::

    scores_manifest.json     # SourceScoresManifest (typed, fail-closed)
    blocks/<name>.npz        # one npz file with a single float64 array
                             # "scores" of shape (steps, T, E)

Each block's sha256 is recorded in the manifest and re-verified at load.
The manifest pins the provenance of the scores (which checkpoint, which
layer, how they were captured) in ``provenance``; the replay never infers
any of it. The checkpoint-to-scores *extractor* is a separate, explicitly
versioned adapter — it is not part of this module, so the replay stays
independent of any particular model implementation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

from moe_bench.data import hashing, jsonlio
from moe_bench.data.errors import ReplayError
from moe_bench.data.manifest import manifest_from_dict, utc_now_iso

logger = logging.getLogger(__name__)

SCORES_KEY = "scores"
BLOCKS_DIR_NAME = "blocks"
MANIFEST_FILENAME = "scores_manifest.json"
SCORES_DTYPE = "float64"


@dataclass(frozen=True)
class SourceScoresFile:
    """One score block file recorded in the manifest."""

    name: str
    steps: int
    sha256: str

    def validate(self) -> None:
        if not isinstance(self.name, str) or not self.name or "/" in self.name or "\\" in self.name:
            raise ReplayError(
                f"SourceScoresFile.name must be a bare file name, got {self.name!r}."
            )
        if type(self.steps) is not int or self.steps < 1:
            raise ReplayError("SourceScoresFile.steps must be a positive integer.")
        digest = self.sha256
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(ch not in "0123456789abcdef" for ch in digest)
        ):
            raise ReplayError(
                f"SourceScoresFile.sha256 must be a 64-char lowercase hex digest."
            )


@dataclass(frozen=True)
class SourceScoresManifest:
    """Identity and provenance of a saved score set."""

    protocol_name: str
    source_id: str
    description: str
    dtype: str
    tokens_per_batch: int
    experts: int
    top_k: int
    files: tuple[SourceScoresFile, ...]
    provenance: dict[str, str]
    created_at_utc: str

    def validate(self) -> None:
        if not isinstance(self.protocol_name, str) or not self.protocol_name:
            raise ReplayError("SourceScoresManifest.protocol_name is required.")
        if not isinstance(self.source_id, str) or not self.source_id:
            raise ReplayError("SourceScoresManifest.source_id is required.")
        if self.dtype != SCORES_DTYPE:
            raise ReplayError(
                f"scores dtype must be {SCORES_DTYPE!r}, got {self.dtype!r}."
            )
        for field_name in ("tokens_per_batch", "experts", "top_k"):
            value = getattr(self, field_name)
            if type(value) is not int or value < 1:
                raise ReplayError(f"SourceScoresManifest.{field_name} must be a positive integer.")
        if not (1 <= self.top_k <= self.experts):
            raise ReplayError(
                f"Require 1 <= top_k <= experts, got {self.top_k} and {self.experts}."
            )
        if not self.files:
            raise ReplayError("SourceScoresManifest.files must list at least one block.")
        names = [info.name for info in self.files]
        if len(set(names)) != len(names):
            raise ReplayError("SourceScoresManifest.files contains duplicate names.")
        for info in self.files:
            info.validate()
        if not isinstance(self.provenance, dict):
            raise ReplayError("SourceScoresManifest.provenance must be an object.")
        if not self.created_at_utc.endswith("Z"):
            raise ReplayError("SourceScoresManifest.created_at_utc must end in 'Z'.")

    @property
    def total_steps(self) -> int:
        return sum(info.steps for info in self.files)

    def to_dict(self) -> dict:
        import dataclasses

        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, obj: dict) -> "SourceScoresManifest":
        return manifest_from_dict(obj, cls)


def scores_block_path(scores_dir: Path, name: str) -> Path:
    return scores_dir / BLOCKS_DIR_NAME / name


def write_scores_block(
    scores_dir: Path,
    name: str,
    scores: np.ndarray,
    *,
    source_id: str,
    description: str,
    top_k: int,
    protocol_name: str,
    provenance: dict[str, str] | None = None,
    manifest_path: Path | None = None,
) -> SourceScoresManifest:
    """Write one score block and (re)write the manifest covering all blocks.

    Writing appends: the manifest is rebuilt from every block currently in
    ``blocks/`` so a scores directory is always self-consistent. npz
    containers are not byte-deterministic across writes, so the manifest
    records the digest of the file as written.
    """
    array = np.asarray(scores, dtype=np.float64)
    if array.ndim != 3:
        raise ReplayError(
            f"scores must be a (steps, T, E) array, got shape {array.shape}."
        )
    if not name.endswith(".npz") or "/" in name or "\\" in name:
        raise ReplayError(f"block name must be a bare '<name>.npz', got {name!r}.")
    blocks_dir = scores_dir / BLOCKS_DIR_NAME
    blocks_dir.mkdir(parents=True, exist_ok=True)
    out_path = blocks_dir / name
    if out_path.exists():
        raise ReplayError(f"score block {out_path} already exists; blocks are immutable.")
    np.savez_compressed(out_path, **{SCORES_KEY: array})

    files: list[SourceScoresFile] = []
    for existing in sorted(blocks_dir.glob("*.npz")):
        with np.load(existing) as payload:
            if SCORES_KEY not in payload:
                raise ReplayError(f"score block {existing} has no {SCORES_KEY!r} array.")
            block = payload[SCORES_KEY]
        files.append(
            SourceScoresFile(
                name=existing.name,
                steps=int(block.shape[0]),
                sha256=hashing.sha256_file(existing),
            )
        )
    manifest = SourceScoresManifest(
        protocol_name=protocol_name,
        source_id=source_id,
        description=description,
        dtype=SCORES_DTYPE,
        tokens_per_batch=int(array.shape[1]),
        experts=int(array.shape[2]),
        top_k=top_k,
        files=tuple(files),
        provenance=dict(provenance or {}),
        created_at_utc=utc_now_iso(),
    )
    manifest.validate()
    jsonlio.write_json_atomic(
        manifest_path or scores_dir / MANIFEST_FILENAME, manifest.to_dict()
    )
    logger.info(
        "wrote score block %s (%d steps); manifest covers %d block(s), %d steps",
        name,
        array.shape[0],
        len(files),
        manifest.total_steps,
    )
    return manifest


def load_scores_manifest(scores_dir: Path) -> SourceScoresManifest:
    """Load and validate the manifest from a scores directory."""
    path = scores_dir / MANIFEST_FILENAME
    if not path.exists():
        raise ReplayError(
            f"no scores manifest at {path}; create one with the scores export "
            "adapter or write_scores_block."
        )
    manifest = SourceScoresManifest.from_dict(jsonlio.read_json(path))
    manifest.validate()
    return manifest


def iter_score_batches(scores_dir: Path) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (global_step, scores) batches across blocks in manifest order.

    Every block file is re-hashed before reading and every batch is checked
    against the manifest geometry, so a corrupted or swapped block fails
    closed before its scores can influence a replay.
    """
    manifest = load_scores_manifest(scores_dir)
    step = 0
    for info in manifest.files:
        block_path = scores_block_path(scores_dir, info.name)
        if not block_path.is_file():
            raise ReplayError(f"score block missing on disk: {info.name}")
        digest = hashing.sha256_file(block_path)
        if digest != info.sha256:
            raise ReplayError(
                f"score block {info.name} content hash changed since the manifest "
                f"was written ({info.sha256} -> {digest})."
            )
        try:
            with np.load(block_path) as payload:
                block = np.asarray(payload[SCORES_KEY], dtype=np.float64)
        except ReplayError:
            raise
        except Exception as exc:
            raise ReplayError(
                f"score block {info.name} cannot be loaded (corrupt or truncated "
                f"container): {exc}"
            ) from exc
        if block.shape != (info.steps, manifest.tokens_per_batch, manifest.experts):
            raise ReplayError(
                f"score block {info.name} has shape {block.shape}; the manifest "
                f"records {(info.steps, manifest.tokens_per_batch, manifest.experts)}."
            )
        for index in range(block.shape[0]):
            yield step, np.ascontiguousarray(block[index])
            step += 1
