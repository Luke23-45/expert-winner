"""Document build from a verified FineWeb subset (Option 1 adapter).

The subset is the output of ``scripts/build_fineweb_subset.py``: a
``subset_500m/`` directory holding 15 parquet files plus
``subset_manifest.json`` and ``SHA256SUMS.txt``. This module builds
``documents.jsonl`` from that subset by reusing the exact ``moe-bench``
document-build logic -- it never reimplements dedup or splitting. The split
itself is unchanged: ``moe-bench data assign-splits`` runs afterwards on the
produced ``documents.jsonl`` exactly as for a full-pool build.

Flow (``build_documents_from_subset``):

1. Resolve and load the subset manifest, then recompute the SHA-256 (and
   byte size) of every subset parquet file and fail closed on any mismatch,
   missing file, or extra parquet file -- before any row is read. The
   30.6 GB raw shards are never opened.
2. Resolve the data revision (pinned config first, else the resolved source
   manifest, logged explicitly -- never a silent default) and require the
   acquisition manifest to agree.
3. Run the single shared dedup core
   (``moe_bench.data.documents.build_documents_from_shards``) over the
   subset files in sorted filename order.
4. Write ``subset_provenance.json`` into the build directory, recording the
   subset manifest hash, counts, file list, and upstream acquisition
   identity. The strict ``DocumentsManifest`` / ``SplitManifest`` schemas
   are not changed.

Shard names: ``tokenize`` re-reads source text via ``raw_dir / <shard>``
(see ``moe_bench.data.packing.tokenize_build``), so the subset shard names
are recorded as paths relative to the raw directory
(``../subset_500m/000_00000.parquet``). They sort in the same order as the
bare subset filenames, and no downstream stage is modified.

Build identity: the subset build uses the same build directory a full-pool
build would (the identity binds the acquisition manifest, tokenizer, and
rules, which are identical). This build directory IS the subset build; a
full-pool build must not be run into the same data root afterwards --
builds are immutable and the stage gates will refuse to overwrite it.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from moe_bench.data import hashing, jsonlio, paths
from moe_bench.data.acquire import load_source_files_manifest
from moe_bench.data.documents import build_documents_from_shards
from moe_bench.data.errors import DataProtocolError, ManifestError
from moe_bench.data.manifest import (
    DocumentsManifest,
    SourceManifest,
    utc_now_iso,
)
from moe_bench.data.source import load_source_manifest
from moe_bench.settings import Settings

logger = logging.getLogger(__name__)

SUBSET_MANIFEST_FILENAME = "subset_manifest.json"
SUBSET_SUMS_FILENAME = "SHA256SUMS.txt"
SUBSET_PROVENANCE_FILENAME = "subset_provenance.json"

_HEX_DIGITS = frozenset("0123456789abcdef")


@dataclass(frozen=True)
class SubsetFile:
    """One verified subset parquet file (from ``subset_manifest.json``)."""

    filename: str
    sha256: str
    num_rows: int
    total_tokens: int
    size_bytes: int


@dataclass(frozen=True)
class SubsetVerification:
    """Result of verifying a subset manifest and its parquet files."""

    manifest_path: Path
    manifest_sha256: str
    subset_dir: Path
    files: tuple[SubsetFile, ...]  # sorted by filename
    total_rows: int
    total_tokens: int
    target_total_tokens: int
    strategy: str


def resolve_subset_manifest(path: str | Path) -> Path:
    """Resolve a ``--subset-manifest`` argument to the subset manifest file.

    Accepts the manifest file itself or the subset directory holding it.
    """
    candidate = Path(path)
    manifest_path = (
        candidate / SUBSET_MANIFEST_FILENAME if candidate.is_dir() else candidate
    )
    if not manifest_path.is_file():
        raise DataProtocolError(
            f"subset manifest not found at {manifest_path}; pass the path to "
            f"{SUBSET_MANIFEST_FILENAME} (or the subset directory holding it)."
        )
    return manifest_path


def _require_int(value: Any, where: str) -> int:
    if type(value) is not int or value < 0:
        raise ManifestError(f"{where} must be a nonnegative integer, got {value!r}.")
    return value


def _require_hex256(value: Any, where: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(ch not in _HEX_DIGITS for ch in value)
    ):
        raise ManifestError(f"{where} must be a 64-character lowercase hex SHA-256.")
    return value


def _parse_subset_file(entry: Any, where: str) -> SubsetFile:
    if not isinstance(entry, dict):
        raise ManifestError(f"{where} must be an object.")
    for key in ("file", "sha256", "num_rows", "total_tokens", "size_bytes"):
        if key not in entry:
            raise ManifestError(f"{where} is missing required key {key!r}.")
    filename = entry["file"]
    if (
        not isinstance(filename, str)
        or not filename
        or "/" in filename
        or "\\" in filename
        or filename in (".", "..")
    ):
        raise ManifestError(
            f"{where}.file must be a bare parquet filename, got {filename!r}."
        )
    if not filename.endswith(".parquet"):
        raise ManifestError(
            f"{where}.file must end with '.parquet', got {filename!r}."
        )
    return SubsetFile(
        filename=filename,
        sha256=_require_hex256(entry["sha256"], f"{where}.sha256"),
        num_rows=_require_int(entry["num_rows"], f"{where}.num_rows"),
        total_tokens=_require_int(entry["total_tokens"], f"{where}.total_tokens"),
        size_bytes=_require_int(entry["size_bytes"], f"{where}.size_bytes"),
    )


def load_subset_manifest(manifest_path: Path) -> Mapping[str, Any]:
    """Load and structurally validate a subset manifest (no file hashing)."""
    payload = jsonlio.read_json(manifest_path)
    for key in ("summary", "verified_outputs"):
        if key not in payload:
            raise ManifestError(
                f"subset manifest {manifest_path} is missing required key {key!r}."
            )
    summary = payload["summary"]
    if not isinstance(summary, dict):
        raise ManifestError(
            f"subset manifest {manifest_path}: 'summary' must be an object."
        )
    for key in ("total_rows_written", "total_tokens_written", "num_input_shards"):
        if key not in summary:
            raise ManifestError(
                f"subset manifest {manifest_path}: summary is missing {key!r}."
            )
    verified = payload["verified_outputs"]
    if not isinstance(verified, list) or not verified:
        raise ManifestError(
            f"subset manifest {manifest_path}: 'verified_outputs' must be a "
            "non-empty list."
        )
    return payload


def _verify_sums_file(
    sums_path: Path,
    manifest_sha256: str,
    files: Sequence[SubsetFile],
) -> None:
    """Cross-check SHA256SUMS.txt against the manifest and the files."""
    expected: dict[str, str] = {info.filename: info.sha256 for info in files}
    expected[SUBSET_MANIFEST_FILENAME] = manifest_sha256
    seen: dict[str, str] = {}
    for line_number, line in enumerate(
        sums_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) != 2:
            raise ManifestError(
                f"{sums_path}:{line_number}: expected '<sha256>  <filename>'."
            )
        digest, name = parts
        seen[name] = _require_hex256(digest, f"{sums_path}:{line_number}")
    if seen != expected:
        missing = sorted(set(expected) - set(seen))
        extra = sorted(set(seen) - set(expected))
        mismatched = sorted(
            name for name in expected if name in seen and seen[name] != expected[name]
        )
        raise ManifestError(
            f"{sums_path} does not match the verified subset: missing {missing}, "
            f"extra {extra}, mismatched {mismatched}."
        )


def verify_subset(manifest_path: str | Path) -> SubsetVerification:
    """Verify a subset manifest and every subset parquet file by SHA-256.

    Recomputes the SHA-256 (and byte size) of each listed parquet file and
    fails closed on any mismatch, missing file, or extra parquet file in the
    subset directory. Also cross-checks the manifest's recorded counts
    against the per-file sums, and the manifest's own hash against
    SHA256SUMS.txt when that file is present. No rows are read here.
    """
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        raise DataProtocolError(f"subset manifest not found: {manifest_path}")
    subset_dir = manifest_path.parent
    payload = load_subset_manifest(manifest_path)
    manifest_sha256 = hashing.sha256_file(manifest_path)

    summary = payload["summary"]
    total_rows = _require_int(
        summary["total_rows_written"], "subset summary.total_rows_written"
    )
    total_tokens = _require_int(
        summary["total_tokens_written"], "subset summary.total_tokens_written"
    )
    num_input_shards = _require_int(
        summary["num_input_shards"], "subset summary.num_input_shards"
    )

    files = tuple(
        sorted(
            (
                _parse_subset_file(entry, f"subset verified_outputs[{i}]")
                for i, entry in enumerate(payload["verified_outputs"])
            ),
            key=lambda info: info.filename,
        )
    )
    filenames = [info.filename for info in files]
    if len(set(filenames)) != len(filenames):
        raise ManifestError(
            f"subset manifest {manifest_path} lists duplicate filenames."
        )
    if len(files) != num_input_shards:
        raise ManifestError(
            f"subset manifest {manifest_path}: num_input_shards={num_input_shards} "
            f"but {len(files)} verified output files."
        )

    on_disk = sorted(path.name for path in subset_dir.glob("*.parquet"))
    if on_disk != filenames:
        raise DataProtocolError(
            f"subset directory {subset_dir} parquet files {on_disk} do not match "
            f"the manifest's verified outputs {filenames}; refusing to build "
            "from a subset whose files changed since it was written."
        )

    for info in files:
        local_path = subset_dir / info.filename
        actual_size = local_path.stat().st_size
        if actual_size != info.size_bytes:
            raise DataProtocolError(
                f"subset file {info.filename}: {actual_size} bytes on disk, "
                f"manifest records {info.size_bytes}."
            )
        actual_sha256 = hashing.sha256_file(local_path)
        if actual_sha256 != info.sha256:
            raise DataProtocolError(
                f"subset file {info.filename}: SHA-256 mismatch (expected "
                f"{info.sha256}, got {actual_sha256})."
            )

    if sum(info.num_rows for info in files) != total_rows:
        raise ManifestError(
            f"subset manifest {manifest_path}: per-file num_rows sum does not "
            f"equal summary.total_rows_written ({total_rows})."
        )
    if sum(info.total_tokens for info in files) != total_tokens:
        raise ManifestError(
            f"subset manifest {manifest_path}: per-file total_tokens sum does not "
            f"equal summary.total_tokens_written ({total_tokens})."
        )

    sums_path = subset_dir / SUBSET_SUMS_FILENAME
    if sums_path.is_file():
        _verify_sums_file(sums_path, manifest_sha256, files)
    else:
        logger.info(
            "no %s in %s; skipping the manifest cross-check",
            SUBSET_SUMS_FILENAME,
            subset_dir,
        )

    config = payload.get("config")
    if not isinstance(config, dict):
        raise ManifestError(
            f"subset manifest {manifest_path}: 'config' must be an object."
        )
    target_total_tokens = config.get("target_total_tokens")
    if type(target_total_tokens) is not int or target_total_tokens < 1:
        raise ManifestError(
            "subset manifest config.target_total_tokens must be a positive integer."
        )
    strategy = config.get("strategy")
    if not isinstance(strategy, str) or not strategy:
        raise ManifestError(
            "subset manifest config.strategy must be a non-empty string."
        )

    return SubsetVerification(
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha256,
        subset_dir=subset_dir,
        files=files,
        total_rows=total_rows,
        total_tokens=total_tokens,
        target_total_tokens=target_total_tokens,
        strategy=strategy,
    )


def subset_shard_entries(
    verification: SubsetVerification, dataset: Path
) -> list[tuple[str, Path]]:
    """Ordered ``(shard_name, shard_path)`` pairs for the verified subset.

    Files are ordered by sorted filename. The shard name is the subset
    file's path relative to the raw directory (``../subset_500m/<file>``)
    because ``tokenize`` re-reads source text via ``raw_dir / <shard>``;
    this keeps tokenize, build-order, pack, and export working with zero
    changes to those stages.
    """
    raw_directory = paths.raw_dir(dataset)
    entries: list[tuple[str, Path]] = []
    for info in verification.files:
        shard_path = verification.subset_dir / info.filename
        shard_name = os.path.relpath(shard_path, raw_directory)
        entries.append((shard_name, shard_path))
    return entries


def resolve_subset_revision(
    settings: Settings, dataset: Path
) -> tuple[str, SourceManifest]:
    """Revision for a subset build, plus the resolved source manifest.

    Prefers the pinned ``settings.data.revision``. When the config leaves
    it null, reads the revision from the resolved source manifest (Gate 0
    identity) and logs the source explicitly -- never a silent default.
    """
    source = load_source_manifest(settings, dataset)
    if settings.data.revision is not None:
        return settings.data.revision, source
    logger.info(
        "data.revision is not pinned in config; using revision %s from the "
        "resolved source manifest %s",
        source.revision,
        paths.resolved_source_path(dataset),
    )
    return source.revision, source


def write_subset_provenance(
    build: Path,
    verification: SubsetVerification,
    source: SourceManifest,
    revision: str,
    documents_manifest: DocumentsManifest,
) -> Path:
    """Write ``subset_provenance.json`` into the build directory (atomic).

    Records the subset manifest hash, counts, file list, and upstream
    acquisition identity. Every value comes from a manifest; nothing here
    is hardcoded.
    """
    provenance: dict[str, Any] = {
        "subset_manifest_sha256": verification.manifest_sha256,
        "subset_total_tokens": verification.total_tokens,
        "subset_total_rows": verification.total_rows,
        "subset_target_tokens": verification.target_total_tokens,
        "subset_strategy": verification.strategy,
        "subset_file_count": len(verification.files),
        "subset_files": [
            {
                "file": info.filename,
                "sha256": info.sha256,
                "num_rows": info.num_rows,
                "total_tokens": info.total_tokens,
                "size_bytes": info.size_bytes,
            }
            for info in verification.files
        ],
        "upstream": {
            "repo_id": source.repo_id,
            "dataset_config": source.dataset_config,
            "revision": revision,
        },
        "documents": {
            "document_count": documents_manifest.document_count,
            "discarded_count": documents_manifest.discarded_count,
            "empty_text_count": documents_manifest.empty_text_count,
            "fallback_id_count": documents_manifest.fallback_id_count,
        },
        "created_at_utc": utc_now_iso(),
    }
    provenance_path = build / SUBSET_PROVENANCE_FILENAME
    jsonlio.write_json_atomic(provenance_path, provenance)
    return provenance_path


def build_documents_from_subset(
    settings: Settings,
    dataset: Path,
    build: Path,
    subset_manifest_path: str | Path,
) -> DocumentsManifest:
    """Build ``documents.jsonl`` from a verified FineWeb subset.

    Verifies the subset manifest and every subset parquet file by SHA-256
    before any row is read, resolves the data revision, requires the
    acquisition manifest to agree, then runs the shared dedup core over the
    subset files in sorted filename order and records subset provenance in
    the build directory. The raw shards are never opened.
    """
    manifest_path = resolve_subset_manifest(subset_manifest_path)
    verification = verify_subset(manifest_path)
    logger.info(
        "subset verified: %d files, %d rows, %d tokens (manifest %s)",
        len(verification.files),
        verification.total_rows,
        verification.total_tokens,
        verification.manifest_sha256,
    )
    revision, source = resolve_subset_revision(settings, dataset)
    acquisition = load_source_files_manifest(settings, dataset)
    if acquisition.revision != revision:
        raise DataProtocolError(
            f"acquisition record revision {acquisition.revision} does not match "
            f"the subset build revision {revision}."
        )
    shard_entries = subset_shard_entries(verification, dataset)
    documents_manifest = build_documents_from_shards(
        settings, revision, shard_entries, build
    )
    provenance_path = write_subset_provenance(
        build, verification, source, revision, documents_manifest
    )
    logger.info("subset provenance written to %s", provenance_path)
    return documents_manifest
