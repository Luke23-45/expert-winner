"""Split assignment by the salted document digest (dataset protocol 4.2).

For every retained document::

    digest = SHA256(UTF8(split_salt + NUL + dataset_commit + NUL + document_id))
    u      = unsigned_big_endian_integer(digest[0:8])
    u/2^64 <  train_max        -> train
    u/2^64 <  validation_max   -> validation
    otherwise                  -> test

evaluated over exact rationals (see :mod:`moe_bench.data.hashing`). The
assignment is written in the same order as ``documents.jsonl``; a second pass
performs the protocol's fail-closed audits before anything is recorded:

* every document ID appears exactly once (uniqueness after the dedup policy);
* no canonical-text hash is assigned to more than one split (the cross-split
  exact-duplicate audit; any overlap fails the manifest build).
"""

from __future__ import annotations

import logging
from pathlib import Path

from moe_bench.data import hashing, jsonlio, paths
from moe_bench.data.errors import DataProtocolError, VerificationError
from moe_bench.data.manifest import (
    DocumentRecord,
    SplitManifest,
    manifest_from_dict,
    utc_now_iso,
)
from moe_bench.data.documents import load_documents_manifest
from moe_bench.settings import Settings

logger = logging.getLogger(__name__)


def _record_from_row(row: dict) -> DocumentRecord:
    return manifest_from_dict(row, DocumentRecord)


def _audit_hash_splits(hash_splits: dict[str, set[str]]) -> None:
    """Fail closed if any canonical-text hash spans more than one split."""
    offenders = {
        canonical_hash: splits
        for canonical_hash, splits in hash_splits.items()
        if len(splits) > 1
    }
    if offenders:
        sample = sorted(offenders.items())[:5]
        raise VerificationError(
            "cross-split exact-duplicate audit failed: canonical-text hashes "
            f"assigned to multiple splits: {sample}; the dedup policy was "
            "violated or the split rule changed mid-build."
        )


def load_splits_manifest(build: Path) -> SplitManifest:
    """Load and validate the splits manifest from a build directory."""
    manifest_path = paths.stage_manifest_path(build, paths.SPLITS_STAGE)
    if not manifest_path.exists():
        raise DataProtocolError(
            f"no splits manifest at {manifest_path}; run `moe-bench data "
            "assign-splits` first."
        )
    manifest = SplitManifest.from_dict(jsonlio.read_json(manifest_path))
    manifest.validate()
    return manifest


def assign_splits(settings: Settings, dataset: Path, build: Path) -> SplitManifest:
    """Assign every retained document to train/validation/test."""
    documents_manifest = load_documents_manifest(build)
    documents_path = build / documents_manifest.documents_file
    hashing.assert_file_sha256(
        documents_path, documents_manifest.documents_sha256, "documents.jsonl"
    )

    split_salt = settings.data.salts.split
    revision = documents_manifest.revision
    train_max = settings.data.split_fractions.train_max
    validation_max = settings.data.split_fractions.validation_max

    # Pass 1: audits and counts. The canonical-hash -> splits map needs the
    # full pool; at pilot scale this is bounded and documented in this
    # module's design note. A full-pool build should run on a sized machine.
    counts = {split: 0 for split in ("train", "validation", "test")}
    hash_splits: dict[str, set[str]] = {}
    seen_ids: set[str] = set()
    for row in jsonlio.iter_jsonl(documents_path):
        record = _record_from_row(row)
        record.validate()
        if record.document_id in seen_ids:
            raise VerificationError(
                f"document id {record.document_id!r} appears more than once in "
                "documents.jsonl; the dedup policy guarantees uniqueness."
            )
        seen_ids.add(record.document_id)
        digest = hashing.split_digest(split_salt, revision, record.document_id)
        unit = hashing.split_unit(digest)
        split = hashing.assign_split(unit, train_max, validation_max)
        counts[split] += 1
        hash_splits.setdefault(record.canonical_text_sha256, set()).add(split)
    _audit_hash_splits(hash_splits)

    if sum(counts.values()) != documents_manifest.document_count:
        raise VerificationError(
            f"assigned {sum(counts.values())} documents but the documents manifest "
            f"records {documents_manifest.document_count}."
        )

    # Pass 2: write the assignment in documents.jsonl order.
    def assignment_rows():
        for row in jsonlio.iter_jsonl(documents_path):
            document_id = row["document_id"]
            digest = hashing.split_digest(split_salt, revision, document_id)
            unit = hashing.split_unit(digest)
            yield {
                "document_id": document_id,
                "split": hashing.assign_split(unit, train_max, validation_max),
            }

    assignment_path = build / paths.SPLIT_ASSIGNMENT_FILENAME
    jsonlio.write_jsonl_atomic(assignment_path, assignment_rows())
    assignment_sha256 = hashing.sha256_file(assignment_path)

    manifest = SplitManifest(
        protocol_name=settings.protocol.name,
        revision=revision,
        split_salt=split_salt,
        train_max=train_max,
        validation_max=validation_max,
        counts=counts,
        assignment_file=paths.SPLIT_ASSIGNMENT_FILENAME,
        assignment_sha256=assignment_sha256,
        documents_sha256=documents_manifest.documents_sha256,
        created_at_utc=utc_now_iso(),
    )
    manifest.validate()
    logger.info("split counts: %s", counts)
    return manifest
