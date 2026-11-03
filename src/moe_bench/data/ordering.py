"""Per-seed document order (dataset protocol section 5, item 5).

For a seed ``S``, training documents of one split are ordered by::

    SHA256(UTF8(order_salt + NUL + decimal_seed + NUL + document_id))

ascending by digest bytes with the document ID as tie-break. Both controller
arms within a seed consume this exact order; different seeds may use
different orders, which is what estimates seed-level variability in the
paired comparison.

The order file is written with contiguous zero-based ranks so the packing
stage can verify it consumed every document exactly once (no repetition,
dataset protocol section 7, check 6).
"""

from __future__ import annotations

import logging
from pathlib import Path

from moe_bench.data import hashing, jsonlio, paths
from moe_bench.data.errors import DataProtocolError, VerificationError
from moe_bench.data.manifest import OrderManifest, utc_now_iso
from moe_bench.data.splits import load_splits_manifest
from moe_bench.settings import Settings

logger = logging.getLogger(__name__)


def build_order(
    settings: Settings, dataset: Path, build: Path, seed: int, split: str = "train"
) -> OrderManifest:
    """Materialize the per-seed document order for one split."""
    if type(seed) is not int or seed < 0:
        raise DataProtocolError(f"seed must be a nonnegative integer, got {seed!r}.")
    splits_manifest = load_splits_manifest(build)
    documents_sha256 = splits_manifest.documents_sha256
    assignment_path = build / splits_manifest.assignment_file
    hashing.assert_file_sha256(
        assignment_path, splits_manifest.assignment_sha256, "split_assignment.jsonl"
    )
    documents_path = build / paths.DOCUMENTS_FILENAME
    hashing.assert_file_sha256(documents_path, documents_sha256, "documents.jsonl")

    order_salt = settings.data.salts.order
    document_ids: list[str] = []
    seen: set[str] = set()
    for row in jsonlio.iter_jsonl(assignment_path):
        if row["split"] != split:
            continue
        document_id = row["document_id"]
        if not isinstance(document_id, str) or not document_id:
            raise DataProtocolError(
                f"split_assignment.jsonl has an invalid document_id: {document_id!r}."
            )
        if document_id in seen:
            raise VerificationError(
                f"document id {document_id!r} appears more than once in the "
                f"{split} assignment."
            )
        seen.add(document_id)
        document_ids.append(document_id)

    ordered = sorted(document_ids, key=lambda d: hashing.order_sort_key(order_salt, seed, d))

    def order_rows():
        for rank, document_id in enumerate(ordered):
            yield {"rank": rank, "document_id": document_id}

    order_file = paths.order_filename(seed)
    order_path = build / order_file
    jsonlio.write_jsonl_atomic(order_path, order_rows())
    order_sha256 = hashing.sha256_file(order_path)

    manifest = OrderManifest(
        protocol_name=settings.protocol.name,
        seed=seed,
        split=split,
        order_salt=order_salt,
        order_file=order_file,
        order_sha256=order_sha256,
        document_count=len(ordered),
        documents_sha256=documents_sha256,
        assignment_sha256=splits_manifest.assignment_sha256,
        created_at_utc=utc_now_iso(),
    )
    manifest.validate()
    logger.info(
        "order for seed %d (%s): %d documents", seed, split, manifest.document_count
    )
    return manifest


def load_order_manifest(build: Path, seed: int) -> OrderManifest:
    """Load and validate the order manifest for one seed."""
    manifest_path = paths.stage_manifest_path(build, paths.order_stage_name(seed))
    if not manifest_path.exists():
        raise DataProtocolError(
            f"no order manifest for seed {seed} at {manifest_path}; run "
            "`moe-bench data build-order --seed` first."
        )
    manifest = OrderManifest.from_dict(jsonlio.read_json(manifest_path))
    manifest.validate()
    return manifest
