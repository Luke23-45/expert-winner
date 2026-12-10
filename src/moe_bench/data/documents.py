"""Document build: stable IDs, canonical text, and exact-duplicate removal
(dataset protocol sections 4 and 4.1).

Streaming design: shards are processed in the predeclared hash order, rows in
file order, so ``documents.jsonl`` is deterministic and sorted by
``(shard position, row_index)``. Deduplication, however, needs the full pool
in scope ("within the selected pool"), so retained records are held in memory
until the pass completes; at pilot-subset scale this is a few hundred
megabytes. A full 27.6 GB pool build should be run on a machine sized for the
index or narrowed by acquiring fewer shards first.

Identity rules, implemented verbatim:

* the stable source ``id`` is the primary key, used exactly as stored;
* a record without a usable ID gets a fallback ID: the lowercase hex
  SHA-256 of its canonical text bytes, and ``fallback_id_used`` is recorded;
* canonical text is NFC normalization + CRLF/bare-CR to LF, UTF-8 (see
  :func:`moe_bench.data.hashing.canonical_text`);
* exact duplicates (same canonical-text hash) within the selected pool are
  removed before the split; the record with the lexicographically smallest
  stable ID is retained and every discarded ID is logged;
* two rows sharing one document ID with *different* canonical text is a data
  integrity failure and stops the build.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq

from moe_bench.data import hashing, jsonlio, paths
from moe_bench.data.acquire import load_source_files_manifest
from moe_bench.data.errors import DataProtocolError
from moe_bench.data.manifest import (
    DocumentRecord,
    DocumentsManifest,
    utc_now_iso,
)
from moe_bench.settings import Settings

logger = logging.getLogger(__name__)

_BATCH_ROWS = 8192


@dataclass(frozen=True)
class _DuplicateLogRow:
    discarded_document_id: str
    discarded_shard: str
    discarded_row_index: int
    retained_document_id: str
    canonical_text_sha256: str

    def to_row(self) -> dict[str, object]:
        return {
            "discarded_document_id": self.discarded_document_id,
            "discarded_shard": self.discarded_shard,
            "discarded_row_index": self.discarded_row_index,
            "retained_document_id": self.retained_document_id,
            "canonical_text_sha256": self.canonical_text_sha256,
        }


def iter_shard_rows(
    shard_path: Path,
    text_field: str,
    id_field: str,
    token_count_field: str,
    shard_name: str,
) -> Iterator[tuple[int, str, str | None, int | None]]:
    """Stream (row_index, text, source_id, source_token_count) for one shard.

    Public so the tokenization stage can re-derive canonical text from the
    same parquet rows and verify it against the documents manifest.
    """
    parquet_file = pq.ParquetFile(shard_path)
    columns = parquet_file.schema_arrow.names
    for required in (text_field, id_field, token_count_field):
        if required not in columns:
            raise DataProtocolError(
                f"shard {shard_name} is missing the {required!r} column "
                f"(schema: {columns})."
            )
    row_index = 0
    for batch in parquet_file.iter_batches(
        batch_size=_BATCH_ROWS, columns=[text_field, id_field, token_count_field]
    ):
        texts = batch.column(text_field).to_pylist()
        ids = batch.column(id_field).to_pylist()
        token_counts = batch.column(token_count_field).to_pylist()
        for text, source_id, token_count in zip(texts, ids, token_counts):
            if text is None or (isinstance(text, str) and text == ""):
                text_value = ""
            elif isinstance(text, str):
                text_value = text
            else:
                raise DataProtocolError(
                    f"shard {shard_name} row {row_index}: text field is "
                    f"{type(text).__name__}, expected str or null."
                )
            source_token_count: int | None
            if token_count is None:
                source_token_count = None
            elif isinstance(token_count, (int, float)) and not isinstance(token_count, bool):
                source_token_count = int(token_count)
            else:
                raise DataProtocolError(
                    f"shard {shard_name} row {row_index}: token_count field is "
                    f"{type(token_count).__name__}, expected a number or null."
                )
            yield row_index, text_value, (
                source_id if isinstance(source_id, str) else None
            ), source_token_count
            row_index += 1


def build_documents_from_shards(
    settings: Settings,
    revision: str,
    shard_entries: Sequence[tuple[str, Path]],
    build: Path,
) -> DocumentsManifest:
    """Run the document build over an explicit ordered list of shards.

    ``shard_entries`` is an ordered list of ``(shard_name, shard_path)``
    pairs; the processing order is the list order and the retained records
    are sorted by ``(shard position, row_index)``. This is the single
    implementation of the protocol's document-build rules (section 4/4.1):
    canonical text, exact normalized-text dedup before the split retaining
    the lexicographically smallest stable ID, same-ID-different-text
    integrity failure, fallback IDs, and empty-text skipping. Both the
    full-pool path (``build_documents``) and the subset path
    (``moe_bench.data.subset.build_documents_from_subset``) call this
    function, so the rules cannot drift between them.
    """
    selected_shards = [name for name, _ in shard_entries]

    retained_by_hash: dict[str, DocumentRecord] = {}
    id_owner: dict[str, str] = {}
    duplicates: list[_DuplicateLogRow] = []
    empty_text_count = 0

    for shard_name, shard_path in shard_entries:
        if not shard_path.is_file():
            raise DataProtocolError(
                f"shard missing on disk: {shard_name} ({shard_path})"
            )
        logger.info("processing shard %s", shard_name)
        for row_index, text, source_id, token_count in iter_shard_rows(
            shard_path,
            settings.data.text_field,
            settings.data.id_field,
            settings.data.token_count_field,
            shard_name,
        ):
            canonical = hashing.canonical_bytes(text)
            if not canonical:
                empty_text_count += 1
                continue
            canonical_hash = hashing.sha256_bytes(canonical)
            if source_id is not None and source_id != "":
                document_id = source_id
                fallback_used = False
            else:
                document_id = canonical_hash
                fallback_used = True

            owner_hash = id_owner.get(document_id)
            if owner_hash is not None and owner_hash != canonical_hash:
                raise DataProtocolError(
                    f"document id {document_id!r} appears with two different texts "
                    f"({shard_name} row {row_index}); stable IDs must identify one document."
                )
            # Every processed row owns its ID, including rows later discarded
            # as duplicates: an ID reused with different content must fail
            # even when the earlier row lost a dedup collision.
            id_owner[document_id] = canonical_hash

            record = DocumentRecord(
                document_id=document_id,
                source_id=None if fallback_used else source_id,
                fallback_id_used=fallback_used,
                shard=shard_name,
                row_index=row_index,
                canonical_text_sha256=canonical_hash,
                source_token_count=token_count,
            )
            record.validate()

            existing = retained_by_hash.get(canonical_hash)
            if existing is None:
                retained_by_hash[canonical_hash] = record
            else:
                keep, drop = (
                    (existing, record)
                    if existing.document_id <= record.document_id
                    else (record, existing)
                )
                retained_by_hash[canonical_hash] = keep
                duplicates.append(
                    _DuplicateLogRow(
                        discarded_document_id=drop.document_id,
                        discarded_shard=drop.shard,
                        discarded_row_index=drop.row_index,
                        retained_document_id=keep.document_id,
                        canonical_text_sha256=canonical_hash,
                    )
                )

    fallback_id_count = sum(
        1 for record in retained_by_hash.values() if record.fallback_id_used
    )

    def document_rows() -> Iterator[dict[str, object]]:
        # Sorted by (shard position in the hash order, row_index) so the file
        # order is exactly the processing order downstream stages stream.
        shard_position = {name: index for index, name in enumerate(selected_shards)}
        ordered = sorted(
            retained_by_hash.values(),
            key=lambda record: (shard_position[record.shard], record.row_index),
        )
        for record in ordered:
            yield {
                "document_id": record.document_id,
                "source_id": record.source_id,
                "fallback_id_used": record.fallback_id_used,
                "shard": record.shard,
                "row_index": record.row_index,
                "canonical_text_sha256": record.canonical_text_sha256,
                "source_token_count": record.source_token_count,
            }

    documents_path = build / paths.DOCUMENTS_FILENAME
    jsonlio.write_jsonl_atomic(documents_path, document_rows())
    documents_sha256 = hashing.sha256_file(documents_path)

    duplicates_path: Path | None = None
    duplicates_sha256: str | None = None
    if duplicates:
        duplicates.sort(
            key=lambda row: (
                row.discarded_document_id,
                row.discarded_shard,
                row.discarded_row_index,
            )
        )
        duplicates_path = build / paths.DISCARDED_DUPLICATES_FILENAME
        jsonlio.write_jsonl_atomic(duplicates_path, (row.to_row() for row in duplicates))
        duplicates_sha256 = hashing.sha256_file(duplicates_path)

    if not retained_by_hash:
        raise DataProtocolError(
            "the selected shards produced no non-empty documents; refusing to "
            "write an empty document build."
        )

    manifest = DocumentsManifest(
        protocol_name=settings.protocol.name,
        repo_id=settings.data.repo_id,
        dataset_config=settings.data.dataset_config,
        revision=revision,
        dedup_policy=settings.data.dedup_policy,
        selected_shards=tuple(selected_shards),
        document_count=len(retained_by_hash),
        documents_file=paths.DOCUMENTS_FILENAME,
        documents_sha256=documents_sha256,
        empty_text_count=empty_text_count,
        discarded_count=len(duplicates),
        duplicates_file=(
            duplicates_path.name if duplicates_path is not None else None
        ),
        duplicates_sha256=duplicates_sha256,
        fallback_id_count=fallback_id_count,
        created_at_utc=utc_now_iso(),
    )
    manifest.validate()
    logger.info(
        "document build: %d retained, %d discarded duplicates, %d empty, %d fallback IDs",
        manifest.document_count,
        manifest.discarded_count,
        manifest.empty_text_count,
        manifest.fallback_id_count,
    )
    return manifest


def build_documents(
    settings: Settings, dataset: Path, build: Path
) -> DocumentsManifest:
    """Run the document build inside the (already created) build directory."""
    acquisition = load_source_files_manifest(settings, dataset)
    revision = _require_revision(settings)
    if acquisition.revision != revision:
        raise DataProtocolError(
            f"acquisition record revision {acquisition.revision} does not match the "
            f"pinned data revision {revision}."
        )
    raw_directory = paths.raw_dir(dataset)
    shard_entries = [
        (entry.relative_path, raw_directory / entry.relative_path)
        for entry in acquisition.entries
    ]
    return build_documents_from_shards(settings, revision, shard_entries, build)


def _require_revision(settings: Settings) -> str:
    revision = settings.data.revision
    if revision is None:
        raise DataProtocolError(
            "data.revision is not pinned; run `moe-bench data resolve-source` "
            "and pin the resolved revision before building documents."
        )
    return revision


def load_documents_manifest(build: Path) -> DocumentsManifest:
    """Load and validate the documents manifest from a build directory."""
    manifest_path = paths.stage_manifest_path(build, paths.DOCUMENTS_STAGE)
    if not manifest_path.exists():
        raise DataProtocolError(
            f"no documents manifest at {manifest_path}; run `moe-bench data "
            "build-documents` first."
        )
    manifest = DocumentsManifest.from_dict(jsonlio.read_json(manifest_path))
    manifest.validate()
    return manifest
