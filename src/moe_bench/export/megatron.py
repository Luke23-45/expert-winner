"""Export frozen split streams to Megatron MMap indexed-dataset prefixes.

One prefix per split (train / validation / test), preserving the protocol's
document-level split integrity — Megatron consumes them via
``--data-path`` / ``--valid-data-path`` / ``--test-data-path`` instead of
self-splitting a single prefix with ``--split`` (which would impose a
positional 949/50/1 split foreign to the pinned document-hash rule).

Each exported sequence is one whole document's token block (EOD included,
variable length) — exactly what ``tools/preprocess_data.py`` produces and
what ``GPTDataset`` consumes. The seq_length packing and per-seed sampling
are Megatron's own index construction at training time (dataset protocol
section 6: prebuild the dataset cache once, record the index hashes); the
bench-native (L+1)-row packed files are a separate artifact and are NOT
used here.

Every export manifest binds the export to its inputs by content hash
(tokenized manifest, split assignment, tokenizer manifest) so a changed
upstream build invalidates the export instead of silently drifting.
"""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path

import numpy as np

from moe_bench import __version__
from moe_bench.data import hashing, jsonlio, paths
from moe_bench.data.errors import ExportError
from moe_bench.data.manifest import manifest_from_dict, utc_now_iso
from moe_bench.data.packing import load_tokenized_manifest
from moe_bench.data.splits import load_splits_manifest
from moe_bench.data.tokenizer import tokenizer_manifest_file_sha256
from moe_bench.export.indexed_format import (
    TOKEN_DTYPE_CODE,
    read_index,
    write_data,
    write_index,
)
from moe_bench.settings import Settings

logger = logging.getLogger(__name__)

EXPORT_FORMAT = "megatron-mmap-indexed-v1"
EXPORT_MANIFEST_SUFFIX = ".export_manifest.json"
_BIN_SUFFIX = ".bin"
_IDX_SUFFIX = ".idx"

_SPLITS = ("train", "validation", "test")
_MAX_INT32 = 2**31


@dataclasses.dataclass(frozen=True)
class ExportedPrefixManifest:
    """Typed manifest for one exported Megatron prefix."""

    protocol_name: str
    export_format: str
    moe_bench_version: str
    split: str
    prefix: str
    build_id: str
    sequence_count: int
    document_count: int
    token_total: int
    dtype_code: int
    bin_file: str
    bin_sha256: str
    idx_file: str
    idx_sha256: str
    tokens_manifest_sha256: str
    split_assignment_sha256: str
    tokenizer_manifest_sha256: str
    smoke_truncated: bool
    created_at_utc: str

    def validate(self) -> None:
        if self.export_format != EXPORT_FORMAT:
            raise ExportError(f"unknown export format {self.export_format!r}.")
        if self.split not in _SPLITS:
            raise ExportError(f"split must be one of {_SPLITS}, got {self.split!r}.")
        if self.dtype_code != TOKEN_DTYPE_CODE:
            raise ExportError(
                f"export dtype code must be {TOKEN_DTYPE_CODE} (int32), got {self.dtype_code}."
            )
        if type(self.sequence_count) is not int or self.sequence_count < 1:
            raise ExportError("sequence_count must be a positive integer.")
        if not isinstance(self.build_id, str) or not self.build_id:
            raise ExportError("build_id must be a non-empty string.")
        if self.document_count != self.sequence_count:
            raise ExportError(
                "one sequence per document is the exported layout: "
                f"{self.document_count} documents vs {self.sequence_count} sequences."
            )
        if type(self.token_total) is not int or self.token_total < 1:
            raise ExportError("token_total must be a positive integer.")
        if not self.prefix or self.prefix.endswith(("/", "\\")):
            raise ExportError("prefix must be a non-empty path stem.")
        if not self.bin_file.endswith(_BIN_SUFFIX) or not self.idx_file.endswith(_IDX_SUFFIX):
            raise ExportError("bin_file/idx_file names are inconsistent.")
        for field_name in ("bin_sha256", "idx_sha256"):
            digest = getattr(self, field_name)
            if not isinstance(digest, str) or len(digest) != 64:
                raise ExportError(f"{field_name} must be a 64-char hex digest.")
        for field_name in (
            "tokens_manifest_sha256",
            "split_assignment_sha256",
            "tokenizer_manifest_sha256",
        ):
            digest = getattr(self, field_name)
            if not isinstance(digest, str) or len(digest) != 64:
                raise ExportError(f"{field_name} must be a 64-char hex digest.")
        if type(self.smoke_truncated) is not bool:
            raise ExportError("smoke_truncated must be a boolean.")
        if not self.created_at_utc.endswith("Z"):
            raise ExportError("created_at_utc must end in 'Z'.")

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, obj: dict) -> "ExportedPrefixManifest":
        return manifest_from_dict(obj, cls)


def resolve_build_dir(settings: Settings, dataset: Path, build_id: str | None) -> Path:
    """Locate the build directory to export from.

    With no explicit build id, exactly one build must exist; otherwise the
    operator must name one — silently exporting from a guess would break the
    one-build-for-every-arm rule.
    """
    builds_root = paths.builds_dir(dataset)
    if not builds_root.is_dir():
        raise ExportError(
            f"no builds directory at {builds_root}; run the data build stages first."
        )
    candidates = sorted(
        entry
        for entry in builds_root.iterdir()
        if entry.is_dir() and paths.build_identity_path(entry).exists()
    )
    if build_id is not None:
        selected = builds_root / build_id
        if selected not in candidates:
            raise ExportError(
                f"build {build_id!r} not found among { [c.name for c in candidates] }."
            )
        return selected
    if len(candidates) == 1:
        return candidates[0]
    raise ExportError(
        "multiple builds present; pass --build-id explicitly. Candidates: "
        f"{[c.name for c in candidates]}."
    )


def _load_inputs(settings: Settings, dataset: Path, build: Path):
    """Load and cross-verify every upstream artifact the export binds to."""
    tokenized = load_tokenized_manifest(build)
    splits = load_splits_manifest(build)
    documents_path = build / paths.DOCUMENTS_FILENAME
    documents_sha = hashing.sha256_file(documents_path)
    if splits.documents_sha256 != documents_sha:
        raise ExportError(
            "the splits manifest references a different documents payload than "
            "the build directory contains."
        )
    assignment_path = build / splits.assignment_file
    hashing.assert_file_sha256(
        assignment_path, splits.assignment_sha256, "split_assignment.jsonl"
    )
    index_path = build / tokenized.doc_index_file
    hashing.assert_file_sha256(index_path, tokenized.doc_index_sha256, "tokens_index.jsonl")
    tokens_path = build / tokenized.tokens_file
    hashing.assert_file_sha256(tokens_path, tokenized.tokens_sha256, "tokens.bin")
    expected_bytes = tokenized.total_tokens * 4
    if tokens_path.stat().st_size != expected_bytes:
        raise ExportError(
            f"tokens.bin is {tokens_path.stat().st_size} bytes; the tokenized "
            f"manifest records {tokenized.total_tokens} int32 tokens "
            f"({expected_bytes} bytes)."
        )
    tokenizer_sha = tokenizer_manifest_file_sha256(settings, dataset)
    if tokenizer_sha != tokenized.tokenizer_manifest_sha256:
        raise ExportError(
            "the tokenizer manifest changed since tokenization; refusing to export."
        )
    return tokenized, splits, documents_sha


def export_split(
    settings: Settings,
    dataset: Path,
    build: Path,
    split: str,
    out_prefix: Path,
    *,
    max_documents: int | None = None,
) -> ExportedPrefixManifest:
    """Export one split's document streams as a Megatron MMap prefix."""
    if split not in _SPLITS:
        raise ExportError(f"split must be one of {_SPLITS}, got {split!r}.")
    if max_documents is not None and max_documents < 1:
        raise ExportError("max_documents must be a positive integer when set.")

    bin_path = out_prefix.with_name(out_prefix.name + _BIN_SUFFIX)
    idx_path = out_prefix.with_name(out_prefix.name + _IDX_SUFFIX)
    manifest_path = out_prefix.with_name(out_prefix.name + EXPORT_MANIFEST_SUFFIX)
    existing = [
        path for path in (bin_path, idx_path, manifest_path) if path.exists()
    ]
    if existing:
        raise ExportError(
            f"export artifacts already exist: {existing}; exports are immutable — "
            "choose a fresh prefix."
        )

    tokenized, splits, _documents_sha = _load_inputs(settings, dataset, build)
    tokens_path = build / tokenized.tokens_file
    assignment_path = build / splits.assignment_file
    index_path = build / tokenized.doc_index_file

    documents = jsonlio.iter_jsonl(build / paths.DOCUMENTS_FILENAME)
    assignments = jsonlio.iter_jsonl(assignment_path)
    index_rows = jsonlio.iter_jsonl(index_path)
    tokens_mm = np.memmap(
        tokens_path, dtype="<i4", mode="r", shape=(tokenized.total_tokens,)
    )

    lengths: list[int] = []

    def token_chunks():
        offered = 0
        truncated = False
        for document_row, assignment_row, index_row in zip(
            documents, assignments, index_rows
        ):
            document_id = document_row["document_id"]
            if (
                assignment_row["document_id"] != document_id
                or index_row["document_id"] != document_id
            ):
                raise ExportError(
                    f"documents/assignment/index streams are misaligned at "
                    f"{document_id!r}; the build is inconsistent."
                )
            if assignment_row["split"] != split:
                continue
            if max_documents is not None and offered >= max_documents:
                truncated = True
                break
            offset, length = int(index_row["offset"]), int(index_row["length"])
            if length < 1:
                raise ExportError(f"document {document_id!r} has an empty token block.")
            # The tokenized stream is already little-endian int32: emit raw
            # bytes so multi-gigabyte exports never pay an int64 round-trip.
            yield tokens_mm[offset : offset + length].tobytes(order="C")
            lengths.append(length)
            offered += 1
        if not truncated:
            # zip() stops at the shortest stream: with no truncation, all
            # three streams must be exhausted together.
            leftover = {
                name: stream
                for name, stream in (
                    ("documents.jsonl", next(documents, None)),
                    ("split_assignment.jsonl", next(assignments, None)),
                    ("tokens_index.jsonl", next(index_rows, None)),
                )
            }
            if any(value is not None for value in leftover.values()):
                raise ExportError(
                    f"upstream streams have different lengths: leftover rows in "
                    f"{[name for name, value in leftover.items() if value is not None]}."
                )

    written_bytes = write_data(bin_path, token_chunks())

    if not lengths:
        raise ExportError(
            f"split {split!r} produced no documents from this build; check the "
            "split assignment before exporting."
        )
    if len(lengths) > _MAX_INT32:
        raise ExportError("too many documents for an int32-sized index.")
    lengths_array = np.asarray(lengths, dtype=np.int64)
    document_indices = np.arange(lengths_array.size + 1, dtype=np.int64)
    write_index(idx_path, lengths_array, dtype_code=TOKEN_DTYPE_CODE, document_indices=document_indices)

    meta = read_index(idx_path)
    if meta.sequence_count != lengths_array.size or meta.token_total != int(
        lengths_array.sum()
    ):
        raise ExportError("read-back of the written index failed; refusing to record it.")
    if meta.sequence_pointers[-1] + int(meta.sequence_lengths[-1]) * 4 != written_bytes:
        raise ExportError(
            "index pointers do not cover the exported .bin exactly; refusing to record."
        )

    manifest = ExportedPrefixManifest(
        protocol_name=settings.protocol.name,
        export_format=EXPORT_FORMAT,
        moe_bench_version=__version__,
        split=split,
        prefix=str(out_prefix),
        build_id=build.name,
        sequence_count=lengths_array.size,
        document_count=lengths_array.size,
        token_total=int(lengths_array.sum()),
        dtype_code=TOKEN_DTYPE_CODE,
        bin_file=bin_path.name,
        bin_sha256=hashing.sha256_file(bin_path),
        idx_file=idx_path.name,
        idx_sha256=hashing.sha256_file(idx_path),
        tokens_manifest_sha256=hashing.sha256_file(
            paths.stage_manifest_path(build, paths.TOKENIZE_STAGE)
        ),
        split_assignment_sha256=splits.assignment_sha256,
        tokenizer_manifest_sha256=tokenizer_manifest_file_sha256(settings, dataset),
        smoke_truncated=max_documents is not None,
        created_at_utc=utc_now_iso(),
    )
    manifest.validate()
    jsonlio.write_json_atomic(manifest_path, manifest.to_dict())
    logger.info(
        "exported %s: %d sequences, %d tokens -> %s(.bin/.idx)",
        split,
        manifest.sequence_count,
        manifest.token_total,
        out_prefix,
    )
    return manifest


def load_export_manifest(prefix: Path) -> ExportedPrefixManifest:
    """Load and validate the export manifest for a prefix stem."""
    manifest_path = prefix.with_name(prefix.name + EXPORT_MANIFEST_SUFFIX)
    if not manifest_path.exists():
        raise ExportError(
            f"no export manifest at {manifest_path}; the export never completed."
        )
    manifest = ExportedPrefixManifest.from_dict(jsonlio.read_json(manifest_path))
    manifest.validate()
    return manifest


def verify_export(prefix: Path, *, fast: bool = False) -> dict:
    """Re-verify an exported prefix from disk (hashes, layout, totals)."""
    manifest = load_export_manifest(prefix)
    bin_path = prefix.with_name(manifest.bin_file)
    idx_path = prefix.with_name(manifest.idx_file)
    for path, digest, what in (
        (bin_path, manifest.bin_sha256, "exported .bin"),
        (idx_path, manifest.idx_sha256, "exported .idx"),
    ):
        if not path.is_file():
            raise ExportError(f"export artifact missing: {path}")
        if not fast:
            hashing.assert_file_sha256(path, digest, what)
        else:
            logger.info("--fast: size-only check for %s", path)

    meta = read_index(idx_path)
    if meta.sequence_count != manifest.sequence_count:
        raise ExportError("index sequence count disagrees with the export manifest.")
    if meta.token_total != manifest.token_total:
        raise ExportError("index token total disagrees with the export manifest.")
    if not fast:
        actual_bin_bytes = bin_path.stat().st_size
        if actual_bin_bytes != manifest.token_total * 4:
            raise ExportError(
                f".bin is {actual_bin_bytes} bytes; the manifest records "
                f"{manifest.token_total} int32 tokens."
            )
    return {
        "split": manifest.split,
        "sequence_count": meta.sequence_count,
        "document_count": meta.document_count,
        "token_total": meta.token_total,
        "smoke_truncated": manifest.smoke_truncated,
        "verified": "hashes+layout+totals" if not fast else "layout+totals (--fast)",
    }
