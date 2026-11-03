"""Tokenization, per-seed packing, and the packed dataset reader.

Tokenize-once, pack-per-seed:

* the tokenize stage streams the selected shards in the deterministic
  processing order, re-derives each retained document's canonical text and
  verifies its hash against the documents manifest, encodes the document with
  the pinned tokenizer (original source text per dataset protocol section
  4.1; the policy is recorded in the manifest), appends the EOD token, and
  appends the int32 token stream to ``tokens.bin`` while recording
  ``(document_id, offset, length)`` in ``tokens_index.jsonl``;
* the pack stage reads the per-seed order file, copies each ordered
  document's token block into fixed ``(sequence_length + 1)`` rows, and
  writes ``packed_seed<seed>.bin``. A row never mixes splits: an order file
  is built from exactly one split's documents, so the packed stream is a pure
  concatenation of whole documents of that split (dataset protocol section 5).

The tokenized stream is written once per build; each seed's packed file is a
materialization of the same blocks under that seed's order, which is what
makes paired controller arms consume identical token sequences.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np

from moe_bench.data import hashing, jsonlio, paths
from moe_bench.data.documents import iter_shard_rows, load_documents_manifest
from moe_bench.data.errors import DataProtocolError, TokenizerError, VerificationError
from moe_bench.data.manifest import (
    PackedManifest,
    TokenizedManifest,
    TokenizerManifest,
    utc_now_iso,
)
from moe_bench.data.ordering import load_order_manifest
from moe_bench.data.tokenizer import (
    BenchTokenizer,
    encode_document,
    load_pinned_tokenizer,
    tokenizer_manifest_file_sha256,
)
from moe_bench.settings import Settings

logger = logging.getLogger(__name__)

_TOKEN_DTYPE = "<i4"
_TOKEN_BYTES = 4


def load_tokenized_manifest(build: Path) -> TokenizedManifest:
    """Load and validate the tokenized manifest from a build directory."""
    manifest_path = paths.stage_manifest_path(build, paths.TOKENIZE_STAGE)
    if not manifest_path.exists():
        raise DataProtocolError(
            f"no tokenized manifest at {manifest_path}; run `moe-bench data tokenize` first."
        )
    manifest = TokenizedManifest.from_dict(jsonlio.read_json(manifest_path))
    manifest.validate()
    return manifest


def _load_tokenizer_manifest(
    settings: Settings, dataset: Path
) -> tuple[TokenizerManifest, str]:
    """Load the tokenizer manifest (for the EOD policy) and its file hash."""
    manifest_path = paths.tokenizer_manifest_path(dataset, settings.tokenizer.name)
    if not manifest_path.exists():
        raise TokenizerError(
            f"no tokenizer manifest at {manifest_path}; run "
            "`moe-bench data acquire-tokenizer` first."
        )
    manifest = TokenizerManifest.from_dict(jsonlio.read_json(manifest_path))
    manifest.validate()
    return manifest, hashing.sha256_file(manifest_path)


def tokenize_build(
    settings: Settings,
    dataset: Path,
    build: Path,
    *,
    tokenizer: BenchTokenizer | None = None,
) -> TokenizedManifest:
    """Tokenize every retained document once, in deterministic order.

    ``tokenizer`` may be injected for offline tests; production loads the
    pinned tokenizer from the manifest (re-verifying file hashes).
    """
    documents_manifest = load_documents_manifest(build)
    tokenizer_manifest, tokenizer_manifest_sha = _load_tokenizer_manifest(
        settings, dataset
    )
    if tokenizer is None:
        tokenizer, _ = load_pinned_tokenizer(settings, dataset)

    append_eod = settings.data.eod_appended
    eod_token_id = tokenizer_manifest.eod_token_id

    documents_path = build / documents_manifest.documents_file
    hashing.assert_file_sha256(
        documents_path, documents_manifest.documents_sha256, "documents.jsonl"
    )
    raw_directory = paths.raw_dir(dataset)
    selected_shards = list(documents_manifest.selected_shards)

    tokens_final = build / paths.TOKENS_FILENAME
    tokens_tmp = tokens_final.with_name(tokens_final.name + ".tmp")
    index_final = build / paths.TOKENS_INDEX_FILENAME
    # Payload-level immutability: the stage gate only covers the manifest, so
    # a crash after the payload landed but before the manifest was written
    # must still refuse a rerun instead of overwriting in place.
    for payload in (tokens_final, index_final):
        if payload.exists():
            raise DataProtocolError(
                f"payload {payload} already exists without a stage manifest; "
                "builds are immutable — remove the build directory and rerun."
            )
    index_writer = jsonlio.incremental_jsonl_writer(index_final)

    total_tokens = 0
    docs_written = 0
    token_buffer = bytearray()
    docs_since_flush = 0
    flush_documents = settings.build.flush_documents

    try:
        with open(tokens_tmp, "wb") as handle:
            document_rows = jsonlio.iter_jsonl(documents_path)
            pending = next(document_rows, None)
            for shard_name in selected_shards:
                if pending is None:
                    break  # every retained document is already written
                shard_path = raw_directory / shard_name
                if not shard_path.is_file():
                    raise DataProtocolError(
                        f"acquired shard missing on disk: {shard_name}"
                    )
                for row_index, text, _source_id, _token_count in iter_shard_rows(
                    shard_path,
                    settings.data.text_field,
                    settings.data.id_field,
                    settings.data.token_count_field,
                    shard_name,
                ):
                    if (
                        pending["shard"] == shard_name
                        and pending["row_index"] == row_index
                    ):
                        if text == "":
                            raise DataProtocolError(
                                f"documents.jsonl references an empty-text row "
                                f"({shard_name}:{row_index})."
                            )
                        canonical_hash = hashing.sha256_bytes(
                            hashing.canonical_bytes(text)
                        )
                        if canonical_hash != pending["canonical_text_sha256"]:
                            raise DataProtocolError(
                                f"canonical text hash changed for {shard_name}:"
                                f"{row_index} since the document build."
                            )
                        ids = encode_document(
                            tokenizer,
                            text,
                            append_eod=append_eod,
                            eod_token_id=eod_token_id,
                        )
                        token_buffer += np.asarray(ids, dtype=_TOKEN_DTYPE).tobytes()
                        index_writer.write_row(
                            {
                                "document_id": pending["document_id"],
                                "offset": total_tokens,
                                "length": len(ids),
                            }
                        )
                        total_tokens += len(ids)
                        docs_written += 1
                        pending = next(document_rows, None)
                        docs_since_flush += 1
                        if docs_since_flush >= flush_documents:
                            handle.write(token_buffer)
                            token_buffer.clear()
                            docs_since_flush = 0
            if pending is not None:
                raise DataProtocolError(
                    f"documents.jsonl references row ({pending['shard']}:"
                    f"{pending['row_index']}) that the selected shards do not contain."
                )
            handle.write(token_buffer)
            token_buffer.clear()
            handle.flush()
            os.fsync(handle.fileno())
        index_writer.finish()
        os.replace(tokens_tmp, tokens_final)
    except BaseException:
        index_writer.abort()
        if tokens_tmp.exists():
            tokens_tmp.unlink()
        raise

    if docs_written != documents_manifest.document_count:
        raise DataProtocolError(
            f"tokenized {docs_written} documents but the documents manifest records "
            f"{documents_manifest.document_count}."
        )

    manifest = TokenizedManifest(
        protocol_name=settings.protocol.name,
        tokenizer_manifest_sha256=tokenizer_manifest_sha,
        tokens_file=paths.TOKENS_FILENAME,
        tokens_sha256=hashing.sha256_file(tokens_final),
        doc_index_file=paths.TOKENS_INDEX_FILENAME,
        doc_index_sha256=hashing.sha256_file(index_final),
        document_count=docs_written,
        total_tokens=total_tokens,
        tokenizes_canonical_text=False,
        created_at_utc=utc_now_iso(),
    )
    manifest.validate()
    logger.info("tokenized %d documents, %d tokens", docs_written, total_tokens)
    return manifest


def pack_split(settings: Settings, dataset: Path, build: Path, seed: int) -> PackedManifest:
    """Materialize one seed's ordered stream as fixed-length packed rows."""
    tokenized = load_tokenized_manifest(build)
    order_manifest = load_order_manifest(build, seed)
    order_path = build / order_manifest.order_file
    hashing.assert_file_sha256(order_path, order_manifest.order_sha256, "order file")
    documents_manifest = load_documents_manifest(build)
    if order_manifest.documents_sha256 != documents_manifest.documents_sha256:
        raise DataProtocolError(
            "the order manifest was built from a different documents payload."
        )

    tokens_path = build / tokenized.tokens_file
    hashing.assert_file_sha256(tokens_path, tokenized.tokens_sha256, "tokens.bin")
    index_path = build / tokenized.doc_index_file
    hashing.assert_file_sha256(index_path, tokenized.doc_index_sha256, "tokens_index.jsonl")
    tokenizer_manifest_sha = tokenizer_manifest_file_sha256(settings, dataset)
    if tokenizer_manifest_sha != tokenized.tokenizer_manifest_sha256:
        raise DataProtocolError(
            "the tokenizer manifest changed since tokenization; refusing to pack."
        )

    doc_index: dict[str, tuple[int, int]] = {}
    for row in jsonlio.iter_jsonl(index_path):
        document_id = row["document_id"]
        offset, length = row["offset"], row["length"]
        if not isinstance(document_id, str) or not document_id:
            raise DataProtocolError(f"invalid document_id in index: {document_id!r}.")
        if type(offset) is not int or type(length) is not int or offset < 0 or length < 1:
            raise DataProtocolError(f"invalid offset/length for {document_id!r}.")
        if document_id in doc_index:
            raise DataProtocolError(f"duplicate index entry for {document_id!r}.")
        doc_index[document_id] = (offset, length)

    expected_token_bytes = tokenized.total_tokens * _TOKEN_BYTES
    if tokens_path.stat().st_size != expected_token_bytes:
        raise DataProtocolError(
            f"tokens.bin is {tokens_path.stat().st_size} bytes; the manifest records "
            f"{tokenized.total_tokens} tokens ({expected_token_bytes} bytes)."
        )

    sequence_length = settings.data.sequence_length
    stride = sequence_length + 1
    total_ordered_tokens = 0
    consumed_ids: set[str] = set()
    for expected_rank, row in enumerate(jsonlio.iter_jsonl(order_path)):
        if row["rank"] != expected_rank:
            raise DataProtocolError(
                f"order file ranks are not contiguous at rank {expected_rank}."
            )
        document_id = row["document_id"]
        if document_id in consumed_ids:
            raise VerificationError(
                f"order repeats document {document_id!r}; no-repetition invariant broken."
            )
        consumed_ids.add(document_id)
        if document_id not in doc_index:
            raise DataProtocolError(
                f"order references {document_id!r} which is absent from the token index."
            )
        total_ordered_tokens += doc_index[document_id][1]

    budget = settings.data.token_budget
    if budget is not None:
        packed_capacity = (total_ordered_tokens // stride) * stride
        if packed_capacity < budget:
            raise VerificationError(
                f"ordered {order_manifest.split} supply is {total_ordered_tokens} tokens "
                f"-> {total_ordered_tokens // stride} packed rows "
                f"({packed_capacity} tokens), below the preregistered token budget "
                f"{budget}; acquire more shards and rebuild "
                "(dataset protocol section 5)."
            )
    if total_ordered_tokens < stride:
        raise VerificationError(
            f"ordered supply of {total_ordered_tokens} tokens is smaller than one "
            f"packed row ({stride} tokens)."
        )

    tokens_mm = np.memmap(
        tokens_path, dtype=_TOKEN_DTYPE, mode="r", shape=(tokenized.total_tokens,)
    )

    packed_final = build / paths.packed_filename(seed)
    packed_tmp = packed_final.with_name(packed_final.name + ".tmp")
    if packed_final.exists():
        raise DataProtocolError(
            f"payload {packed_final} already exists without a stage manifest; "
            "builds are immutable — remove the build directory and rerun."
        )
    buffer = np.empty(settings.build.flush_rows * stride, dtype=_TOKEN_DTYPE)
    fill = 0
    rows_written = 0
    try:
        with open(packed_tmp, "wb") as handle:
            for row in jsonlio.iter_jsonl(order_path):
                offset, length = doc_index[row["document_id"]]
                remaining = length
                source = offset
                while remaining > 0:
                    take = min(buffer.size - fill, remaining)
                    buffer[fill : fill + take] = tokens_mm[source : source + take]
                    fill += take
                    source += take
                    remaining -= take
                    complete = fill // stride
                    if complete > 0:
                        emitted = complete * stride
                        handle.write(buffer[:emitted].tobytes())
                        rows_written += complete
                        remainder = fill - emitted
                        if remainder:
                            buffer[:remainder] = buffer[emitted:fill].copy()
                        fill = remainder
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(packed_tmp, packed_final)
    except BaseException:
        if packed_tmp.exists():
            packed_tmp.unlink()
        raise

    if rows_written < 1:
        raise VerificationError("packing produced no complete rows.")

    manifest = PackedManifest(
        protocol_name=settings.protocol.name,
        seed=seed,
        split=order_manifest.split,
        sequence_length=sequence_length,
        stride=stride,
        dtype=_TOKEN_DTYPE,
        packed_file=paths.packed_filename(seed),
        packed_sha256=hashing.sha256_file(packed_final),
        num_samples=rows_written,
        tokens_packed=rows_written * stride,
        tokens_leftover=fill,
        order_manifest_sha256=hashing.sha256_file(
            paths.stage_manifest_path(build, paths.order_stage_name(seed))
        ),
        tokens_manifest_sha256=hashing.sha256_file(
            paths.stage_manifest_path(build, paths.TOKENIZE_STAGE)
        ),
        tokenizer_manifest_sha256=tokenizer_manifest_sha,
        created_at_utc=utc_now_iso(),
    )
    manifest.validate()
    logger.info(
        "packed seed %d: %d rows, %d tokens, %d leftover",
        seed,
        rows_written,
        manifest.tokens_packed,
        fill,
    )
    return manifest


def pack_tokens(tokens: "np.ndarray", sequence_length: int) -> "np.ndarray":
    """Pure packing helper: reshape a token stream into (N, L+1) rows.

    The trailing incomplete row is dropped. This mirrors the reference
    implementation archived under dev_src and keeps the packed-file
    semantics testable without the streaming stage.
    """
    if sequence_length < 1:
        raise ValueError(f"sequence_length must be >= 1, got {sequence_length}.")
    stride = sequence_length + 1
    usable = (tokens.size // stride) * stride
    if usable < stride:
        raise ValueError(
            f"not enough tokens ({tokens.size}) for one packed row of {stride}."
        )
    return tokens[:usable].reshape(-1, stride)


class PackedTokenDataset:
    """Memory-mapped reader over a packed file yielding (input, target) pairs."""

    def __init__(
        self,
        path: str | Path,
        num_samples: int,
        sequence_length: int,
        dtype: str = _TOKEN_DTYPE,
    ) -> None:
        stride = sequence_length + 1
        file_path = Path(path)
        expected_bytes = num_samples * stride * _TOKEN_BYTES
        actual_bytes = file_path.stat().st_size
        if actual_bytes != expected_bytes:
            raise DataProtocolError(
                f"packed file {file_path} has {actual_bytes} bytes; expected "
                f"{expected_bytes} for {num_samples} rows of stride {stride}."
            )
        self._data = np.memmap(
            file_path, dtype=dtype, mode="r", shape=(num_samples, stride)
        )
        self.sequence_length = sequence_length

    def __len__(self) -> int:
        return int(self._data.shape[0])

    def __getitem__(self, index: int) -> tuple["np.ndarray", "np.ndarray"]:
        row = self._data[index]
        return row[:-1], row[1:]
