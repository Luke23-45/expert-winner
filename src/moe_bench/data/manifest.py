"""Typed manifest schemas for the moe-bench data build.

Every stage writes one manifest describing its payload files (names, counts,
SHA-256 hashes) and the inputs it consumed. Manifests are the fail-closed
contract between stages: each stage validates its inputs against these
schemas before doing any work, and a manifest with a null placeholder, an
unknown key, or a missing key can never be written or read back.

Hash conventions used across all manifests:

* ``<payload>_sha256`` fields hold the SHA-256 of the referenced file's raw
  bytes (streaming; see :func:`moe_bench.data.hashing.sha256_file`).
* Input references named ``<x>_manifest_sha256`` hold the SHA-256 of the
  referenced manifest JSON file itself, binding the exact manifest content
  the stage consumed, not just the payload it describes.

Schema evolution: manifests carry ``protocol_name``; changing any schema
field is a new data-protocol version (see ``moe_bench/config/main.yaml``).
Unknown or missing keys fail closed here rather than being ignored, so older
readers cannot silently misread newer files and vice versa.
"""

from __future__ import annotations

import dataclasses
import types
import typing
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping

from moe_bench.data.errors import ManifestError
from moe_bench.settings import is_full_commit_sha

_HEX_DIGITS = frozenset("0123456789abcdef")
_SPLITS = ("train", "validation", "test")


def utc_now_iso() -> str:
    """Current UTC time in the manifest timestamp format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# generic typed (de)serialization
# ---------------------------------------------------------------------------


def _is_hex256(value: Any, where: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(ch not in _HEX_DIGITS for ch in value)
    ):
        raise ManifestError(f"{where} must be a 64-character lowercase hex SHA-256.")


def _is_utc(value: Any, where: str) -> None:
    if not isinstance(value, str) or not value.endswith("Z"):
        raise ManifestError(f"{where} must be a UTC timestamp ending in 'Z'.")
    try:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ManifestError(f"{where} is not a valid timestamp: {exc}") from exc


def _convert(value: Any, hint: Any, where: str) -> Any:
    origin = typing.get_origin(hint)
    if origin is typing.Union or isinstance(hint, types.UnionType):
        args = typing.get_args(hint)
        non_none = [arg for arg in args if arg is not type(None)]
        if value is None:
            if len(non_none) != len(args):
                return None
            raise ManifestError(f"{where} must not be null.")
        if len(non_none) != 1:
            raise ManifestError(f"{where}: unsupported union type {hint!r}.")
        return _convert(value, non_none[0], where)
    if origin is tuple:
        args = typing.get_args(hint)
        if len(args) == 2 and args[1] is Ellipsis:
            element_hint = args[0]
        elif len(args) == 0:
            element_hint = Any
        else:
            raise ManifestError(f"{where}: unsupported tuple type {hint!r}.")
        if not isinstance(value, (list, tuple)):
            raise ManifestError(f"{where} must be a list.")
        return tuple(_convert(item, element_hint, f"{where}[]") for item in value)
    if origin is dict or origin is Mapping:
        args = typing.get_args(hint)
        value_hint = args[1] if len(args) == 2 else Any
        if not isinstance(value, dict):
            raise ManifestError(f"{where} must be an object.")
        converted: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ManifestError(f"{where} keys must be strings.")
            converted[key] = _convert(item, value_hint, f"{where}.{key}")
        return converted
    if isinstance(hint, type) and dataclasses.is_dataclass(hint) and not isinstance(value, hint):
        if not isinstance(value, dict):
            raise ManifestError(f"{where} must be an object.")
        return manifest_from_dict(value, hint)
    if hint is str:
        if not isinstance(value, str):
            raise ManifestError(f"{where} must be a string.")
        return value
    if hint is int:
        if type(value) is not int:  # bool is an int subclass; reject it explicitly
            raise ManifestError(f"{where} must be an integer.")
        return value
    if hint is bool:
        if type(value) is not bool:
            raise ManifestError(f"{where} must be a boolean.")
        return value
    if hint is float:
        if type(value) not in (int, float):
            raise ManifestError(f"{where} must be a number.")
        return float(value)
    if hint is Any:
        return value
    raise ManifestError(f"{where}: unsupported manifest type {hint!r}.")


def manifest_from_dict(obj: Mapping[str, Any], cls: type) -> Any:
    """Strictly convert a JSON mapping into the dataclass ``cls``.

    Unknown and missing keys are hard errors so stale readers cannot
    silently misread newer manifests (or vice versa).
    """
    if not isinstance(obj, dict):
        raise ManifestError(f"{cls.__name__} manifest must be a JSON object.")
    hints = typing.get_type_hints(cls)
    field_names = {field.name for field in dataclasses.fields(cls)}
    unknown = set(obj) - field_names
    missing = field_names - set(obj)
    if unknown or missing:
        raise ManifestError(
            f"{cls.__name__}: unknown keys {sorted(unknown)}, missing keys {sorted(missing)}."
        )
    kwargs = {
        name: _convert(obj[name], hints[name], f"{cls.__name__}.{name}")
        for name in field_names
    }
    return cls(**kwargs)


def _validate_common_fields(
    protocol_name: str, created_at_utc: str, revision: str | None = None
) -> None:
    if not isinstance(protocol_name, str) or not protocol_name:
        raise ManifestError("protocol_name must be a non-empty string.")
    _is_utc(created_at_utc, "created_at_utc")
    if revision is not None and not is_full_commit_sha(revision):
        raise ManifestError(
            f"revision must be a full 40-character lowercase hex commit SHA, got {revision!r}."
        )


# ---------------------------------------------------------------------------
# Gate 0: source identity
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SourceFileInfo:
    """Hub metadata for one parquet shard at the resolved revision."""

    relative_path: str
    byte_size: int
    hub_sha256: str | None  # Hub LFS sha256 when exposed; None is recorded explicitly

    def validate(self) -> None:
        if not isinstance(self.relative_path, str) or not self.relative_path:
            raise ManifestError("SourceFileInfo.relative_path must be a non-empty string.")
        if type(self.byte_size) is not int or self.byte_size < 0:
            raise ManifestError(
                f"SourceFileInfo.byte_size must be a nonnegative integer, got {self.byte_size!r}."
            )
        if self.hub_sha256 is not None:
            _is_hex256(self.hub_sha256, "SourceFileInfo.hub_sha256")


@dataclass(frozen=True)
class SourceManifest:
    """Gate 0 identity of the dataset source (dataset protocol section 3)."""

    protocol_name: str
    repo_id: str
    dataset_config: str
    source_prefix: str
    split: str
    revision: str
    license: str
    card_url: str
    card_sha256: str
    access_date_utc: str
    files: tuple[SourceFileInfo, ...]
    tool_versions: dict[str, str]
    created_at_utc: str

    def validate(self) -> None:
        _validate_common_fields(self.protocol_name, self.created_at_utc, self.revision)
        if not self.repo_id or not self.dataset_config or not self.source_prefix:
            raise ManifestError("SourceManifest repo_id/dataset_config/source_prefix required.")
        if self.split != "train":
            raise ManifestError(
                f"SourceManifest.split must be 'train' (the source pool split), got {self.split!r}."
            )
        _is_hex256(self.card_sha256, "SourceManifest.card_sha256")
        _is_utc(self.access_date_utc, "SourceManifest.access_date_utc")
        if not self.files:
            raise ManifestError("SourceManifest.files must list at least one shard.")
        for info in self.files:
            info.validate()
            if not info.relative_path.startswith(self.source_prefix):
                raise ManifestError(
                    f"shard {info.relative_path!r} is outside source_prefix {self.source_prefix!r}."
                )
            if not info.relative_path.endswith(".parquet"):
                raise ManifestError(
                    f"shard {info.relative_path!r} is not a parquet file."
                )
        if not self.tool_versions:
            raise ManifestError("SourceManifest.tool_versions must be recorded.")

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, obj: Mapping[str, Any]) -> "SourceManifest":
        return manifest_from_dict(obj, cls)


# ---------------------------------------------------------------------------
# Acquisition verification
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SourceFilesEntry:
    """Verification record for one acquired shard (source_files.jsonl row)."""

    relative_path: str
    byte_size: int
    hub_sha256: str | None
    local_sha256: str
    status: str

    def validate(self) -> None:
        if not isinstance(self.relative_path, str) or not self.relative_path:
            raise ManifestError("SourceFilesEntry.relative_path must be a non-empty string.")
        if type(self.byte_size) is not int or self.byte_size < 0:
            raise ManifestError("SourceFilesEntry.byte_size must be a nonnegative integer.")
        if self.hub_sha256 is not None:
            _is_hex256(self.hub_sha256, "SourceFilesEntry.hub_sha256")
        _is_hex256(self.local_sha256, "SourceFilesEntry.local_sha256")
        if self.status != "verified":
            raise ManifestError(
                f"SourceFilesEntry.status must be 'verified', got {self.status!r}."
            )


@dataclass(frozen=True)
class SourceFilesManifest:
    protocol_name: str
    repo_id: str
    revision: str
    entries: tuple[SourceFilesEntry, ...]
    verified_byte_total: int
    completed_at_utc: str
    created_at_utc: str

    def validate(self) -> None:
        _validate_common_fields(self.protocol_name, self.created_at_utc, self.revision)
        _is_utc(self.completed_at_utc, "SourceFilesManifest.completed_at_utc")
        if not self.entries:
            raise ManifestError("SourceFilesManifest.entries must not be empty.")
        paths = [entry.relative_path for entry in self.entries]
        if len(set(paths)) != len(paths):
            raise ManifestError("SourceFilesManifest.entries contain duplicate paths.")
        total = 0
        for entry in self.entries:
            entry.validate()
            total += entry.byte_size
        if total != self.verified_byte_total:
            raise ManifestError(
                "SourceFilesManifest.verified_byte_total does not equal the sum of entry sizes: "
                f"{self.verified_byte_total} != {total}."
            )

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, obj: Mapping[str, Any]) -> "SourceFilesManifest":
        return manifest_from_dict(obj, cls)


# ---------------------------------------------------------------------------
# Document build
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DocumentRecord:
    """One retained document (a documents.jsonl row)."""

    document_id: str
    source_id: str | None
    fallback_id_used: bool
    shard: str
    row_index: int
    canonical_text_sha256: str
    source_token_count: int | None

    def validate(self) -> None:
        if not isinstance(self.document_id, str) or not self.document_id:
            raise ManifestError("DocumentRecord.document_id must be a non-empty string.")
        if type(self.fallback_id_used) is not bool:
            raise ManifestError("DocumentRecord.fallback_id_used must be a boolean.")
        if self.fallback_id_used:
            if self.source_id is not None:
                raise ManifestError(
                    "DocumentRecord with fallback_id_used=true must have a null source_id."
                )
        else:
            if not isinstance(self.source_id, str) or not self.source_id:
                raise ManifestError(
                    "DocumentRecord with fallback_id_used=false requires a non-empty source_id."
                )
        if not isinstance(self.shard, str) or not self.shard:
            raise ManifestError("DocumentRecord.shard must be a non-empty string.")
        if type(self.row_index) is not int or self.row_index < 0:
            raise ManifestError("DocumentRecord.row_index must be a nonnegative integer.")
        _is_hex256(self.canonical_text_sha256, "DocumentRecord.canonical_text_sha256")
        if self.source_token_count is not None and (
            type(self.source_token_count) is not int or self.source_token_count < 0
        ):
            raise ManifestError(
                "DocumentRecord.source_token_count must be null or a nonnegative integer."
            )


@dataclass(frozen=True)
class DocumentsManifest:
    protocol_name: str
    repo_id: str
    dataset_config: str
    revision: str
    dedup_policy: str
    selected_shards: tuple[str, ...]
    document_count: int
    documents_file: str
    documents_sha256: str
    empty_text_count: int
    discarded_count: int
    duplicates_file: str | None
    duplicates_sha256: str | None
    fallback_id_count: int
    created_at_utc: str

    def validate(self) -> None:
        _validate_common_fields(self.protocol_name, self.created_at_utc, self.revision)
        if not self.repo_id or not self.dataset_config:
            raise ManifestError("DocumentsManifest repo_id/dataset_config required.")
        if not self.selected_shards:
            raise ManifestError("DocumentsManifest.selected_shards must not be empty.")
        if type(self.document_count) is not int or self.document_count < 1:
            raise ManifestError("DocumentsManifest.document_count must be a positive integer.")
        if not self.documents_file.endswith(".jsonl"):
            raise ManifestError("DocumentsManifest.documents_file must be a .jsonl file.")
        _is_hex256(self.documents_sha256, "DocumentsManifest.documents_sha256")
        for field_name in ("empty_text_count", "discarded_count", "fallback_id_count"):
            value = getattr(self, field_name)
            if type(value) is not int or value < 0:
                raise ManifestError(f"DocumentsManifest.{field_name} must be a nonnegative integer.")
        has_duplicates = self.discarded_count > 0
        if has_duplicates != (self.duplicates_file is not None):
            raise ManifestError(
                "DocumentsManifest duplicates_file must be set exactly when discarded_count > 0."
            )
        if has_duplicates != (self.duplicates_sha256 is not None):
            raise ManifestError(
                "DocumentsManifest duplicates_sha256 must be set exactly when discarded_count > 0."
            )

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, obj: Mapping[str, Any]) -> "DocumentsManifest":
        return manifest_from_dict(obj, cls)


# ---------------------------------------------------------------------------
# Split assignment
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SplitManifest:
    protocol_name: str
    revision: str
    split_salt: str
    train_max: float
    validation_max: float
    counts: dict[str, int]
    assignment_file: str
    assignment_sha256: str
    documents_sha256: str
    created_at_utc: str

    def validate(self) -> None:
        _validate_common_fields(self.protocol_name, self.created_at_utc, self.revision)
        if not self.split_salt:
            raise ManifestError("SplitManifest.split_salt must be a non-empty string.")
        if not (0.0 < self.train_max < self.validation_max <= 1.0):
            raise ManifestError(
                "SplitManifest boundaries must satisfy 0 < train_max < validation_max <= 1."
            )
        if set(self.counts) != set(_SPLITS):
            raise ManifestError(
                f"SplitManifest.counts must have exactly the keys {_SPLITS}."
            )
        for split, count in self.counts.items():
            if type(count) is not int or count < 0:
                raise ManifestError(f"SplitManifest.counts[{split}] must be a nonnegative integer.")
        if sum(self.counts.values()) < 1:
            raise ManifestError("SplitManifest.counts must sum to at least one document.")
        if not self.assignment_file.endswith(".jsonl"):
            raise ManifestError("SplitManifest.assignment_file must be a .jsonl file.")
        _is_hex256(self.assignment_sha256, "SplitManifest.assignment_sha256")
        _is_hex256(self.documents_sha256, "SplitManifest.documents_sha256")

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, obj: Mapping[str, Any]) -> "SplitManifest":
        return manifest_from_dict(obj, cls)


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TokenizerManifest:
    protocol_name: str
    repo_id: str
    revision: str
    files_sha256: dict[str, str]
    vocab_size: int
    bos_token_id: int | None
    eos_token_id: int
    pad_token_id: int | None
    eod_token_id: int
    append_eod: bool
    encode_add_special_tokens: bool
    library: str
    library_version: str
    tokenizer_dir: str
    created_at_utc: str

    def validate(self) -> None:
        _validate_common_fields(self.protocol_name, self.created_at_utc, self.revision)
        if not self.repo_id:
            raise ManifestError("TokenizerManifest.repo_id must be a non-empty string.")
        if not self.files_sha256:
            raise ManifestError("TokenizerManifest.files_sha256 must not be empty.")
        for name, digest in self.files_sha256.items():
            if not name:
                raise ManifestError("TokenizerManifest.files_sha256 keys must be non-empty.")
            _is_hex256(digest, f"TokenizerManifest.files_sha256[{name!r}]")
        if type(self.vocab_size) is not int or self.vocab_size < 1:
            raise ManifestError("TokenizerManifest.vocab_size must be a positive integer.")
        for field_name in ("eos_token_id", "eod_token_id"):
            value = getattr(self, field_name)
            if type(value) is not int or value < 0:
                raise ManifestError(f"TokenizerManifest.{field_name} must be a nonnegative integer.")
        if self.bos_token_id is not None and (
            type(self.bos_token_id) is not int or self.bos_token_id < 0
        ):
            raise ManifestError("TokenizerManifest.bos_token_id must be null or nonnegative.")
        if self.pad_token_id is not None and (
            type(self.pad_token_id) is not int or self.pad_token_id < 0
        ):
            raise ManifestError("TokenizerManifest.pad_token_id must be null or nonnegative.")
        if self.eod_token_id != self.eos_token_id:
            raise ManifestError(
                "TokenizerManifest.eod_token_id must equal eos_token_id "
                "(the implemented EOD policy)."
            )
        if self.append_eod is not True:
            raise ManifestError("TokenizerManifest.append_eod must be true.")
        if self.encode_add_special_tokens is not False:
            raise ManifestError(
                "TokenizerManifest.encode_add_special_tokens must be false "
                "(no BOS/EOS injection by the tokenizer; the EOD is appended explicitly)."
            )
        if self.library != "transformers" or not self.library_version:
            raise ManifestError(
                "TokenizerManifest.library must be 'transformers' with a recorded version."
            )
        if not self.tokenizer_dir or self.tokenizer_dir.startswith("/"):
            raise ManifestError("TokenizerManifest.tokenizer_dir must be a relative directory.")

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, obj: Mapping[str, Any]) -> "TokenizerManifest":
        return manifest_from_dict(obj, cls)


# ---------------------------------------------------------------------------
# Tokenization and packing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TokenizedManifest:
    protocol_name: str
    tokenizer_manifest_sha256: str
    tokens_file: str
    tokens_sha256: str
    doc_index_file: str
    doc_index_sha256: str
    document_count: int
    total_tokens: int
    # Tokenization input policy: False (the protocol default) tokenizes the
    # original source text as stored; True would tokenize the canonical
    # NFC/newline-normalized text. Recorded so the policy is auditable.
    tokenizes_canonical_text: bool
    created_at_utc: str

    def validate(self) -> None:
        _validate_common_fields(self.protocol_name, self.created_at_utc)
        _is_hex256(self.tokenizer_manifest_sha256, "TokenizedManifest.tokenizer_manifest_sha256")
        if not self.tokens_file.endswith(".bin"):
            raise ManifestError("TokenizedManifest.tokens_file must be a .bin file.")
        _is_hex256(self.tokens_sha256, "TokenizedManifest.tokens_sha256")
        if not self.doc_index_file.endswith(".jsonl"):
            raise ManifestError("TokenizedManifest.doc_index_file must be a .jsonl file.")
        _is_hex256(self.doc_index_sha256, "TokenizedManifest.doc_index_sha256")
        if type(self.document_count) is not int or self.document_count < 1:
            raise ManifestError("TokenizedManifest.document_count must be a positive integer.")
        if type(self.total_tokens) is not int or self.total_tokens < 1:
            raise ManifestError("TokenizedManifest.total_tokens must be a positive integer.")

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, obj: Mapping[str, Any]) -> "TokenizedManifest":
        return manifest_from_dict(obj, cls)


@dataclass(frozen=True)
class OrderManifest:
    protocol_name: str
    seed: int
    split: str
    order_salt: str
    order_file: str
    order_sha256: str
    document_count: int
    documents_sha256: str
    assignment_sha256: str
    created_at_utc: str

    def validate(self) -> None:
        _validate_common_fields(self.protocol_name, self.created_at_utc)
        if type(self.seed) is not int or self.seed < 0:
            raise ManifestError("OrderManifest.seed must be a nonnegative integer.")
        if self.split not in _SPLITS:
            raise ManifestError(f"OrderManifest.split must be one of {_SPLITS}.")
        if not self.order_salt:
            raise ManifestError("OrderManifest.order_salt must be a non-empty string.")
        if not self.order_file.endswith(".jsonl"):
            raise ManifestError("OrderManifest.order_file must be a .jsonl file.")
        _is_hex256(self.order_sha256, "OrderManifest.order_sha256")
        if type(self.document_count) is not int or self.document_count < 1:
            raise ManifestError("OrderManifest.document_count must be a positive integer.")
        _is_hex256(self.documents_sha256, "OrderManifest.documents_sha256")
        _is_hex256(self.assignment_sha256, "OrderManifest.assignment_sha256")

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, obj: Mapping[str, Any]) -> "OrderManifest":
        return manifest_from_dict(obj, cls)


@dataclass(frozen=True)
class PackedManifest:
    protocol_name: str
    seed: int
    split: str
    sequence_length: int
    stride: int
    dtype: str
    packed_file: str
    packed_sha256: str
    num_samples: int
    tokens_packed: int
    tokens_leftover: int
    order_manifest_sha256: str
    tokens_manifest_sha256: str
    tokenizer_manifest_sha256: str
    created_at_utc: str

    def validate(self) -> None:
        _validate_common_fields(self.protocol_name, self.created_at_utc)
        if type(self.seed) is not int or self.seed < 0:
            raise ManifestError("PackedManifest.seed must be a nonnegative integer.")
        if self.split not in _SPLITS:
            raise ManifestError(f"PackedManifest.split must be one of {_SPLITS}.")
        if type(self.sequence_length) is not int or self.sequence_length < 1:
            raise ManifestError("PackedManifest.sequence_length must be a positive integer.")
        if self.stride != self.sequence_length + 1:
            raise ManifestError("PackedManifest.stride must equal sequence_length + 1.")
        if self.dtype != "<i4":
            raise ManifestError("PackedManifest.dtype must be '<i4' (little-endian int32).")
        if not self.packed_file.endswith(".bin"):
            raise ManifestError("PackedManifest.packed_file must be a .bin file.")
        _is_hex256(self.packed_sha256, "PackedManifest.packed_sha256")
        if type(self.num_samples) is not int or self.num_samples < 1:
            raise ManifestError("PackedManifest.num_samples must be a positive integer.")
        if self.tokens_packed != self.num_samples * self.stride:
            raise ManifestError("PackedManifest.tokens_packed must equal num_samples * stride.")
        if type(self.tokens_leftover) is not int or not 0 <= self.tokens_leftover < self.stride:
            raise ManifestError(
                "PackedManifest.tokens_leftover must be in [0, stride)."
            )
        for field_name in (
            "order_manifest_sha256",
            "tokens_manifest_sha256",
            "tokenizer_manifest_sha256",
        ):
            _is_hex256(getattr(self, field_name), f"PackedManifest.{field_name}")

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, obj: Mapping[str, Any]) -> "PackedManifest":
        return manifest_from_dict(obj, cls)
