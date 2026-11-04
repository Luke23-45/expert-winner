"""Manifest schemas for the four classes with zero unit tests in
test_manifest.py (Phase 1 audit §7, P0): SourceFilesEntry/SourceFilesManifest,
DocumentsManifest, SplitManifest, TokenizerManifest.

Conventions mirror test_manifest.py: FAKE_COMMIT ("a"*40), UTC timestamps
ending in "Z", 64-char lowercase hex digests. from_dict() is strict about
unknown/missing keys but does not validate; validate() is called explicitly,
as in the existing file.
"""

from __future__ import annotations

import dataclasses

import pytest

from moe_bench.data.errors import ManifestError
from moe_bench.data.manifest import (
    DocumentsManifest,
    SourceFilesEntry,
    SourceFilesManifest,
    SplitManifest,
    TokenizerManifest,
)
from tests.conftest import FAKE_COMMIT

HEX = "b" * 64
WHEN = "2026-10-28T00:00:00Z"


def _entry(**overrides):
    payload = {
        "relative_path": "sample/10BT/000_00000.parquet",
        "byte_size": 10,
        "hub_sha256": "d" * 64,
        "local_sha256": HEX,
        "status": "verified",
    }
    payload.update(overrides)
    # SourceFilesEntry has no from_dict (only the manifest classes do);
    # entries are converted by SourceFilesManifest.from_dict via _convert.
    return SourceFilesEntry(**payload)


def _source_files_manifest(**overrides):
    payload = {
        "protocol_name": "moe-feedback-data-v1",
        "repo_id": "HuggingFaceFW/fineweb",
        "revision": FAKE_COMMIT,
        "entries": [dataclasses.asdict(_entry())],
        "verified_byte_total": 10,
        "completed_at_utc": WHEN,
        "created_at_utc": WHEN,
    }
    payload.update(overrides)
    return SourceFilesManifest.from_dict(payload)


def _documents_manifest(**overrides):
    payload = {
        "protocol_name": "moe-feedback-data-v1",
        "repo_id": "HuggingFaceFW/fineweb",
        "dataset_config": "sample-10BT",
        "revision": FAKE_COMMIT,
        "dedup_policy": "exact-text",
        "selected_shards": ["sample/10BT/000_00000.parquet"],
        "document_count": 7,
        "documents_file": "documents.jsonl",
        "documents_sha256": HEX,
        "empty_text_count": 1,
        "discarded_count": 0,
        "duplicates_file": None,
        "duplicates_sha256": None,
        "fallback_id_count": 1,
        "created_at_utc": WHEN,
    }
    payload.update(overrides)
    return DocumentsManifest.from_dict(payload)


def _split_manifest(**overrides):
    payload = {
        "protocol_name": "moe-feedback-data-v1",
        "revision": FAKE_COMMIT,
        "split_salt": "moe-feedback-data-v1",
        "train_max": 0.97,
        "validation_max": 0.99,
        "counts": {"train": 7, "validation": 0, "test": 0},
        "assignment_file": "assignment.jsonl",
        "assignment_sha256": HEX,
        "documents_sha256": HEX,
        "created_at_utc": WHEN,
    }
    payload.update(overrides)
    return SplitManifest.from_dict(payload)


def _tokenizer_manifest(**overrides):
    payload = {
        "protocol_name": "moe-feedback-data-v1",
        "repo_id": "meta-llama/Llama-3.2-1B",
        "revision": FAKE_COMMIT,
        "files_sha256": {"tokenizer.json": HEX},
        "vocab_size": 32000,
        "bos_token_id": None,
        "eos_token_id": 2,
        "pad_token_id": None,
        "eod_token_id": 2,
        "append_eod": True,
        "encode_add_special_tokens": False,
        "library": "transformers",
        "library_version": "4.44.0",
        "tokenizer_dir": "tokenizer",
        "created_at_utc": WHEN,
    }
    payload.update(overrides)
    return TokenizerManifest.from_dict(payload)


# --- SourceFilesEntry -----------------------------------------------------------

def test_source_files_entry_roundtrip_and_validate():
    entry = _entry()
    entry.validate()
    # No from_dict/to_dict on the entry class itself; round-trip through the
    # plain dataclass mapping, which is what the manifest converter consumes.
    assert SourceFilesEntry(**dataclasses.asdict(entry)) == entry


def test_source_files_entry_hub_sha256_may_be_null():
    _entry(hub_sha256=None).validate()


def test_source_files_entry_rejects_non_verified_status():
    with pytest.raises(ManifestError, match="must be 'verified'"):
        _entry(status="pending").validate()


def test_source_files_entry_rejects_negative_byte_size():
    with pytest.raises(ManifestError, match="nonnegative integer"):
        _entry(byte_size=-1).validate()


def test_source_files_entry_rejects_bad_local_sha256():
    with pytest.raises(ManifestError, match="64-character"):
        _entry(local_sha256="xyz").validate()


# --- SourceFilesManifest --------------------------------------------------------

def test_source_files_manifest_roundtrip_and_validate():
    manifest = _source_files_manifest()
    manifest.validate()
    assert SourceFilesManifest.from_dict(manifest.to_dict()) == manifest


def test_source_files_manifest_rejects_empty_entries():
    with pytest.raises(ManifestError, match="must not be empty"):
        _source_files_manifest(entries=[], verified_byte_total=0).validate()


def test_source_files_manifest_rejects_duplicate_paths():
    dup = dataclasses.asdict(_entry())
    with pytest.raises(ManifestError, match="duplicate paths"):
        _source_files_manifest(
            entries=[dataclasses.asdict(_entry()), dup],
            verified_byte_total=20,
        ).validate()


def test_source_files_manifest_rejects_byte_total_mismatch():
    with pytest.raises(ManifestError, match="does not equal the sum"):
        _source_files_manifest(verified_byte_total=11).validate()


def test_source_files_manifest_rejects_unknown_and_missing_keys():
    payload = dataclasses.asdict(_source_files_manifest())
    payload["surprise"] = 1
    with pytest.raises(ManifestError, match="unknown keys"):
        SourceFilesManifest.from_dict(payload)
    del payload["surprise"]
    del payload["repo_id"]
    with pytest.raises(ManifestError, match="missing keys"):
        SourceFilesManifest.from_dict(payload)


# --- DocumentsManifest -----------------------------------------------------------

def test_documents_manifest_roundtrip_and_validate():
    manifest = _documents_manifest()
    manifest.validate()
    assert DocumentsManifest.from_dict(manifest.to_dict()) == manifest


def test_documents_manifest_with_discards_requires_duplicates_fields():
    manifest = _documents_manifest(
        discarded_count=2,
        duplicates_file="duplicates.jsonl",
        duplicates_sha256=HEX,
    )
    manifest.validate()
    assert DocumentsManifest.from_dict(manifest.to_dict()) == manifest


def test_documents_manifest_rejects_duplicates_fields_without_discards():
    with pytest.raises(ManifestError, match="exactly when discarded_count"):
        _documents_manifest(
            duplicates_file="duplicates.jsonl",
            duplicates_sha256=HEX,
        ).validate()


def test_documents_manifest_rejects_discards_without_duplicates_fields():
    with pytest.raises(ManifestError, match="exactly when discarded_count"):
        _documents_manifest(discarded_count=2).validate()


def test_documents_manifest_rejects_non_jsonl_documents_file():
    with pytest.raises(ManifestError, match=r"\.jsonl"):
        _documents_manifest(documents_file="documents.txt").validate()


def test_documents_manifest_rejects_zero_document_count():
    with pytest.raises(ManifestError, match="positive integer"):
        _documents_manifest(document_count=0).validate()


def test_documents_manifest_rejects_empty_selected_shards():
    with pytest.raises(ManifestError, match="must not be empty"):
        _documents_manifest(selected_shards=[]).validate()


# --- SplitManifest ---------------------------------------------------------------

def test_split_manifest_roundtrip_and_validate():
    manifest = _split_manifest()
    manifest.validate()
    assert SplitManifest.from_dict(manifest.to_dict()) == manifest


def test_split_manifest_rejects_inverted_boundaries():
    with pytest.raises(ManifestError, match="0 < train_max"):
        _split_manifest(train_max=0.99, validation_max=0.97).validate()


def test_split_manifest_rejects_missing_split_key():
    with pytest.raises(ManifestError, match="exactly the keys"):
        _split_manifest(counts={"train": 7, "validation": 0}).validate()


def test_split_manifest_rejects_all_zero_counts():
    with pytest.raises(ManifestError, match="at least one document"):
        _split_manifest(counts={"train": 0, "validation": 0, "test": 0}).validate()


def test_split_manifest_rejects_non_jsonl_assignment_file():
    with pytest.raises(ManifestError, match=r"\.jsonl"):
        _split_manifest(assignment_file="assignment.txt").validate()


# --- TokenizerManifest -----------------------------------------------------------

def test_tokenizer_manifest_roundtrip_and_validate():
    manifest = _tokenizer_manifest()
    manifest.validate()
    assert TokenizerManifest.from_dict(manifest.to_dict()) == manifest


def test_tokenizer_manifest_rejects_eod_not_equal_eos():
    with pytest.raises(ManifestError, match="must equal eos_token_id"):
        _tokenizer_manifest(eod_token_id=3).validate()


def test_tokenizer_manifest_rejects_append_eod_false():
    with pytest.raises(ManifestError, match="must be true"):
        _tokenizer_manifest(append_eod=False).validate()


def test_tokenizer_manifest_rejects_special_tokens_true():
    with pytest.raises(ManifestError, match="must be false"):
        _tokenizer_manifest(encode_add_special_tokens=True).validate()


def test_tokenizer_manifest_rejects_non_transformers_library():
    with pytest.raises(ManifestError, match="must be 'transformers'"):
        _tokenizer_manifest(library="sentencepiece").validate()


def test_tokenizer_manifest_rejects_absolute_tokenizer_dir():
    with pytest.raises(ManifestError, match="relative directory"):
        _tokenizer_manifest(tokenizer_dir="/tmp/tokenizer").validate()


def test_tokenizer_manifest_rejects_empty_files_sha256():
    with pytest.raises(ManifestError, match="must not be empty"):
        _tokenizer_manifest(files_sha256={}).validate()


def test_tokenizer_manifest_rejects_zero_vocab_size():
    with pytest.raises(ManifestError, match="positive integer"):
        _tokenizer_manifest(vocab_size=0).validate()
