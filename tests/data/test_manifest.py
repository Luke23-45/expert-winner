"""Manifest schemas: strict round-trips and fail-closed validation."""

from __future__ import annotations

import pytest

from moe_bench.data.errors import ManifestError
from moe_bench.data.manifest import (
    DocumentRecord,
    OrderManifest,
    PackedManifest,
    SourceManifest,
    TokenizedManifest,
)


def _source_manifest(**overrides):
    from tests.conftest import FAKE_COMMIT

    payload = {
        "protocol_name": "moe-feedback-data-v1",
        "repo_id": "HuggingFaceFW/fineweb",
        "dataset_config": "sample-10BT",
        "source_prefix": "sample/10BT/",
        "split": "train",
        "revision": FAKE_COMMIT,
        "license": "ODC-By-1.0",
        "card_url": "https://huggingface.co/datasets/HuggingFaceFW/fineweb",
        "card_sha256": "c" * 64,
        "access_date_utc": "2026-10-28T00:00:00Z",
        "files": [
            {
                "relative_path": "sample/10BT/000_00000.parquet",
                "byte_size": 10,
                "hub_sha256": "d" * 64,
            }
        ],
        "tool_versions": {"python": "3.14", "huggingface_hub": "1.0"},
        "created_at_utc": "2026-10-28T00:00:00Z",
    }
    payload.update(overrides)
    return payload


def test_source_manifest_roundtrip():
    manifest = SourceManifest.from_dict(_source_manifest())
    manifest.validate()
    revived = SourceManifest.from_dict(manifest.to_dict())
    assert revived == manifest


def test_unknown_and_missing_keys_fail():
    payload = _source_manifest()
    payload["surprise"] = 1
    with pytest.raises(ManifestError, match="unknown keys"):
        SourceManifest.from_dict(payload)
    payload = _source_manifest()
    del payload["license"]
    with pytest.raises(ManifestError, match="missing keys"):
        SourceManifest.from_dict(payload)


def test_short_revision_is_rejected():
    manifest = SourceManifest.from_dict(_source_manifest(revision="abc123"))
    with pytest.raises(ManifestError, match="commit SHA"):
        manifest.validate()


def test_bool_is_not_an_int_in_manifests():
    payload = _source_manifest()
    payload["files"][0]["byte_size"] = True
    with pytest.raises(ManifestError, match="integer"):
        SourceManifest.from_dict(payload)


def test_document_record_fallback_consistency():
    record = DocumentRecord(
        document_id="d" * 64,
        source_id=None,
        fallback_id_used=True,
        shard="sample/10BT/000_00000.parquet",
        row_index=0,
        canonical_text_sha256="e" * 64,
        source_token_count=None,
    )
    record.validate()
    bad = DocumentRecord(
        document_id="d" * 64,
        source_id="kept-id",
        fallback_id_used=True,
        shard="sample/10BT/000_00000.parquet",
        row_index=0,
        canonical_text_sha256="e" * 64,
        source_token_count=None,
    )
    with pytest.raises(ManifestError, match="null source_id"):
        bad.validate()


def test_packed_manifest_invariants():
    manifest = PackedManifest(
        protocol_name="moe-feedback-data-v1",
        seed=17,
        split="train",
        sequence_length=8,
        stride=9,
        dtype="<i4",
        packed_file="packed_seed17.bin",
        packed_sha256="f" * 64,
        num_samples=10,
        tokens_packed=90,
        tokens_leftover=3,
        order_manifest_sha256="0" * 64,
        tokens_manifest_sha256="1" * 64,
        tokenizer_manifest_sha256="2" * 64,
        created_at_utc="2026-10-28T00:00:00Z",
    )
    manifest.validate()
    bad = PackedManifest(
        **{
            **manifest.to_dict(),
            "tokens_packed": 89,
        }
    )
    with pytest.raises(ManifestError, match="num_samples"):
        bad.validate()
    bad_leftover = PackedManifest(**{**manifest.to_dict(), "tokens_leftover": 9})
    with pytest.raises(ManifestError, match="leftover"):
        bad_leftover.validate()


def test_order_manifest_roundtrip():
    manifest = OrderManifest(
        protocol_name="moe-feedback-data-v1",
        seed=3,
        split="train",
        order_salt="moe-feedback-data-order-v1",
        order_file="order_seed3.jsonl",
        order_sha256="a" * 64,
        document_count=5,
        documents_sha256="b" * 64,
        assignment_sha256="c" * 64,
        created_at_utc="2026-10-28T00:00:00Z",
    )
    manifest.validate()
    assert OrderManifest.from_dict(manifest.to_dict()) == manifest


def test_tokenized_manifest_requires_binary_and_index_names():
    manifest = TokenizedManifest(
        protocol_name="moe-feedback-data-v1",
        tokenizer_manifest_sha256="a" * 64,
        tokens_file="tokens.txt",
        tokens_sha256="b" * 64,
        doc_index_file="tokens_index.jsonl",
        doc_index_sha256="c" * 64,
        document_count=1,
        total_tokens=10,
        tokenizes_canonical_text=False,
        created_at_utc="2026-10-28T00:00:00Z",
    )
    with pytest.raises(ManifestError, match=r"\.bin"):
        manifest.validate()
