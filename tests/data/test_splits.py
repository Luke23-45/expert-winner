"""Split assignment and the per-seed document order."""

from __future__ import annotations

import pytest

from moe_bench.data import hashing, jsonlio, paths, pipeline
from moe_bench.data.errors import VerificationError
from tests.conftest import build_fake_dataset, expected_split


@pytest.fixture()
def split_built(settings, tmp_path):
    dataset = build_fake_dataset(tmp_path, settings)
    pipeline.stage_build_documents(settings, dataset)
    manifest = pipeline.stage_assign_splits(settings, dataset)
    build_dir = next((dataset / paths.BUILDS_DIR_NAME).iterdir())
    return dataset, build_dir, manifest


def test_assignment_matches_independent_rule(split_built, settings):
    dataset, build_dir, manifest = split_built
    counts = {"train": 0, "validation": 0, "test": 0}
    for row in jsonlio.iter_jsonl(build_dir / paths.SPLIT_ASSIGNMENT_FILENAME):
        expected = expected_split(row["document_id"], settings)
        assert row["split"] == expected
        counts[expected] += 1
    assert counts == manifest.counts
    assert sum(counts.values()) == 7


def test_assignment_is_aligned_with_documents(split_built):
    dataset, build_dir, _manifest = split_built
    document_ids = [
        row["document_id"]
        for row in jsonlio.iter_jsonl(build_dir / paths.DOCUMENTS_FILENAME)
    ]
    assigned_ids = [
        row["document_id"]
        for row in jsonlio.iter_jsonl(build_dir / paths.SPLIT_ASSIGNMENT_FILENAME)
    ]
    assert assigned_ids == document_ids


def test_cross_split_audit_fails_on_synthetic_duplicate(settings, tmp_path):
    """A canonical hash spanning two splits must fail the manifest build."""
    dataset = build_fake_dataset(tmp_path, settings)
    # Find two synthetic ids with the same canonical hash (they share text)
    # whose digests land in different splits.
    text = "collision probe"
    canonical_hash = hashing.sha256_bytes(hashing.canonical_bytes(text))
    by_split: dict[str, str] = {}
    for i in range(100000):
        candidate = f"probe-{i}"
        split = expected_split(candidate, settings)
        if split not in by_split:
            by_split[split] = candidate
        if len(by_split) == 2:
            break
    assert len(by_split) == 2

    pipeline.stage_build_documents(settings, dataset)
    build_dir = next((dataset / paths.BUILDS_DIR_NAME).iterdir())
    # Overwrite documents.jsonl with two same-content documents under ids
    # that fall into different splits, and fix the manifest hash.
    from moe_bench.data.manifest import DocumentRecord

    rows = []
    for document_id in sorted(by_split.values()):
        rows.append(
            {
                "document_id": document_id,
                "source_id": document_id,
                "fallback_id_used": False,
                "shard": "sample/10BT/000_00000.parquet",
                "row_index": 0,
                "canonical_text_sha256": canonical_hash,
                "source_token_count": None,
            }
        )
    jsonlio.write_jsonl_atomic(build_dir / paths.DOCUMENTS_FILENAME, rows)
    documents_manifest_path = paths.stage_manifest_path(
        build_dir, paths.DOCUMENTS_STAGE
    )
    payload = jsonlio.read_json(documents_manifest_path)
    payload["document_count"] = len(rows)
    payload["documents_sha256"] = hashing.sha256_file(
        build_dir / paths.DOCUMENTS_FILENAME
    )
    jsonlio.write_json_atomic(documents_manifest_path, payload)

    with pytest.raises(VerificationError, match="cross-split"):
        pipeline.stage_assign_splits(settings, dataset)


def test_stage_is_immutable(split_built, settings):
    dataset, _build_dir, _manifest = split_built
    from moe_bench.data.errors import BuildStateError

    with pytest.raises(BuildStateError):
        pipeline.stage_assign_splits(settings, dataset)
