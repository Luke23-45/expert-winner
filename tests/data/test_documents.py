"""Document build: IDs, canonical text, dedup, and discarded-logging."""

from __future__ import annotations

import pytest

from moe_bench.data import jsonlio, paths, pipeline
from moe_bench.data.errors import DataProtocolError
from tests.conftest import build_fake_dataset, expected_split


@pytest.fixture()
def built(settings, tmp_path):
    dataset = build_fake_dataset(tmp_path, settings)
    manifest = pipeline.stage_build_documents(settings, dataset)
    return dataset, manifest


def test_document_build_counts_and_files(built, settings):
    dataset, manifest = built
    build = pipeline.ensure_build_dir(settings, dataset)
    assert manifest.document_count == 7  # 10 rows - 1 empty - 2 duplicates
    assert manifest.empty_text_count == 1
    assert manifest.discarded_count == 2
    assert manifest.fallback_id_count == 1  # the empty-id row
    assert manifest.duplicates_file == paths.DISCARDED_DUPLICATES_FILENAME
    assert (build / paths.DOCUMENTS_FILENAME).is_file()
    assert (build / paths.DISCARDED_DUPLICATES_FILENAME).is_file()


def test_dedup_retains_lexicographically_smallest_id(built):
    dataset, manifest = built
    build = dataset / paths.BUILDS_DIR_NAME
    build_dir = next(build.iterdir())
    rows = {row["document_id"]: row for row in jsonlio.iter_jsonl(
        build_dir / paths.DOCUMENTS_FILENAME
    )}
    # "duplicate content" appeared as id-2 and aaa-id-2; the smaller id wins.
    assert "aaa-id-2" in rows
    assert "id-2" not in rows
    # The NFC-equivalent pair canonicalizes to one document; the composed
    # and decomposed forms share one canonical hash, smaller id retained.
    assert "nfc-composed" in rows
    assert "nfc-decomposed" not in rows

    discarded = [
        row["discarded_document_id"]
        for row in jsonlio.iter_jsonl(build_dir / paths.DISCARDED_DUPLICATES_FILENAME)
    ]
    assert set(discarded) == {"id-2", "nfc-decomposed"}


def test_documents_sorted_by_shard_position_then_row(built):
    dataset, _manifest = built
    build_dir = next((dataset / paths.BUILDS_DIR_NAME).iterdir())
    seen = []
    for row in jsonlio.iter_jsonl(build_dir / paths.DOCUMENTS_FILENAME):
        seen.append((row["shard"], row["row_index"]))
    order = {
        "sample/10BT/000_00000.parquet": 0,
        "sample/10BT/000_00001.parquet": 1,
    }
    keyed = [(order[shard], row) for shard, row in seen]
    assert keyed == sorted(keyed)


def _independent_split(document_id, settings):
    """Split from first principles (hashlib + exact integer arithmetic),
    sharing nothing with moe_bench.data.hashing or tests.conftest.
    Mirrors the composition test_hashing verifies independently."""
    import hashlib

    from tests.conftest import FAKE_COMMIT

    digest = hashlib.sha256(
        (settings.data.salts.split + "\x00" + FAKE_COMMIT + "\x00" + document_id).encode(
            "utf-8"
        )
    ).digest()
    u = int.from_bytes(digest[:8], "big")
    if 50 * u < 49 * (1 << 64):
        return "train"
    if 100 * u < 99 * (1 << 64):
        return "validation"
    return "test"


def test_document_split_expectations_match_rule(built, settings):
    dataset, _manifest = built
    build_dir = next((dataset / paths.BUILDS_DIR_NAME).iterdir())
    # The old assertion (expected_split(...) in {train, validation, test})
    # could never fail: expected_split returns one of those three by
    # construction. Instead, every built document's split under the shared
    # rule helper must equal the fully independent computation.
    for row in jsonlio.iter_jsonl(build_dir / paths.DOCUMENTS_FILENAME):
        assert expected_split(row["document_id"], settings) == _independent_split(
            row["document_id"], settings
        )


def test_stage_is_immutable(built, settings):
    dataset, _manifest = built
    import dataclasses

    from moe_bench.data.errors import BuildStateError

    with pytest.raises(BuildStateError):
        pipeline.stage_build_documents(settings, dataset)


def test_id_collision_fails_closed(settings, tmp_path):
    dataset = build_fake_dataset(tmp_path, settings)
    # Inject a second row with the same id but different content into shard 1.
    import pyarrow as pa
    import pyarrow.parquet as pq

    shard = paths.raw_dir(dataset) / "sample/10BT/000_00000.parquet"
    table = pq.read_table(shard)
    mutated = pa.table(
        {
            "id": table.column("id").to_pylist() + ["id-1"],
            "text": table.column("text").to_pylist() + ["different text entirely"],
            "token_count": table.column("token_count").to_pylist() + [3],
        }
    )
    pq.write_table(mutated, shard)
    with pytest.raises(DataProtocolError, match="two different texts"):
        pipeline.stage_build_documents(settings, dataset)
