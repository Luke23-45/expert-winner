"""Tokenization, packing, and the packed dataset reader."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from moe_bench.data import hashing, jsonlio, paths, pipeline
from moe_bench.data.errors import VerificationError
from moe_bench.data.packing import PackedTokenDataset, pack_tokens, tokenize_build
from tests.conftest import FakeTokenizer, build_fake_dataset, expected_split

EXTRA_ROWS = {
    "sample/10BT/000_00000.parquet": [
        (f"fill-a-{i:03d}", f"filler alpha document number {i} with padding", 10 + i)
        for i in range(20)
    ],
    "sample/10BT/000_00001.parquet": [
        (f"fill-b-{i:03d}", f"filler beta document number {i} extra padding", 12 + i)
        for i in range(20)
    ],
}


@pytest.fixture(scope="module")
def packed(settings, tmp_path_factory):
    root = tmp_path_factory.mktemp("pack")
    dataset = build_fake_dataset(root, settings, extra_rows=EXTRA_ROWS)
    pipeline.stage_build_documents(settings, dataset)
    pipeline.stage_assign_splits(settings, dataset)
    tokenize_manifest = pipeline.stage_tokenize(
        settings, dataset, tokenizer=FakeTokenizer()
    )
    order_manifest = pipeline.stage_build_order(settings, dataset, 17)
    pack_manifest = pipeline.stage_pack(settings, dataset, 17)
    build_dir = next((dataset / paths.BUILDS_DIR_NAME).iterdir())
    return dataset, build_dir, tokenize_manifest, order_manifest, pack_manifest


def _train_stream(build_dir, order_manifest, tokenized):
    index = {
        row["document_id"]: (row["offset"], row["length"])
        for row in jsonlio.iter_jsonl(build_dir / tokenized.doc_index_file)
    }
    tokens = np.fromfile(build_dir / tokenized.tokens_file, dtype="<i4")
    stream = []
    for row in jsonlio.iter_jsonl(build_dir / order_manifest.order_file):
        offset, length = index[row["document_id"]]
        stream.append(tokens[offset : offset + length])
    return np.concatenate(stream) if stream else np.empty(0, dtype="<i4")


def test_tokenize_manifest_and_files(packed, settings):
    dataset, build_dir, tokenized, _order, _pack = packed
    assert tokenized.document_count == 47  # 7 base retained + 40 filler
    assert tokenized.tokenizes_canonical_text is False
    tokens_path = build_dir / tokenized.tokens_file
    assert tokens_path.stat().st_size == tokenized.total_tokens * 4
    # Every document ends with the EOD token id 2 (append_eod policy).
    tokens = np.fromfile(tokens_path, dtype="<i4")
    index_rows = list(jsonlio.iter_jsonl(build_dir / tokenized.doc_index_file))
    assert len(index_rows) == tokenized.document_count
    running = 0
    for row in index_rows:
        assert row["offset"] == running
        assert row["length"] >= 1
        assert int(tokens[row["offset"] + row["length"] - 1]) == 2  # EOD
        running += row["length"]
    assert running == tokenized.total_tokens
    # Offsets are contiguous in index order (processing order).
    hashing.assert_file_sha256(
        tokens_path, tokenized.tokens_sha256, "tokens.bin (test)"
    )


def test_packed_rows_cover_exactly_the_ordered_stream(packed, settings):
    dataset, build_dir, tokenized, order, pack = packed
    stride = pack.stride
    assert stride == 9  # sequence_length 8 + 1
    expected_stream = _train_stream(build_dir, order, tokenized)
    train_tokens = sum(
        row["length"]
        for row in jsonlio.iter_jsonl(build_dir / tokenized.doc_index_file)
        if expected_split(row["document_id"], settings) == "train"
    )
    assert len(expected_stream) == train_tokens
    packed_rows = pack.num_samples
    assert packed_rows == len(expected_stream) // stride
    assert pack.tokens_packed == packed_rows * stride
    assert pack.tokens_leftover == len(expected_stream) - packed_rows * stride

    actual = np.fromfile(build_dir / pack.packed_file, dtype="<i4")
    assert actual.size == packed_rows * stride
    assert np.array_equal(actual, expected_stream[: packed_rows * stride])

    reader = PackedTokenDataset(
        build_dir / pack.packed_file, pack.num_samples, pack.sequence_length
    )
    assert len(reader) == packed_rows
    inputs, targets = reader[0]
    assert inputs.shape == (8,) and targets.shape == (8,)
    assert np.array_equal(inputs[1:], targets[:-1])


def test_pack_tokens_helper_matches_stream_semantics():
    tokens = np.arange(25, dtype="<i4")
    rows = pack_tokens(tokens, sequence_length=4)
    assert rows.shape == (5, 5)
    assert np.array_equal(rows[0], np.array([0, 1, 2, 3, 4], dtype="<i4"))
    with pytest.raises(ValueError):
        pack_tokens(np.arange(3, dtype="<i4"), sequence_length=4)
    with pytest.raises(ValueError):
        pack_tokens(np.arange(10, dtype="<i4"), sequence_length=0)


def test_budget_shortfall_fails_closed(settings, packed):
    dataset, _build_dir, _tokenized, _order, _pack = packed
    budgeted = dataclasses.replace(
        settings,
        data=dataclasses.replace(settings.data, token_budget=1 << 40),
    )
    pipeline.stage_build_order(budgeted, dataset, 42)
    with pytest.raises(VerificationError, match="token budget"):
        pipeline.stage_pack(budgeted, dataset, 42)


def test_payloads_are_immutable_even_without_stage_manifests(settings, tmp_path_factory):
    """A crash between payload and manifest must not allow an overwrite."""
    import os

    from moe_bench.data.errors import DataProtocolError
    from moe_bench.data.packing import tokenize_build

    root = tmp_path_factory.mktemp("payload-immutability")
    dataset = build_fake_dataset(root, settings)
    pipeline.stage_build_documents(settings, dataset)
    pipeline.stage_assign_splits(settings, dataset)
    pipeline.stage_tokenize(settings, dataset, tokenizer=FakeTokenizer())
    build_dir = next((dataset / paths.BUILDS_DIR_NAME).iterdir())

    # Simulate the crash window: payload on disk, manifest gone.
    os.unlink(paths.stage_manifest_path(build_dir, paths.TOKENIZE_STAGE))
    with pytest.raises(DataProtocolError, match="already exists without a stage manifest"):
        tokenize_build(settings, dataset, build_dir, tokenizer=FakeTokenizer())
