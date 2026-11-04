"""End-to-end export tests over the offline data-build fixture."""

from __future__ import annotations

import numpy as np
import pytest

from moe_bench.data import hashing, jsonlio, paths, pipeline
from moe_bench.data.errors import ExportError
from moe_bench.data.packing import load_tokenized_manifest
from moe_bench.export.megatron import (
    export_split,
    load_export_manifest,
    resolve_build_dir,
    verify_export,
)
from moe_bench.export.indexed_format import read_index
from tests.conftest import FakeTokenizer, build_fake_dataset, expected_split

EXTRA_ROWS = {
    "sample/10BT/000_00000.parquet": [
        (f"exp-a-{i:03d}", f"export filler alpha document {i} padding", 10 + i)
        for i in range(60)
    ],
    "sample/10BT/000_00001.parquet": [
        (f"exp-b-{i:03d}", f"export filler beta document {i} extra padding", 12 + i)
        for i in range(60)
    ],
}


@pytest.fixture(scope="module")
def built(settings, tmp_path_factory):
    root = tmp_path_factory.mktemp("export")
    dataset = build_fake_dataset(root, settings, extra_rows=EXTRA_ROWS)
    pipeline.stage_build_documents(settings, dataset)
    pipeline.stage_assign_splits(settings, dataset)
    pipeline.stage_tokenize(settings, dataset, tokenizer=FakeTokenizer())
    build_dir = next((dataset / paths.BUILDS_DIR_NAME).iterdir())

    # Expected per-split document counts from the independent split rule.
    counts = {"train": 0, "validation": 0, "test": 0}
    for row in jsonlio.iter_jsonl(build_dir / paths.SPLIT_ASSIGNMENT_FILENAME):
        counts[row["split"]] += 1
    return dataset, build_dir, counts


def _exported_token_totals(build_dir, split, settings):
    tokenized = load_tokenized_manifest(build_dir)
    index = list(jsonlio.iter_jsonl(build_dir / tokenized.doc_index_file))
    total = 0
    for row in index:
        if expected_split(row["document_id"], settings) == split:
            total += row["length"]
    return total


def test_export_train_matches_the_frozen_stream(built, settings, tmp_path):
    dataset, build_dir, counts = built
    out_prefix = tmp_path / "fineweb_train"
    manifest = export_split(settings, dataset, build_dir, "train", out_prefix)
    assert manifest.split == "train"
    assert manifest.sequence_count == counts["train"]
    assert counts["train"] > 0
    assert manifest.token_total == _exported_token_totals(build_dir, "train", settings)
    assert manifest.build_id == build_dir.name
    assert manifest.smoke_truncated is False

    # Read back and compare the first exported sequence against tokens.bin.
    meta = read_index(out_prefix.with_name("fineweb_train.idx"))
    tokens = np.fromfile(build_dir / "tokens.bin", dtype="<i4")
    first_length = int(meta.sequence_lengths[0])
    exported_first = np.fromfile(
        out_prefix.with_name("fineweb_train.bin"), dtype="<i4", count=first_length
    )
    index_rows = list(jsonlio.iter_jsonl(build_dir / "tokens_index.jsonl"))
    first_train = next(
        row for row in index_rows if expected_split(row["document_id"], settings) == "train"
    )
    assert np.array_equal(
        exported_first,
        tokens[first_train["offset"] : first_train["offset"] + first_train["length"]],
    )

    report = verify_export(out_prefix)
    assert report["sequence_count"] == counts["train"]


def test_export_only_when_the_split_is_nonempty(built, settings, tmp_path):
    dataset, build_dir, counts = built
    # Deterministic fixture counts (fixed salt + fixed ids): validation has
    # exactly exp-b-000/exp-b-047, test has none. Pinning this makes both
    # branches below provably live instead of conditionally dead.
    assert counts == {"train": 125, "validation": 2, "test": 0}
    branches = {}
    for split in ("validation", "test"):
        out_prefix = tmp_path / f"fineweb_{split}"
        if counts[split] == 0:
            with pytest.raises(ExportError, match="produced no documents"):
                export_split(settings, dataset, build_dir, split, out_prefix)
            branches[split] = "empty"
        else:
            manifest = export_split(settings, dataset, build_dir, split, out_prefix)
            assert manifest.sequence_count == counts[split]
            branches[split] = "exported"
    assert branches == {"validation": "exported", "test": "empty"}


def test_export_is_immutable(built, settings, tmp_path):
    dataset, build_dir, _counts = built
    out_prefix = tmp_path / "fineweb_train"
    export_split(settings, dataset, build_dir, "train", out_prefix)
    with pytest.raises(ExportError, match="immutable"):
        export_split(settings, dataset, build_dir, "train", out_prefix)


def test_export_refuses_drifted_inputs(built, settings, tmp_path):
    dataset, build_dir, _counts = built
    # Tamper with the tokenized manifest's token total so it disagrees with
    # the actual tokens.bin size; the export must fail closed on the drift.
    tokens_manifest_path = build_dir / "tokens_manifest.json"
    payload = jsonlio.read_json(tokens_manifest_path)
    payload["total_tokens"] += 1
    jsonlio.write_json_atomic(tokens_manifest_path, payload)
    try:
        with pytest.raises(ExportError, match="does not match|records"):
            export_split(settings, dataset, build_dir, "train", tmp_path / "drift")
    finally:
        payload["total_tokens"] -= 1
        jsonlio.write_json_atomic(tokens_manifest_path, payload)


def test_export_recorded_hashes_match_disk(built, settings, tmp_path):
    dataset, build_dir, _counts = built
    out_prefix = tmp_path / "fineweb_train"
    export_split(settings, dataset, build_dir, "train", out_prefix)
    manifest = load_export_manifest(out_prefix)
    assert hashing.sha256_file(out_prefix.with_name(manifest.bin_file)) == manifest.bin_sha256
    assert hashing.sha256_file(out_prefix.with_name(manifest.idx_file)) == manifest.idx_sha256


def test_smoke_truncation_is_recorded(built, settings, tmp_path):
    dataset, build_dir, counts = built
    out_prefix = tmp_path / "smoke_train"
    manifest = export_split(
        settings, dataset, build_dir, "train", out_prefix, max_documents=3
    )
    assert manifest.smoke_truncated is True
    assert manifest.sequence_count == min(3, counts["train"])
    report = verify_export(out_prefix)
    assert report["smoke_truncated"] is True


def test_resolve_build_dir_requires_explicit_choice_when_ambiguous(
    settings, tmp_path
):
    import dataclasses

    dataset = build_fake_dataset(tmp_path, settings, extra_rows=EXTRA_ROWS)
    pipeline.stage_build_documents(settings, dataset)
    first = resolve_build_dir(settings, dataset, None)
    assert resolve_build_dir(settings, dataset, first.name) == first
    # A different sequence length changes the build identity -> second build,
    # which makes the implicit single-build resolution ambiguous.
    variant = dataclasses.replace(
        settings,
        data=dataclasses.replace(settings.data, sequence_length=16),
    )
    pipeline.stage_build_documents(variant, dataset)
    with pytest.raises(ExportError, match="build-id"):
        resolve_build_dir(settings, dataset, None)


def test_verify_export_catches_tampered_bin(built, settings, tmp_path):
    from moe_bench.data.errors import DataProtocolError

    dataset, build_dir, counts = built
    out_prefix = tmp_path / "fineweb_train"
    export_split(settings, dataset, build_dir, "train", out_prefix)
    bin_path = out_prefix.with_name(out_prefix.name + ".bin")
    payload = bytearray(bin_path.read_bytes())
    payload[0] ^= 0xFF
    bin_path.write_bytes(bytes(payload))
    with pytest.raises(DataProtocolError, match="content hash changed"):
        verify_export(out_prefix)


def test_verify_export_fast_skips_hash_but_keeps_layout(built, settings, tmp_path):
    dataset, build_dir, counts = built
    out_prefix = tmp_path / "fineweb_train"
    export_split(settings, dataset, build_dir, "train", out_prefix)
    bin_path = out_prefix.with_name(out_prefix.name + ".bin")
    payload = bytearray(bin_path.read_bytes())
    payload[0] ^= 0xFF
    bin_path.write_bytes(bytes(payload))
    # Same tamper as above, but --fast skips the hash: layout still agrees.
    report = verify_export(out_prefix, fast=True)
    assert report["sequence_count"] == counts["train"]


def test_verify_export_missing_artifact_fails(built, settings, tmp_path):
    dataset, build_dir, counts = built
    out_prefix = tmp_path / "fineweb_train"
    export_split(settings, dataset, build_dir, "train", out_prefix)
    idx_path = out_prefix.with_name(out_prefix.name + ".idx")
    idx_path.unlink()
    with pytest.raises(ExportError, match="missing"):
        verify_export(out_prefix)
