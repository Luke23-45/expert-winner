"""Subset adapter: verified FineWeb subset -> documents.jsonl + splits.

The subset build must produce exactly the same retained documents (same
IDs, canonical hashes, row indices, dedup decisions) and the same split
assignment as a full-pool build over the same shards; only the recorded
``shard`` names differ (``../subset_500m/<file>`` so tokenize can open them
via ``raw_dir / <shard>``). Verification failures must fail closed before
any row is read.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from moe_bench.data import jsonlio, paths, pipeline
from moe_bench.data.errors import DataProtocolError, ManifestError
from moe_bench.data.manifest import utc_now_iso
from moe_bench.settings import load_settings
from tests.conftest import (
    FAKE_COMMIT,
    FAKE_TOKENIZER_COMMIT,
    FakeTokenizer,
    build_fake_dataset,
)

SUBSET_DIR_NAME = "subset_500m"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _subset_manifest_for(subset_dir: Path, source_paths: list[Path]) -> dict:
    """Build a subset_manifest.json in the builder's format for given files."""
    verified_outputs = []
    total_rows = 0
    total_tokens = 0
    total_bytes = 0
    total_input_tokens = 0
    per_shard = []
    for source_path in source_paths:
        target = subset_dir / source_path.name
        table = pq.read_table(target, columns=["token_count"])
        tokens = [int(v) for v in table.column(0).to_pylist()]
        rows = pq.ParquetFile(target).metadata.num_rows
        file_tokens = sum(tokens)
        verified_outputs.append(
            {
                "file": target.name,
                "path": str(source_path),
                "size_bytes": target.stat().st_size,
                "sha256": _sha256_file(target),
                "num_rows": rows,
                "total_tokens": file_tokens,
                "num_row_groups": pq.ParquetFile(target).num_row_groups,
                "unique_dumps": None,
                "top_dumps": None,
            }
        )
        total_rows += rows
        total_tokens += file_tokens
        total_bytes += target.stat().st_size
        total_input_tokens += file_tokens
        per_shard.append(
            {
                "shard_name": target.name,
                "source_path": str(source_path),
                "quota_tokens": file_tokens,
                "selected_rgs_initial": 0,
                "rgs_actually_touched": 0,
                "rows_written": rows,
                "tokens_written": file_tokens,
                "duplicate_ids_skipped": 0,
            }
        )
    return {
        "created_utc": utc_now_iso(),
        "elapsed_sec": 0.0,
        "config": {
            "data_root": str(subset_dir.parent),
            "output_dir": str(subset_dir),
            "target_total_tokens": total_tokens,
            "strategy": "even_row_groups",
            "output_mode": "per_shard",
            "compression": "zstd",
        },
        "summary": {
            "num_input_shards": len(source_paths),
            "total_input_tokens": total_input_tokens,
            "target_total_tokens": total_tokens,
            "total_rows_written": total_rows,
            "total_tokens_written": total_tokens,
            "total_output_bytes": total_bytes,
        },
        "per_shard": per_shard,
        "verified_outputs": verified_outputs,
    }


def _write_subset(tmp_path: Path, settings, name: str):
    """Fake dataset + subset dir holding copies of its shards + manifest."""
    dataset = build_fake_dataset(tmp_path / name, settings)
    subset_dir = dataset / SUBSET_DIR_NAME
    subset_dir.mkdir(parents=True, exist_ok=True)
    raw_directory = paths.raw_dir(dataset)
    sources = sorted(raw_directory.rglob("*.parquet"))
    for source_path in sources:
        shutil.copyfile(source_path, subset_dir / source_path.name)
    manifest = _subset_manifest_for(subset_dir, sources)
    manifest_path = subset_dir / "subset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    sums_lines = [
        f"{entry['sha256']}  {entry['file']}\n" for entry in manifest["verified_outputs"]
    ]
    sums_lines.append(f"{_sha256_file(manifest_path)}  subset_manifest.json\n")
    (subset_dir / "SHA256SUMS.txt").write_text("".join(sums_lines), encoding="utf-8")
    return dataset, manifest_path


def _rows(build_dir: Path) -> list[dict]:
    return list(jsonlio.iter_jsonl(build_dir / paths.DOCUMENTS_FILENAME))


@pytest.fixture()
def full_build(tmp_path, settings):
    dataset = build_fake_dataset(tmp_path / "full", settings)
    manifest = pipeline.stage_build_documents(settings, dataset)
    build = pipeline.ensure_build_dir(settings, dataset)
    return dataset, manifest, build


def test_subset_build_matches_full_build(tmp_path, settings, full_build):
    _full_dataset, full_manifest, full_build_dir = full_build
    dataset, manifest_path = _write_subset(tmp_path, settings, "subset")
    manifest = pipeline.stage_build_documents(
        settings, dataset, subset_manifest=manifest_path
    )
    build = pipeline.ensure_build_dir(settings, dataset)
    assert manifest.document_count == full_manifest.document_count == 7
    assert manifest.discarded_count == full_manifest.discarded_count == 2
    assert manifest.empty_text_count == full_manifest.empty_text_count == 1
    assert manifest.fallback_id_count == full_manifest.fallback_id_count == 1
    assert manifest.revision == FAKE_COMMIT
    assert manifest.dedup_policy == "exact-normalized-text-before-split"

    subset_rows = _rows(build)
    full_rows = _rows(full_build_dir)
    assert len(subset_rows) == len(full_rows) == 7
    for subset_row, full_row in zip(subset_rows, full_rows):
        # Only the shard name differs (relative path so tokenize can open it).
        assert subset_row["shard"] == f"../{SUBSET_DIR_NAME}/{full_row['shard'].split('/')[-1]}"
        for key in (
            "document_id",
            "source_id",
            "fallback_id_used",
            "row_index",
            "canonical_text_sha256",
            "source_token_count",
        ):
            assert subset_row[key] == full_row[key], key

    # Provenance records the subset identity and the upstream acquisition.
    provenance = jsonlio.read_json(build / "subset_provenance.json")
    subset_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert provenance["subset_total_rows"] == 10
    assert provenance["subset_total_tokens"] == sum(
        entry["total_tokens"] for entry in subset_manifest["verified_outputs"]
    )
    assert provenance["subset_file_count"] == 2
    assert provenance["upstream"]["repo_id"] == settings.data.repo_id
    assert provenance["upstream"]["dataset_config"] == settings.data.dataset_config
    assert provenance["upstream"]["revision"] == FAKE_COMMIT
    assert provenance["documents"]["document_count"] == 7
    assert len(provenance["subset_files"]) == 2

    # The split assignment must be identical: it depends only on document
    # IDs, the salt, and the revision, all of which are unchanged.
    full_split = pipeline.stage_assign_splits(settings, _full_dataset)
    subset_split = pipeline.stage_assign_splits(settings, dataset)
    assert subset_split.counts == full_split.counts
    full_assignment = list(
        jsonlio.iter_jsonl(full_build_dir / paths.SPLIT_ASSIGNMENT_FILENAME)
    )
    subset_assignment = list(
        jsonlio.iter_jsonl(build / paths.SPLIT_ASSIGNMENT_FILENAME)
    )
    assert subset_assignment == full_assignment


def test_subset_downstream_tokenize_pack_matches_full(tmp_path, settings, full_build):
    """Tokenize/build-order/pack run natively on the subset build.

    The subset shard names (``../subset_500m/<file>``) resolve through
    ``raw_dir / <shard>`` so tokenize re-reads the source text with zero
    changes; the token stream, order, and pack must be byte-identical to
    the full build's.
    """
    _full_dataset, _full_manifest, full_build_dir = full_build
    pipeline.stage_assign_splits(settings, _full_dataset)
    full_tokenized = pipeline.stage_tokenize(
        settings, _full_dataset, tokenizer=FakeTokenizer()
    )
    full_order = pipeline.stage_build_order(settings, _full_dataset, 0)
    full_pack = pipeline.stage_pack(settings, _full_dataset, 0)

    dataset, manifest_path = _write_subset(tmp_path, settings, "downstream")
    pipeline.stage_build_documents(
        settings, dataset, subset_manifest=manifest_path
    )
    pipeline.stage_assign_splits(settings, dataset)
    tokenized = pipeline.stage_tokenize(settings, dataset, tokenizer=FakeTokenizer())
    order = pipeline.stage_build_order(settings, dataset, 0)
    pack = pipeline.stage_pack(settings, dataset, 0)

    build = pipeline.ensure_build_dir(settings, dataset)
    assert tokenized.document_count == full_tokenized.document_count == 7
    assert tokenized.total_tokens == full_tokenized.total_tokens
    assert (build / tokenized.tokens_file).read_bytes() == (
        full_build_dir / full_tokenized.tokens_file
    ).read_bytes()
    assert list(jsonlio.iter_jsonl(build / tokenized.doc_index_file)) == list(
        jsonlio.iter_jsonl(full_build_dir / full_tokenized.doc_index_file)
    )
    assert list(jsonlio.iter_jsonl(build / order.order_file)) == list(
        jsonlio.iter_jsonl(full_build_dir / full_order.order_file)
    )
    assert pack.tokens_packed == full_pack.tokens_packed
    assert pack.num_samples == full_pack.num_samples
    assert pack.packed_sha256 == full_pack.packed_sha256


def test_subset_revision_fallback(tmp_path):
    """data.revision null in config: the resolved source manifest pins it."""
    settings = load_settings(
        overrides=[
            f"tokenizer.revision={FAKE_TOKENIZER_COMMIT}",
            "data.sequence_length=8",
            "build.flush_documents=2",
            "build.flush_rows=4",
        ]
    )
    assert settings.data.revision is None
    dataset, manifest_path = _write_subset(tmp_path, settings, "fallback")
    manifest = pipeline.stage_build_documents(
        settings, dataset, subset_manifest=manifest_path
    )
    assert manifest.revision == FAKE_COMMIT
    assert manifest.document_count == 7


def test_subset_tampered_file_fails_closed(tmp_path, settings):
    dataset, manifest_path = _write_subset(tmp_path, settings, "tampered")
    target = dataset / SUBSET_DIR_NAME / "000_00000.parquet"
    data = bytearray(target.read_bytes())
    data[len(data) // 2] ^= 0xFF
    target.write_bytes(bytes(data))
    with pytest.raises(DataProtocolError, match="SHA-256 mismatch"):
        pipeline.stage_build_documents(
            settings, dataset, subset_manifest=manifest_path
        )


def test_subset_missing_file_fails_closed(tmp_path, settings):
    dataset, manifest_path = _write_subset(tmp_path, settings, "missing")
    (dataset / SUBSET_DIR_NAME / "000_00001.parquet").unlink()
    with pytest.raises(DataProtocolError, match="do not match"):
        pipeline.stage_build_documents(
            settings, dataset, subset_manifest=manifest_path
        )


def test_subset_extra_parquet_fails_closed(tmp_path, settings):
    dataset, manifest_path = _write_subset(tmp_path, settings, "extra")
    shutil.copyfile(
        dataset / SUBSET_DIR_NAME / "000_00000.parquet",
        dataset / SUBSET_DIR_NAME / "999_99999.parquet",
    )
    with pytest.raises(DataProtocolError, match="do not match"):
        pipeline.stage_build_documents(
            settings, dataset, subset_manifest=manifest_path
        )


def test_subset_bad_manifest_fails_closed(tmp_path, settings):
    dataset, manifest_path = _write_subset(tmp_path, settings, "badmanifest")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    del payload["verified_outputs"]
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with pytest.raises(ManifestError, match="verified_outputs"):
        pipeline.stage_build_documents(
            settings, dataset, subset_manifest=manifest_path
        )
