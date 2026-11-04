"""Tests for the smoke datamodule (Phase 2).

Covers the dataset registry, the pages -> documents parsing, the
pages-tree pin, the source/tokenizer builders, the CLI selector and
its fail-closed leaves, and a full CLI chain — including CLI
`tokenize` with NO injection (the Phase 2 gate: the production
loader reads the real HuggingFace tokenizer).

The arbitrating test is the stream-equality test: the loaded fast
tokenizer's stream must equal the Phase 1 reference encoder's
stream id for id on every smoke document. If it ever stops doing
so, Phase 2 does not ship.

Fixture pages are generated in tmp dirs; the real-corpus test reads
the committed smoke_data/pages/ read-only and builds in tmp.
"""

from __future__ import annotations

import importlib.metadata
from pathlib import Path

import pytest
from transformers import AutoTokenizer

from moe_bench.cli import main
from moe_bench.data import hashing, jsonlio, paths, pipeline
from moe_bench.data.errors import ConfigError, DataProtocolError
from moe_bench.data.smoke import source as smoke_source
from moe_bench.data.smoke import tokenizer as smoke_tokenizer
from moe_bench.export.megatron import export_split, verify_export
from moe_bench.settings import dataset_overrides, load_settings


def _write_fixture_pages(pages_dir: Path, n_pages: int = 10, paras: int = 4) -> None:
    pages_dir.mkdir(parents=True, exist_ok=True)
    # Mirror the real layout: the card lives next to pages/, not in it,
    # so it is snapshotted as provenance without entering the tree hash.
    (pages_dir.parent / "README.md").write_text(
        "# Fixture smoke card\n\nTest-only card.\n", encoding="utf-8"
    )
    for page in range(n_pages):
        lines = [f"# Fixture page {page}"]
        for para in range(paras):
            lines.append("")
            lines.append(
                f"Fixture page {page} paragraph {para} with distinct words "
                f"alpha{page} beta{para} gamma{page}{para} delta{page + para}."
            )
        (pages_dir / f"{page:02d}-fixture.md").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )


def _fixture_settings(pages_dir: Path, canonical_dir: Path):
    """Smoke settings pinned to a fixture pages tree (via --set wins).

    Generates the canonical tokenizer files first (mirroring repin),
    then pins the tokenizer revision to the tokenizer.json hash.
    """
    docs = smoke_source.load_pages(pages_dir)
    tree_hash = smoke_source.pages_tree_hash(pages_dir)
    vocab = smoke_tokenizer.build_vocab(docs)
    file_hashes = smoke_tokenizer.generate_tokenizer_files(vocab, canonical_dir)
    tok_hash = file_hashes["tokenizer.json"][:40]
    settings = load_settings(
        dataset_overrides("smoke")
        + [f"data.revision={tree_hash}", f"tokenizer.revision={tok_hash}"]
    )
    return settings, docs, tree_hash, tok_hash


def test_dataset_registry():
    assert dataset_overrides("fineweb") == ["data=fineweb_10bt", "tokenizer=gpt2"]
    assert dataset_overrides("smoke") == ["data=smoke", "tokenizer=smoke-wordlevel"]
    with pytest.raises(ConfigError):
        dataset_overrides("bogus")


def test_smoke_settings_groups():
    settings = load_settings(dataset_overrides("smoke"))
    assert settings.data.name == "smoke"
    assert settings.data.repo_id == "local/smoke"
    assert settings.data.split_fractions.train_max == 0.80
    assert settings.data.split_fractions.validation_max == 0.90
    assert settings.data.sequence_length == 128
    assert settings.tokenizer.name == "smoke-wordlevel"


def test_pages_parsing_and_tree_hash(tmp_path):
    pages_dir = tmp_path / "pages"
    _write_fixture_pages(pages_dir, n_pages=2, paras=3)
    docs = smoke_source.load_pages(pages_dir)
    assert len(docs) == 6
    assert docs[0][0] == "00-fixture-01"
    assert docs[-1][0] == "01-fixture-03"
    first_hash = smoke_source.pages_tree_hash(pages_dir)
    assert first_hash == smoke_source.pages_tree_hash(pages_dir)
    assert len(first_hash) == 40
    (pages_dir / "00-fixture.md").write_text(
        (pages_dir / "00-fixture.md").read_text(encoding="utf-8") + "\nExtra line.\n",
        encoding="utf-8",
    )
    assert smoke_source.pages_tree_hash(pages_dir) != first_hash


def test_source_builder_rejects_duplicates_and_short_corpus(tmp_path):
    pages_dir = tmp_path / "pages"
    _write_fixture_pages(pages_dir, n_pages=1, paras=2)
    docs = smoke_source.load_pages(pages_dir)
    with pytest.raises(DataProtocolError, match="at least 40"):
        smoke_source._assert_documents(docs)
    pages_dir2 = tmp_path / "pages2"
    _write_fixture_pages(pages_dir2, n_pages=10, paras=4)
    docs2 = smoke_source.load_pages(pages_dir2)
    docs2.append((docs2[0][0] + "-copy", docs2[0][1]))
    with pytest.raises(DataProtocolError, match="identical canonical text"):
        smoke_source._assert_documents(docs2)


def test_smoke_tokenizer_builder_and_stream(tmp_path):
    pages_dir = tmp_path / "pages"
    _write_fixture_pages(pages_dir)
    canonical_dir = tmp_path / "tokenizer"
    settings, docs, _tree_hash, _tok_hash = _fixture_settings(
        pages_dir, canonical_dir
    )
    dataset = tmp_path / "smoke"
    manifest = smoke_tokenizer.build_tokenizer(
        settings, dataset, docs, canonical_dir=canonical_dir
    )
    assert manifest.vocab_size == len(smoke_tokenizer.build_vocab(docs)) + 2
    assert manifest.eod_token_id == manifest.eos_token_id == 0
    assert manifest.library == "transformers"
    assert manifest.library_version == importlib.metadata.version("transformers")
    assert set(manifest.files_sha256) == set(smoke_tokenizer.TOKENIZER_FILES)
    loaded = AutoTokenizer.from_pretrained(
        str(paths.tokenizer_dir(dataset, settings.tokenizer.name)),
        local_files_only=True,
        use_fast=True,
    )
    assert loaded.eos_token_id == 0
    reference = smoke_tokenizer.SmokeTokenizer(smoke_tokenizer.build_vocab(docs))
    for _doc_id, text in docs:
        assert loaded.encode(text, add_special_tokens=False) == reference.encode(
            text, add_special_tokens=False
        )
    assert loaded.encode("xyzzy", add_special_tokens=False) == [
        smoke_tokenizer.UNK_TOKEN_ID
    ]


def test_tokenizer_json_stream_equals_phase1_on_real_pages(tmp_path):
    """Arbitrating test: HF stream == reference stream, id for id."""
    pages_dir = smoke_source.find_pages_dir()
    docs = smoke_source.load_pages(pages_dir)
    assert len(docs) == 48
    vocab = smoke_tokenizer.build_vocab(docs)
    canonical_dir = tmp_path / "tokenizer"
    smoke_tokenizer.generate_tokenizer_files(vocab, canonical_dir)
    loaded = AutoTokenizer.from_pretrained(
        str(canonical_dir), local_files_only=True, use_fast=True
    )
    assert loaded.eos_token_id == 0
    assert len(loaded) == 850
    reference = smoke_tokenizer.SmokeTokenizer(vocab)
    for doc_id, text in docs:
        assert loaded.encode(text, add_special_tokens=False) == reference.encode(
            text, add_special_tokens=False
        ), f"stream mismatch on {doc_id}"


def test_repin_helper_rewrites_one_line(tmp_path):
    config = tmp_path / "smoke.yaml"
    config.write_text("name: smoke\nrevision: null\n", encoding="utf-8")
    old, new = smoke_source._repin_config_file(config, "a" * 40)
    assert (old, new) == ("null", "a" * 40)
    assert config.read_text(encoding="utf-8") == "name: smoke\nrevision: " + "a" * 40 + "\n"


def test_cli_seed_stages_export_and_bench_plan(tmp_path):
    pages_dir = tmp_path / "pages"
    _write_fixture_pages(pages_dir)
    canonical_dir = tmp_path / "tokenizer"
    _settings, _docs, tree_hash, tok_hash = _fixture_settings(
        pages_dir, canonical_dir
    )
    set_flags = [
        "--set",
        f"data.revision={tree_hash}",
        "--set",
        f"tokenizer.revision={tok_hash}",
    ]
    root = tmp_path / "data"
    assert (
        main(
            [
                "data", "seed-smoke", "--dataset", "smoke",
                "--data-root", str(root), "--pages-dir", str(pages_dir),
                *set_flags,
            ]
        )
        == 0
    )
    settings = load_settings(
        dataset_overrides("smoke")
        + [f"data.revision={tree_hash}", f"tokenizer.revision={tok_hash}"]
    )
    dataset = paths.dataset_dir(root, settings.data.name)
    assert main(["data", "build-documents", "--dataset", "smoke",
                 "--data-root", str(root), *set_flags]) == 0
    assert main(["data", "assign-splits", "--dataset", "smoke",
                 "--data-root", str(root), *set_flags]) == 0
    # Phase 2: CLI tokenize works with no injection (production loader).
    assert main(["data", "tokenize", "--dataset", "smoke",
                 "--data-root", str(root), *set_flags]) == 0
    assert main(["data", "build-order", "--dataset", "smoke",
                 "--data-root", str(root), "--seed", "17", *set_flags]) == 0
    assert main(["data", "pack", "--dataset", "smoke",
                 "--data-root", str(root), "--seed", "17", *set_flags]) == 0
    assert main(["data", "verify", "--dataset", "smoke",
                 "--data-root", str(root), "--allow-incomplete", *set_flags]) == 0
    build = pipeline.ensure_build_dir(settings, dataset)
    counts: dict[str, int] = {}
    for row in jsonlio.iter_jsonl(build / paths.SPLIT_ASSIGNMENT_FILENAME):
        counts[row["split"]] = counts.get(row["split"], 0) + 1
    assert sum(counts.values()) == 40
    exports = tmp_path / "exports"
    exports.mkdir()
    for split, count in counts.items():
        if count == 0:
            continue
        prefix = exports / f"smoke_{split}"
        export_split(settings, dataset, build, split, prefix)
        assert verify_export(prefix)["sequence_count"] == count
    plan_path = tmp_path / "plan.json"
    assert main(["bench", "plan", "--dataset", "smoke",
                 "--data-root", str(root), "--out", str(plan_path),
                 "--seeds", "17"]) == 0
    plan = jsonlio.read_json(plan_path)
    build_identity = paths.build_identity_path(build)
    assert (
        plan["protocol"]["data_manifest_sha256"]
        == hashing.sha256_file(build_identity)
    )


def test_cli_fail_closed_leaves(tmp_path):
    root = tmp_path / "data"
    assert main(["data", "resolve-source", "--dataset", "smoke",
                 "--data-root", str(root)]) == 1
    assert main(["data", "acquire-tokenizer", "--dataset", "smoke",
                 "--data-root", str(root)]) == 1
    assert main(["data", "seed-smoke", "--dataset", "fineweb",
                 "--data-root", str(root)]) == 1
    with pytest.raises(SystemExit):
        main(["data", "build-documents", "--dataset", "bogus",
              "--data-root", str(root)])
    # Fixture pages with no canonical tokenizer files: seed fails
    # closed at the tokenizer step (data revision pinned so the
    # source step passes).
    pages_dir = tmp_path / "pages"
    _write_fixture_pages(pages_dir)
    tree_hash = smoke_source.pages_tree_hash(pages_dir)
    assert main(["data", "seed-smoke", "--dataset", "smoke",
                 "--data-root", str(root), "--pages-dir", str(pages_dir),
                 "--set", f"data.revision={tree_hash}"]) == 1


def test_real_smoke_pages_build_and_splits(tmp_path):
    """The committed corpus: 48 docs, all three splits populated."""
    pages_dir = smoke_source.find_pages_dir()
    docs = smoke_source.load_pages(pages_dir)
    assert len(docs) == 48
    settings = load_settings(dataset_overrides("smoke"))
    root = tmp_path / "data"
    dataset = paths.dataset_dir(root, settings.data.name)
    smoke_source.seed_dataset(settings, dataset, pages_dir)
    manifest = jsonlio.read_json(paths.tokenizer_manifest_path(dataset, "smoke-wordlevel"))
    assert manifest["library"] == "transformers"
    assert manifest["library_version"] == importlib.metadata.version("transformers")
    assert manifest["revision"] == settings.tokenizer.revision
    pipeline.stage_build_documents(settings, dataset)
    pipeline.stage_assign_splits(settings, dataset)
    # Phase 2: production loader, no injection.
    pipeline.stage_tokenize(settings, dataset)
    pipeline.stage_build_order(settings, dataset, 17)
    pipeline.stage_pack(settings, dataset, 17)
    build = pipeline.ensure_build_dir(settings, dataset)
    counts: dict[str, int] = {}
    for row in jsonlio.iter_jsonl(build / paths.SPLIT_ASSIGNMENT_FILENAME):
        counts[row["split"]] = counts.get(row["split"], 0) + 1
    assert sum(counts.values()) == 48
    assert all(counts.get(split, 0) > 0 for split in ("train", "validation", "test"))
    exports = tmp_path / "exports"
    exports.mkdir()
    for split, count in counts.items():
        prefix = exports / f"smoke_{split}"
        export_split(settings, dataset, build, split, prefix)
        assert verify_export(prefix)["sequence_count"] == count
