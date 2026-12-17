"""Tests for the one-command smoke run (`moe-bench data smoke-run`).

This file replaces the prototype-era test that drove the deleted
scripts harness. It now covers the new UX: the CLI runner that
seeds, builds, tokenizes (production loader, no injection), orders,
packs, verifies, and exports the smoke dataset in one command, and
rebuilds cleanly on rerun.

The committed corpus is pinned here: 48 documents, splits 37/6/5,
3353 tokens, exports 2545/435/373. If the pages are deliberately
changed (and re-pinned), update these counts together with
docs/guides/smoke-cpu-run.md.
"""

from __future__ import annotations

from pathlib import Path

from moe_bench.cli import main
from moe_bench.data import jsonlio, paths, pipeline
from moe_bench.data.smoke import source as smoke_source
from moe_bench.data.smoke import tokenizer as smoke_tokenizer
from moe_bench.settings import dataset_overrides, load_settings


def _write_fixture_pages(pages_dir: Path, n_pages: int = 10, paras: int = 4) -> None:
    pages_dir.mkdir(parents=True, exist_ok=True)
    # Mirror the real layout: the card lives next to pages/, not in it.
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
    """(cli --set flags, matching Settings) for a fixture pages dir."""
    docs = smoke_source.load_pages(pages_dir)
    tree_hash = smoke_source.pages_tree_hash(pages_dir)
    vocab = smoke_tokenizer.build_vocab(docs)
    file_hashes = smoke_tokenizer.generate_tokenizer_files(vocab, canonical_dir)
    overrides = [
        f"data.revision={tree_hash}",
        f"tokenizer.revision={file_hashes['tokenizer.json'][:40]}",
    ]
    settings = load_settings(dataset_overrides("smoke") + overrides)
    flags: list[str] = []
    for override in overrides:
        flags += ["--set", override]
    return flags, settings


def test_smoke_run_cli_fixture(tmp_path):
    pages_dir = tmp_path / "pages"
    _write_fixture_pages(pages_dir)
    canonical_dir = tmp_path / "tokenizer"
    flags, settings = _fixture_settings(pages_dir, canonical_dir)
    root = tmp_path / "data"
    argv = [
        "data", "smoke-run", "--dataset", "smoke",
        "--data-root", str(root), "--pages-dir", str(pages_dir), *flags,
    ]
    assert main(argv) == 0
    # Rerun rebuilds from scratch instead of failing on existing stages.
    assert main(argv) == 0
    dataset = paths.dataset_dir(root, settings.data.name)
    assert paths.tokenizer_manifest_path(dataset, "smoke-wordlevel").is_file()
    exports = root / "exports"
    # Exports exist exactly for the non-empty splits (hash assignment
    # gives this fixture train 31 / validation 0 / test 9).
    build = pipeline.ensure_build_dir(settings, dataset)
    counts: dict[str, int] = {}
    for row in jsonlio.iter_jsonl(build / paths.SPLIT_ASSIGNMENT_FILENAME):
        counts[row["split"]] = counts.get(row["split"], 0) + 1
    for split, count in counts.items():
        for suffix in (".bin", ".idx", ".export_manifest.json"):
            artifact = exports / f"smoke_{split}{suffix}"
            assert artifact.is_file() == (count > 0), artifact


def test_smoke_run_real_pages(tmp_path):
    """The committed corpus through the one-command runner."""
    root = tmp_path / "data"
    assert main(["data", "smoke-run", "--data-root", str(root)]) == 0
    exports = root / "exports"
    expected = {"train": 2545, "validation": 435, "test": 373}
    for split, tokens in expected.items():
        manifest = jsonlio.read_json(
            exports / f"smoke_{split}.export_manifest.json"
        )
        assert manifest["token_total"] == tokens
    assert main(["data", "smoke-run", "--dataset", "fineweb",
                 "--data-root", str(root)]) == 1
