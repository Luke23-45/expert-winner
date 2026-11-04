"""Regression test for the CPU smoke-data path.

Seeds the offline smoke dataset into a temp dir, runs the real bench
stages (documents, splits, tokenize with the injected smoke tokenizer,
order, pack), exports the train split, and verifies the export and the
protocol checks. No network, no GPU, no Megatron checkout needed.

The counts below pin the current smoke text (12 paragraphs in
scripts/smoke_text.md). If the text is deliberately changed, update
the counts here together with docs/smoke-cpu-run.md.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from seed_smoke_data import (
    compute_smoke_identities,
    load_smoke_settings,
    seed,
)
from smoke_tokenizer import (
    UNK_TOKEN_ID,
    SmokeTokenizer,
    load_vocab_file,
    tokenize_text,
)

from moe_bench.data import checks, jsonlio, paths, pipeline
from moe_bench.export.megatron import export_split, verify_export


def test_smoke_tokenizer_is_deterministic_and_covers_smoke_text():
    documents, vocab, _dr, _tr = compute_smoke_identities()
    tokenizer = SmokeTokenizer(vocab)
    for _doc_id, text in documents:
        ids = tokenizer.encode(text, add_special_tokens=False)
        assert ids == tokenizer.encode(text, add_special_tokens=False)
        assert UNK_TOKEN_ID not in ids  # vocab is built from this text
        assert all(isinstance(i, int) and i >= 0 for i in ids)
    assert tokenizer.encode("xyzzy") == [UNK_TOKEN_ID]
    assert tokenizer.encode("xyzzy plugh") == [UNK_TOKEN_ID, UNK_TOKEN_ID]
    assert tokenize_text("hello, world!") == ["hello", ",", "world", "!"]


def test_smoke_pipeline_end_to_end(tmp_path):
    documents, vocab, data_revision, tokenizer_revision = compute_smoke_identities()
    assert len(documents) == 12
    summary = seed(tmp_path, force=False)
    assert summary["documents"] == 12
    settings = load_smoke_settings(data_revision, tokenizer_revision)
    dataset = paths.dataset_dir(tmp_path, settings.data.name)

    pipeline.stage_build_documents(settings, dataset)
    pipeline.stage_assign_splits(settings, dataset)
    tokenizer = SmokeTokenizer(
        load_vocab_file(
            paths.tokenizer_dir(dataset, settings.tokenizer.name) / "vocab.json"
        )
    )
    pipeline.stage_tokenize(settings, dataset, tokenizer=tokenizer)
    pipeline.stage_build_order(settings, dataset, 17)
    pipeline.stage_pack(settings, dataset, 17)
    build = pipeline.ensure_build_dir(settings, dataset)

    counts: dict[str, int] = {}
    for row in jsonlio.iter_jsonl(build / paths.SPLIT_ASSIGNMENT_FILENAME):
        counts[row["split"]] = counts.get(row["split"], 0) + 1
    assert sum(counts.values()) == 12

    exports = tmp_path / "exports"
    exports.mkdir()
    for split, count in counts.items():
        if count == 0:
            continue
        prefix = exports / f"smoke_{split}"
        export_split(settings, dataset, build, split, prefix)
        report = verify_export(prefix)
        assert report["sequence_count"] == count
        assert report["token_total"] > 0

    results = checks.run_checks(settings, dataset)
    _passed, failed, _skipped = checks.summarize(results)
    assert failed == 0
