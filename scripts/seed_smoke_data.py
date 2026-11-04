"""Seed the offline CPU smoke dataset (no network, no downloads).

Builds the dataset tree the bench pipeline expects, mirroring the
shapes the offline test suite constructs directly, but with real
authored text instead of fixture rows:

    <data-root>/smoke-2page/
        source/resolved_source.json     # content-digest revision
        source/dataset_card.md          # honest smoke card, not FineWeb
        raw/smoke/000_00000.parquet     # id / text / token_count rows
        raw/source_files.jsonl + source_files_manifest.json
        tokenizer/smoke-wordlevel/
            vocab.json, tokenizer_config.json, tokenizer_manifest.json
        builds/<build_id>/               # created later by the pipeline

The data revision is SHA-256(smoke_text.md)[:40] and the tokenizer
revision is SHA-256(vocab.json)[:40]. Those are content fingerprints,
not Hub commits; the manifests say so via the ``local/`` repo ids.

Usage:
    python scripts/seed_smoke_data.py [--data-root PATH] [--force]
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pyarrow as pa
import pyarrow.parquet as pq
from smoke_common import (
    REPO_ROOT,
    SMOKE_SHARD,
    SMOKE_TEXT_PATH,
    load_smoke_documents,
    sha40,
    smoke_settings_overrides,
)
from smoke_tokenizer import (
    EOD_TOKEN_ID,
    build_vocab,
    vocab_file_bytes,
)

from moe_bench.data import hashing, jsonlio, paths
from moe_bench.data.manifest import (
    SourceFileInfo,
    SourceFilesEntry,
    SourceFilesManifest,
    SourceManifest,
    TokenizerManifest,
    utc_now_iso,
)
from moe_bench.settings import load_settings

CARD_TEXT = """# Smoke data card

Local authored text for CPU smoke runs only. This is NOT FineWeb, NOT a
research corpus, and NOT training evidence. It exists so the bench
pipeline (documents, splits, tokenization, ordering, packing, export,
verification) can run end to end without downloading anything.

Source text: scripts/smoke_text.md (two pages of authored prose about
the requested-vs-admitted feedback study itself).
License: smoke-local (authored for this repository).
"""


def compute_smoke_identities() -> tuple[list[tuple[str, str]], dict[str, int], str, str]:
    """Load the text, build the vocab, and derive both revisions."""
    documents = load_smoke_documents()
    vocab = build_vocab(documents)
    data_revision = sha40(SMOKE_TEXT_PATH.read_bytes())
    tokenizer_revision = sha40(vocab_file_bytes(vocab))
    return documents, vocab, data_revision, tokenizer_revision


def load_smoke_settings(data_revision: str, tokenizer_revision: str):
    """Bench settings with the smoke overrides applied."""
    return load_settings(
        overrides=smoke_settings_overrides(data_revision, tokenizer_revision)
    )


def seed(data_root: Path, *, force: bool = False) -> dict:
    """Build the smoke dataset tree. Returns a summary dict.

    Refuses to overwrite an existing tree unless ``force`` is set, so a
    seeded tree is never silently rebuilt under a running build.
    """
    documents, vocab, data_revision, tokenizer_revision = compute_smoke_identities()
    settings = load_smoke_settings(data_revision, tokenizer_revision)
    dataset = paths.dataset_dir(data_root, settings.data.name)
    if dataset.exists():
        if not force:
            raise FileExistsError(
                f"smoke dataset already exists at {dataset}; "
                "pass --force to rebuild it (this deletes the tree)."
            )
        shutil.rmtree(dataset)

    raw_directory = paths.raw_dir(dataset)
    raw_directory.mkdir(parents=True, exist_ok=True)
    rows = [(doc_id, text, len(text.split())) for doc_id, text in documents]
    shard_path = raw_directory / SMOKE_SHARD
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "id": pa.array([row[0] for row in rows], pa.string()),
            "text": pa.array([row[1] for row in rows], pa.string()),
            "token_count": pa.array([row[2] for row in rows], pa.int64()),
        }
    )
    pq.write_table(table, shard_path)
    info = SourceFileInfo(
        relative_path=SMOKE_SHARD,
        byte_size=shard_path.stat().st_size,
        hub_sha256=hashing.sha256_file(shard_path),
    )

    card_path = paths.dataset_card_path(dataset)
    card_path.parent.mkdir(parents=True, exist_ok=True)
    card_path.write_text(CARD_TEXT, encoding="utf-8")

    source_manifest = SourceManifest(
        protocol_name=settings.protocol.name,
        repo_id=settings.data.repo_id,
        dataset_config=settings.data.dataset_config,
        source_prefix=settings.data.source_prefix,
        split="train",
        revision=data_revision,
        license=settings.data.license,
        card_url=settings.data.card_url,
        card_sha256=hashing.sha256_file(card_path),
        access_date_utc=utc_now_iso(),
        files=(info,),
        tool_versions={"python": "smoke-seeder", "huggingface_hub": "not-used"},
        created_at_utc=utc_now_iso(),
    )
    source_manifest.validate()
    jsonlio.write_json_atomic(
        paths.resolved_source_path(dataset), source_manifest.to_dict()
    )

    entry = SourceFilesEntry(
        relative_path=info.relative_path,
        byte_size=info.byte_size,
        hub_sha256=info.hub_sha256,
        local_sha256=info.hub_sha256,
        status="verified",
    )
    acquisition = SourceFilesManifest(
        protocol_name=settings.protocol.name,
        repo_id=settings.data.repo_id,
        revision=data_revision,
        entries=(entry,),
        verified_byte_total=entry.byte_size,
        completed_at_utc=utc_now_iso(),
        created_at_utc=utc_now_iso(),
    )
    acquisition.validate()
    jsonlio.write_jsonl_atomic(
        paths.source_files_path(dataset),
        [
            {
                "relative_path": entry.relative_path,
                "byte_size": entry.byte_size,
                "hub_sha256": entry.hub_sha256,
                "local_sha256": entry.local_sha256,
                "status": entry.status,
            }
        ],
    )
    jsonlio.write_json_atomic(
        raw_directory / "source_files_manifest.json", acquisition.to_dict()
    )

    tokenizer_directory = paths.tokenizer_dir(dataset, settings.tokenizer.name)
    tokenizer_directory.mkdir(parents=True, exist_ok=True)
    vocab_bytes = vocab_file_bytes(vocab)
    (tokenizer_directory / "vocab.json").write_bytes(vocab_bytes)
    tokenizer_config = (
        "{"
        '"tokenizer_class": "SmokeWordLevel", '
        '"eod_token": "<eod>", "unk_token": "<unk>", '
        '"note": "Offline smoke tokenizer; not a HuggingFace tokenizer."'
        "}\n"
    )
    (tokenizer_directory / "tokenizer_config.json").write_text(
        tokenizer_config, encoding="utf-8"
    )
    files_sha256 = {
        name: hashing.sha256_file(tokenizer_directory / name)
        for name in ("vocab.json", "tokenizer_config.json")
    }
    tokenizer_manifest = TokenizerManifest(
        protocol_name=settings.protocol.name,
        repo_id=settings.tokenizer.repo_id,
        revision=tokenizer_revision,
        files_sha256=files_sha256,
        vocab_size=len(vocab) + 2,
        bos_token_id=None,
        eos_token_id=EOD_TOKEN_ID,
        pad_token_id=None,
        eod_token_id=EOD_TOKEN_ID,
        append_eod=True,
        encode_add_special_tokens=False,
        library="transformers",
        # Schema-required value (see TokenizerManifest.validate). The real
        # encoder is the offline smoke tokenizer; this follows the test
        # suite's own convention (library="transformers",
        # library_version="test-fixture" for its injected FakeTokenizer).
        # The version string, the local/ repo id, and docs/smoke-cpu-run.md
        # all say this is a substitute, not a transformers tokenizer.
        library_version="smoke-wordlevel-substitute (not transformers)",
        tokenizer_dir=tokenizer_directory.relative_to(dataset).as_posix(),
        created_at_utc=utc_now_iso(),
    )
    tokenizer_manifest.validate()
    jsonlio.write_json_atomic(
        paths.tokenizer_manifest_path(dataset, settings.tokenizer.name),
        tokenizer_manifest.to_dict(),
    )

    return {
        "data_root": str(data_root),
        "dataset": str(dataset),
        "documents": len(documents),
        "words": sum(len(text.split()) for _doc_id, text in documents),
        "vocab_size": len(vocab) + 2,
        "data_revision": data_revision,
        "tokenizer_revision": tokenizer_revision,
        "settings": settings,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=REPO_ROOT / "data-smoke",
        help="smoke data root (default: <repo>/data-smoke)",
    )
    parser.add_argument("--force", action="store_true", help="rebuild an existing tree")
    args = parser.parse_args(argv)
    try:
        summary = seed(args.data_root, force=args.force)
    except FileExistsError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"seeded smoke dataset at {summary['dataset']}")
    print(f"  documents: {summary['documents']}, words: {summary['words']}, "
          f"vocab: {summary['vocab_size']}")
    print(f"  data revision: {summary['data_revision']}")
    print(f"  tokenizer revision: {summary['tokenizer_revision']}")
    print("next: python scripts/smoke_cpu_run.py --data-root "
          f"{summary['data_root']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
