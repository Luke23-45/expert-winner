"""Smoke source builder: pages -> FineWeb-shaped dataset tree.

Reads the committed pages under ``smoke_data/pages/`` and writes the
dataset tree the shared pipeline stages expect: one parquet shard,
the Gate 0 source manifest, the acquisition record, and (via
:mod:`moe_bench.data.smoke.tokenizer`) the tokenizer directory.

Pinning rule (plan section 4.1): the dataset revision is SHA-256 of
the pages tree (sorted file names + bytes), first 40 hex chars,
pinned in ``config/data/smoke.yaml``. The builder verifies the
computed hash against the pinned settings revision and fails closed
on any mismatch; only ``repin_configs`` changes the pin, and it
never builds.
"""

from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.parquet as pq

from moe_bench.data import hashing, jsonlio, paths
from moe_bench.data.errors import DataProtocolError
from moe_bench.data.manifest import (
    SourceFileInfo,
    SourceFilesEntry,
    SourceFilesManifest,
    SourceManifest,
    utc_now_iso,
)
from moe_bench.data.smoke import tokenizer as smoke_tokenizer

if TYPE_CHECKING:
    from moe_bench.settings import Settings

# The build-time split invariant (plan section 3.3): below this many
# documents, an 80/10/10 hash split cannot be trusted to populate all
# three splits, and bench launch requires all three prefixes.
MIN_DOCUMENTS = 40

_DATA_CONFIG_REL = Path("data") / "smoke.yaml"
_TOKENIZER_CONFIG_REL = Path("tokenizer") / "smoke-wordlevel.yaml"


def package_config_dir() -> Path:
    """The moe_bench config directory (this file lives in data/smoke/)."""
    return Path(__file__).resolve().parents[2] / "config"


def find_pages_dir(explicit: Path | None = None) -> Path:
    """Resolve the smoke pages directory.

    Explicit ``--pages-dir`` wins, then ``MOE_BENCH_SMOKE_PAGES``, then
    walking up from this file looking for ``smoke_data/pages`` (the
    committed source). Fails closed with a message, never a guess.
    """
    if explicit is not None:
        candidate = Path(explicit)
        if not candidate.is_dir():
            raise DataProtocolError(f"smoke pages directory not found: {candidate}")
        return candidate
    env_value = os.environ.get("MOE_BENCH_SMOKE_PAGES")
    if env_value:
        candidate = Path(env_value)
        if not candidate.is_dir():
            raise DataProtocolError(
                f"MOE_BENCH_SMOKE_PAGES points nowhere: {candidate}"
            )
        return candidate
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "smoke_data" / "pages"
        if candidate.is_dir():
            return candidate
    raise DataProtocolError(
        "smoke pages directory not found: expected smoke_data/pages under "
        "the repository root (or pass --pages-dir / MOE_BENCH_SMOKE_PAGES)."
    )


def load_pages(pages_dir: Path) -> list[tuple[str, str]]:
    """Split page files into documents.

    Files are read in sorted filename order. Each file starts with a
    Markdown title block (every line starting with ``#``), which is
    skipped; every blank-line-separated paragraph after it is one
    document with id ``<page-stem>-<para:02d>``. Wrapped lines inside
    a paragraph are joined with single spaces.
    """
    documents: list[tuple[str, str]] = []
    page_files = sorted(
        (path for path in pages_dir.iterdir() if path.is_file()),
        key=lambda path: path.name,
    )
    for page_file in page_files:
        raw = page_file.read_text(encoding="utf-8")
        blocks: list[str] = []
        current: list[str] = []
        for line in raw.splitlines():
            if line.strip() == "":
                if current:
                    blocks.append("\n".join(current))
                    current = []
            else:
                current.append(line)
        if current:
            blocks.append("\n".join(current))
        paragraph_index = 0
        for block in blocks:
            lines = [ln for ln in block.splitlines() if ln.strip()]
            if lines and all(ln.lstrip().startswith("#") for ln in lines):
                continue  # title block, not a document
            text = " ".join(ln.strip() for ln in lines)
            if text:
                paragraph_index += 1
                documents.append((f"{page_file.stem}-{paragraph_index:02d}", text))
    return documents


def pages_tree_hash(pages_dir: Path) -> str:
    """First 40 hex chars of SHA-256 over the sorted pages tree.

    The digest covers each file's relative posix name, a NUL, its
    bytes, and a NUL, in sorted-name order — so a rename, an edit,
    an addition, or a deletion all change the pin.
    """
    digest = hashlib.sha256()
    files = sorted(
        (path for path in pages_dir.rglob("*") if path.is_file()),
        key=lambda path: path.relative_to(pages_dir).as_posix(),
    )
    for path in files:
        digest.update(path.relative_to(pages_dir).as_posix().encode("utf-8"))
        digest.update(b"\x00")
        digest.update(path.read_bytes())
        digest.update(b"\x00")
    return digest.hexdigest()[:40]


def _assert_documents(documents: list[tuple[str, str]]) -> None:
    """Authoring-error checks: duplicates, empties, and the doc floor."""
    if not documents:
        raise DataProtocolError("smoke pages contain no documents.")
    if len(documents) < MIN_DOCUMENTS:
        raise DataProtocolError(
            f"smoke corpus has {len(documents)} documents; need at least "
            f"{MIN_DOCUMENTS} so the 80/10/10 split populates every split "
            "(bench launch requires all three prefixes). Add pages."
        )
    seen: dict[str, str] = {}
    for doc_id, text in documents:
        digest = hashing.sha256_bytes(hashing.canonical_bytes(text))
        owner = seen.get(digest)
        if owner is not None:
            raise DataProtocolError(
                f"smoke documents {owner} and {doc_id} have identical "
                "canonical text; authored pages must be unique (the "
                "pipeline would silently dedup one)."
            )
        seen[digest] = doc_id


def build_source(
    settings: Settings, dataset: Path, pages_dir: Path, *, force: bool = False
) -> list[tuple[str, str]]:
    """Write the smoke source + acquisition tree (fail-closed).

    Verifies the pages-tree hash against the pinned settings revision
    first; refuses to overwrite an existing dataset tree unless
    ``force`` is set (which deletes the tree, never patches it).
    Returns the loaded documents.
    """
    revision = settings.data.revision
    if revision is None:
        raise DataProtocolError(
            "smoke data revision is not pinned; run "
            "`moe-bench data seed-smoke --repin` first."
        )
    computed = pages_tree_hash(pages_dir)
    if computed != revision:
        raise DataProtocolError(
            f"smoke pages-tree hash mismatch: pages imply {computed}, but "
            f"the config pins {revision}; run "
            "`moe-bench data seed-smoke --repin` to re-pin (reviewed change)."
        )
    documents = load_pages(pages_dir)
    _assert_documents(documents)
    if dataset.exists() and not force:
        raise DataProtocolError(
            f"smoke dataset already exists at {dataset}; pass --force to "
            "rebuild it (this deletes the tree)."
        )
    if dataset.exists():
        shutil.rmtree(dataset)

    raw_directory = paths.raw_dir(dataset)
    raw_directory.mkdir(parents=True, exist_ok=True)
    rows = [(doc_id, text, len(text.split())) for doc_id, text in documents]
    shard_rel = settings.data.source_prefix + "000_00000.parquet"
    shard_path = raw_directory / shard_rel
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
        relative_path=shard_rel,
        byte_size=shard_path.stat().st_size,
        hub_sha256=hashing.sha256_file(shard_path),
    )

    card_source = pages_dir.parent / "README.md"
    if not card_source.is_file():
        raise DataProtocolError(
            f"smoke data card not found at {card_source}; it is snapshotted "
            "as dataset provenance."
        )
    card_path = paths.dataset_card_path(dataset)
    card_path.parent.mkdir(parents=True, exist_ok=True)
    card_path.write_text(card_source.read_text(encoding="utf-8"), encoding="utf-8")

    source_manifest = SourceManifest(
        protocol_name=settings.protocol.name,
        repo_id=settings.data.repo_id,
        dataset_config=settings.data.dataset_config,
        source_prefix=settings.data.source_prefix,
        split="train",
        revision=revision,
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
        revision=revision,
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
    return documents


def seed_dataset(
    settings: Settings, dataset: Path, pages_dir: Path, *, force: bool = False
) -> dict:
    """Build the full smoke dataset tree: source + tokenizer.

    The source build runs first (it owns the dataset-exists/force
    decision); the tokenizer build then copies the committed
    canonical files (``smoke_data/tokenizer/``) into the same tree
    and verifies them. Returns a summary dict.
    """
    documents = build_source(settings, dataset, pages_dir, force=force)
    manifest = smoke_tokenizer.build_tokenizer(
        settings,
        dataset,
        documents,
        force=force,
        canonical_dir=smoke_tokenizer.canonical_tokenizer_dir(pages_dir),
    )
    vocab = smoke_tokenizer.build_vocab(documents)
    return {
        "dataset": str(dataset),
        "documents": len(documents),
        "words": sum(len(text.split()) for _doc_id, text in documents),
        "vocab_size": len(vocab) + 2,
        "data_revision": settings.data.revision,
        "tokenizer_revision": manifest.revision,
    }


def _repin_config_file(path: Path, new_revision: str) -> tuple[str, str]:
    """Rewrite the single `revision:` line of a config file.

    Returns (old, new). Asserts exactly one revision line so a
    malformed file fails instead of being half-edited.
    """
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    matches = [i for i, line in enumerate(lines) if line.startswith("revision:")]
    if len(matches) != 1:
        raise DataProtocolError(
            f"expected exactly one 'revision:' line in {path}, found {len(matches)}."
        )
    old = lines[matches[0]].split(":", 1)[1].strip()
    lines[matches[0]] = f"revision: {new_revision}\n"
    path.write_text("".join(lines), encoding="utf-8")
    return old, new_revision


def repin_configs(pages_dir: Path) -> dict:
    """Re-pin the smoke revisions from the current pages (no build).

    Regenerates the committed canonical tokenizer files from the
    pages vocab (this is the step that needs the ``tokenizers``
    library), computes the pages-tree hash and the tokenizer.json
    hash, rewrites the two `revision:` lines in the config groups,
    and returns old/new values plus the files written. This is a
    reviewed change: the caller commits the pages, the canonical
    tokenizer files, and the yaml edits together. It never touches
    a dataset tree.
    """
    documents = load_pages(pages_dir)
    _assert_documents(documents)
    vocab = smoke_tokenizer.build_vocab(documents)
    canonical_dir = smoke_tokenizer.canonical_tokenizer_dir(pages_dir)
    file_hashes = smoke_tokenizer.generate_tokenizer_files(vocab, canonical_dir)
    data_revision = pages_tree_hash(pages_dir)
    tokenizer_revision = file_hashes["tokenizer.json"][:40]
    config_dir = package_config_dir()
    data_old, data_new = _repin_config_file(
        config_dir / _DATA_CONFIG_REL, data_revision
    )
    tok_old, tok_new = _repin_config_file(
        config_dir / _TOKENIZER_CONFIG_REL, tokenizer_revision
    )
    return {
        "data": {"old": data_old, "new": data_new},
        "tokenizer": {"old": tok_old, "new": tok_new},
        "documents": len(documents),
        "tokenizer_files": sorted(canonical_dir.as_posix() + "/" + name for name in file_hashes),
    }


# Re-exported for callers that only need the pin values (e.g. tests).
__all__ = [
    "MIN_DOCUMENTS",
    "build_source",
    "find_pages_dir",
    "load_pages",
    "pages_tree_hash",
    "repin_configs",
    "seed_dataset",
]
