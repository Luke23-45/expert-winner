"""Shared fixtures for the moe-bench offline test suite.

The suite is deterministic and network-free: the Hub-facing stages are
exercised by constructing their artifacts directly (resolving, acquiring,
and tokenizer acquisition are thin wrappers around Hub calls that the unit
tests stub by writing equivalent manifests), and tokenization uses a fake
tokenizer injected through the stage API.
"""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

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

FAKE_COMMIT = "a" * 40
FAKE_TOKENIZER_COMMIT = "b" * 40

EOD_TOKEN_ID = 2
VOCAB_SIZE = 32


class FakeTokenizer:
    """Deterministic stand-in for the pinned tokenizer: one id per character."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        assert add_special_tokens is False
        return [3 + (ord(ch) % (VOCAB_SIZE - 3)) for ch in text]


@pytest.fixture(scope="session")
def settings():
    return load_settings(
        overrides=[
            f"data.revision={FAKE_COMMIT}",
            f"tokenizer.revision={FAKE_TOKENIZER_COMMIT}",
            "data.sequence_length=8",
            "build.flush_documents=2",
            "build.flush_rows=4",
        ]
    )


# Shard 1 exercises: empty text skip, fallback ID, duplicate with smaller id,
# NFC-equivalent duplicate composed on shard 2.
_SHARD_ROWS = {
    "sample/10BT/000_00000.parquet": [
        ("id-1", "hello world", 11),
        ("id-2", "duplicate content", 17),
        ("id-3", "", 0),
        ("", "fallback document", 17),
        ("nfc-decomposed", "e\u0301clair", 6),
    ],
    "sample/10BT/000_00001.parquet": [
        ("id-4", "another document here", 21),
        ("aaa-id-2", "duplicate content", 17),
        ("id-5", "the quick brown fox jumps", 25),
        ("nfc-composed", "\xe9clair", 6),
        ("id-6", "final document with more text", 29),
    ],
}

_CARD_TEXT = """---
license: odc-by
---
# FineWeb (test fixture card)
"""


def _write_parquet(path: Path, rows: list[tuple[str, str, int]]) -> None:
    table = pa.table(
        {
            "id": pa.array([row[0] for row in rows], pa.string()),
            "text": pa.array([row[1] for row in rows], pa.string()),
            "token_count": pa.array([row[2] for row in rows], pa.int64()),
        }
    )
    pq.write_table(table, path)


def build_fake_dataset(
    root: Path, settings, extra_rows: dict[str, list[tuple[str, str, int]]] | None = None
) -> Path:
    """Construct source, acquisition, and tokenizer artifacts without network.

    ``extra_rows`` appends additional (id, text, token_count) rows per shard
    for tests that need a guaranteed-large train supply.
    """
    dataset = paths.dataset_dir(root, settings.data.name)
    raw_directory = paths.raw_dir(dataset)
    raw_directory.mkdir(parents=True, exist_ok=True)

    shard_rows = {name: list(rows) for name, rows in _SHARD_ROWS.items()}
    for name, rows in (extra_rows or {}).items():
        shard_rows.setdefault(name, []).extend(rows)

    file_infos: list[SourceFileInfo] = []
    for shard_name, rows in sorted(shard_rows.items()):
        shard_path = raw_directory / shard_name
        shard_path.parent.mkdir(parents=True, exist_ok=True)
        _write_parquet(shard_path, rows)
        file_infos.append(
            SourceFileInfo(
                relative_path=shard_name,
                byte_size=shard_path.stat().st_size,
                hub_sha256=hashing.sha256_file(shard_path),
            )
        )

    card_path = paths.dataset_card_path(dataset)
    card_path.parent.mkdir(parents=True, exist_ok=True)
    card_path.write_text(_CARD_TEXT, encoding="utf-8")

    source_manifest = SourceManifest(
        protocol_name=settings.protocol.name,
        repo_id=settings.data.repo_id,
        dataset_config=settings.data.dataset_config,
        source_prefix=settings.data.source_prefix,
        split="train",
        revision=FAKE_COMMIT,
        license=settings.data.license,
        card_url=settings.data.card_url,
        card_sha256=hashing.sha256_file(card_path),
        access_date_utc=utc_now_iso(),
        files=tuple(file_infos),
        tool_versions={"python": "test", "huggingface_hub": "test"},
        created_at_utc=utc_now_iso(),
    )
    source_manifest.validate()
    jsonlio.write_json_atomic(paths.resolved_source_path(dataset), source_manifest.to_dict())

    entries = tuple(
        SourceFilesEntry(
            relative_path=info.relative_path,
            byte_size=info.byte_size,
            hub_sha256=info.hub_sha256,
            local_sha256=info.hub_sha256,
            status="verified",
        )
        for info in file_infos
    )
    acquisition = SourceFilesManifest(
        protocol_name=settings.protocol.name,
        repo_id=settings.data.repo_id,
        revision=FAKE_COMMIT,
        entries=entries,
        verified_byte_total=sum(entry.byte_size for entry in entries),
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
            for entry in entries
        ],
    )
    jsonlio.write_json_atomic(
        raw_directory / "source_files_manifest.json", acquisition.to_dict()
    )

    tokenizer_directory = paths.tokenizer_dir(dataset, settings.tokenizer.name)
    tokenizer_directory.mkdir(parents=True, exist_ok=True)
    files_sha256: dict[str, str] = {}
    for file_name in settings.tokenizer.files:
        (tokenizer_directory / file_name).write_text('{"fixture": true}\n', encoding="utf-8")
        files_sha256[file_name] = hashing.sha256_file(tokenizer_directory / file_name)
    tokenizer_manifest = TokenizerManifest(
        protocol_name=settings.protocol.name,
        repo_id=settings.tokenizer.repo_id,
        revision=FAKE_TOKENIZER_COMMIT,
        files_sha256=files_sha256,
        vocab_size=VOCAB_SIZE,
        bos_token_id=None,
        eos_token_id=EOD_TOKEN_ID,
        pad_token_id=None,
        eod_token_id=EOD_TOKEN_ID,
        append_eod=True,
        encode_add_special_tokens=False,
        library="transformers",
        library_version="test-fixture",
        tokenizer_dir=tokenizer_directory.relative_to(dataset).as_posix(),
        created_at_utc=utc_now_iso(),
    )
    tokenizer_manifest.validate()
    jsonlio.write_json_atomic(
        paths.tokenizer_manifest_path(dataset, settings.tokenizer.name),
        tokenizer_manifest.to_dict(),
    )
    return dataset


def expected_split(document_id: str, settings) -> str:
    """Independent reimplementation of the split rule (integer arithmetic)."""
    digest = hashing.split_digest(
        settings.data.salts.split, FAKE_COMMIT, document_id
    )
    u = int.from_bytes(digest[:8], "big")
    if 50 * u < 49 * (1 << 64):
        return "train"
    if 100 * u < 99 * (1 << 64):
        return "validation"
    return "test"
