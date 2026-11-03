"""Single source of truth for the bench data root and on-disk layout.

Resolution order: explicit ``--data-root`` argument, then the
``MOE_BENCH_DATA_DIR`` environment variable, then ``./data`` relative to the
current working directory. Everything the data build writes lives under the
resolved root; the module never creates directories itself (stages do), so
importing it has no side effects.

Layout grammar (relative to the data root)::

    <root>/<dataset>/source/resolved_source.json     # Gate 0 identity
    <root>/<dataset>/source/dataset_card.md          # card snapshot at revision
    <root>/<dataset>/raw/<shards>.parquet            # acquired shards
    <root>/<dataset>/raw/source_files.jsonl          # acquisition verification
    <root>/<dataset>/tokenizer/<name>/               # pinned tokenizer files
    <root>/<dataset>/tokenizer/<name>/tokenizer_manifest.json
    <root>/<dataset>/builds/<build_id>/              # one immutable data build

All manifest/payload names inside a build directory are defined here so the
checks and analysis layers can never drift from the writer.
"""

from __future__ import annotations

import os
from pathlib import Path

ENV_VAR = "MOE_BENCH_DATA_DIR"
DEFAULT_DIR_NAME = "data"

SOURCE_DIR_NAME = "source"
RAW_DIR_NAME = "raw"
TOKENIZER_DIR_NAME = "tokenizer"
BUILDS_DIR_NAME = "builds"

RESOLVED_SOURCE_FILENAME = "resolved_source.json"
DATASET_CARD_FILENAME = "dataset_card.md"
SOURCE_FILES_FILENAME = "source_files.jsonl"
TOKENIZER_MANIFEST_FILENAME = "tokenizer_manifest.json"

DOCUMENTS_FILENAME = "documents.jsonl"
DISCARDED_DUPLICATES_FILENAME = "discarded_duplicates.jsonl"
SPLIT_ASSIGNMENT_FILENAME = "split_assignment.jsonl"
TOKENS_FILENAME = "tokens.bin"
TOKENS_INDEX_FILENAME = "tokens_index.jsonl"

BUILD_IDENTITY_FILENAME = "build_identity.json"

SPLITS_STAGE = "splits"
DOCUMENTS_STAGE = "documents"
TOKENIZE_STAGE = "tokens"


def resolve_data_root(cli_value: str | None = None) -> Path:
    """Resolve the data root: CLI flag > environment variable > ./data."""
    if cli_value:
        return Path(cli_value).resolve()
    env_value = os.environ.get(ENV_VAR)
    if env_value:
        return Path(env_value).resolve()
    return (Path.cwd() / DEFAULT_DIR_NAME).resolve()


def dataset_dir(root: Path, dataset_name: str) -> Path:
    return root / dataset_name


def source_dir(dataset: Path) -> Path:
    return dataset / SOURCE_DIR_NAME


def resolved_source_path(dataset: Path) -> Path:
    return source_dir(dataset) / RESOLVED_SOURCE_FILENAME


def dataset_card_path(dataset: Path) -> Path:
    return source_dir(dataset) / DATASET_CARD_FILENAME


def raw_dir(dataset: Path) -> Path:
    return dataset / RAW_DIR_NAME


def source_files_path(dataset: Path) -> Path:
    return raw_dir(dataset) / SOURCE_FILES_FILENAME


def tokenizer_dir(dataset: Path, tokenizer_name: str) -> Path:
    return dataset / TOKENIZER_DIR_NAME / tokenizer_name


def tokenizer_manifest_path(dataset: Path, tokenizer_name: str) -> Path:
    return tokenizer_dir(dataset, tokenizer_name) / TOKENIZER_MANIFEST_FILENAME


def builds_dir(dataset: Path) -> Path:
    return dataset / BUILDS_DIR_NAME


def build_dir(dataset: Path, build_id: str) -> Path:
    return builds_dir(dataset) / build_id


def build_identity_path(build: Path) -> Path:
    return build / BUILD_IDENTITY_FILENAME


def stage_pending_path(build: Path, stage: str) -> Path:
    """Transient marker written at stage start, removed on success.

    A surviving marker means the previous attempt crashed mid-stage; stages
    refuse to run in that state (the build directory must be removed and the
    build rerun) so partial artifacts are never extended in place.
    """
    return build / f"{stage}.pending"


def stage_manifest_path(build: Path, stage: str) -> Path:
    return build / f"{stage}_manifest.json"


def order_stage_name(seed: int) -> str:
    return f"order_seed{seed}"


def order_filename(seed: int) -> str:
    return f"order_seed{seed}.jsonl"


def pack_stage_name(seed: int) -> str:
    return f"pack_seed{seed}"


def packed_filename(seed: int) -> str:
    return f"packed_seed{seed}.bin"
