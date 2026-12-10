"""Pinned tokenizer acquisition and loading (dataset protocol sections 5/8).

The tokenizer is part of the frozen experiment identity: its repository,
full 40-character revision, file hashes, special-token IDs, and encoding
policy are recorded once and never changed within a data-protocol version.
Files are acquired with ``snapshot_download`` at the pinned revision and
re-verified at every load, so a swapped or truncated tokenizer file fails
closed before any token is produced.

Encoding policy (recorded in the manifest):

* ``encode(text, add_special_tokens=False)`` — the tokenizer injects nothing;
* the end-of-document token (the EOS id) is appended explicitly by the
  pipeline when ``append_eod`` is set;
* no BOS is prepended and no padding is inserted into stored streams.
"""

from __future__ import annotations

import importlib.metadata
import logging
import shutil
from pathlib import Path
from typing import Any, Protocol

from moe_bench.data import hashing, jsonlio, paths
from moe_bench.data.errors import TokenizerError
from moe_bench.data.manifest import TokenizerManifest, utc_now_iso
from moe_bench.settings import Settings, is_full_commit_sha

logger = logging.getLogger(__name__)

_HUB_CACHE_PREFIX = ".cache/"


class BenchTokenizer(Protocol):
    """Minimal tokenizer surface the pipeline consumes (tests use fakes)."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]: ...


def _transformers_version() -> str:
    try:
        return importlib.metadata.version("transformers")
    except importlib.metadata.PackageNotFoundError as exc:
        raise TokenizerError(
            "transformers is required to load the pinned tokenizer."
        ) from exc


def _audit_tokenizer_dir(tokenizer_dir: Path, allowed_files: set[str]) -> None:
    foreign: list[str] = []
    for local_path in tokenizer_dir.rglob("*"):
        if not local_path.is_file():
            continue
        relative = local_path.relative_to(tokenizer_dir).as_posix()
        if relative.startswith(_HUB_CACHE_PREFIX):
            continue
        if relative not in allowed_files:
            foreign.append(relative)
    if foreign:
        raise TokenizerError(
            f"foreign files present in the tokenizer directory {tokenizer_dir}: "
            f"{sorted(foreign)}; remove them before acquiring."
        )


def acquire_tokenizer(
    settings: Settings, dataset: Path, *, revision_override: str | None = None
) -> TokenizerManifest:
    """Acquire the pinned tokenizer files and write the tokenizer manifest.

    The manifest is immutable once written: acquiring a different revision is
    a new data-protocol version, not an overwrite.
    """
    from huggingface_hub import HfApi, snapshot_download

    manifest_path = paths.tokenizer_manifest_path(dataset, settings.tokenizer.name)
    if manifest_path.exists():
        raise TokenizerError(
            f"tokenizer manifest already exists at {manifest_path}; it is immutable. "
            "A different tokenizer revision is a new data-protocol version."
        )

    requested = revision_override or settings.tokenizer.revision
    api = HfApi()
    try:
        info = api.model_info(settings.tokenizer.repo_id, revision=requested)
    except Exception as exc:
        raise TokenizerError(
            f"failed to resolve tokenizer {settings.tokenizer.repo_id!r} at "
            f"revision {requested!r}: {exc}"
        ) from exc
    revision = getattr(info, "sha", None)
    if not isinstance(revision, str) or not is_full_commit_sha(revision):
        raise TokenizerError(f"Hub returned a non-commit revision identifier: {revision!r}.")
    if settings.tokenizer.revision is not None and revision != settings.tokenizer.revision:
        raise TokenizerError(
            f"Hub resolved tokenizer revision {revision} but the config pins "
            f"{settings.tokenizer.revision}."
        )

    tokenizer_directory = paths.tokenizer_dir(dataset, settings.tokenizer.name)
    tokenizer_directory.mkdir(parents=True, exist_ok=True)
    declared_files = list(settings.tokenizer.files)
    try:
        snapshot_download(
            repo_id=settings.tokenizer.repo_id,
            repo_type="model",
            revision=revision,
            allow_patterns=declared_files,
            local_dir=str(tokenizer_directory),
        )
    except Exception as exc:
        raise TokenizerError(f"tokenizer snapshot_download failed: {exc}") from exc

    files_sha256: dict[str, str] = {}
    for name in declared_files:
        local_path = tokenizer_directory / name
        if not local_path.is_file():
            raise TokenizerError(
                f"declared tokenizer file {name!r} was not acquired from "
                f"{settings.tokenizer.repo_id}@{revision}."
            )
        files_sha256[name] = hashing.sha256_file(local_path)
    _audit_tokenizer_dir(tokenizer_directory, set(declared_files))

    tokenizer = _load_transformers_tokenizer(tokenizer_directory)
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    if eos_token_id is None:
        # Some pinned tokenizer configs do not declare eos_token_id even
        # though the EOS token is in the vocabulary. GPT-2's
        # tokenizer_config.json is just {"model_max_length": 1024}; its
        # tokenizer.json still defines <|endoftext|> (id 50256). Resolve it
        # from the vocab using the EOS string declared in the tokenizer
        # config (or the loaded tokenizer's own eos_token), so the pinned
        # files are left untouched.
        for candidate in (
            getattr(tokenizer, "eos_token", None),
            settings.tokenizer.eos_token,
        ):
            if isinstance(candidate, str) and candidate:
                resolved = tokenizer.convert_tokens_to_ids(candidate)
                if isinstance(resolved, int):
                    eos_token_id = resolved
                    break
    if eos_token_id is None:
        raise TokenizerError(
            "the pinned tokenizer exposes no eos_token_id; the EOD policy "
            "requires one."
        )
    vocab_size = len(tokenizer)

    manifest = TokenizerManifest(
        protocol_name=settings.protocol.name,
        repo_id=settings.tokenizer.repo_id,
        revision=revision,
        files_sha256=files_sha256,
        vocab_size=int(vocab_size),
        bos_token_id=(
            int(tokenizer.bos_token_id)
            if getattr(tokenizer, "bos_token_id", None) is not None
            else None
        ),
        eos_token_id=int(eos_token_id),
        pad_token_id=(
            int(tokenizer.pad_token_id)
            if getattr(tokenizer, "pad_token_id", None) is not None
            else None
        ),
        eod_token_id=int(eos_token_id),
        append_eod=True,
        encode_add_special_tokens=False,
        library="transformers",
        library_version=_transformers_version(),
        tokenizer_dir=paths.tokenizer_dir(dataset, settings.tokenizer.name)
        .relative_to(dataset)
        .as_posix(),
        created_at_utc=utc_now_iso(),
    )
    manifest.validate()
    jsonlio.write_json_atomic(manifest_path, manifest.to_dict())
    logger.info(
        "acquired tokenizer %s@%s (%d files, vocab %d)",
        settings.tokenizer.repo_id,
        revision,
        len(files_sha256),
        vocab_size,
    )
    return manifest


def _load_transformers_tokenizer(tokenizer_directory: Path) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        str(tokenizer_directory), local_files_only=True, use_fast=True
    )


def load_pinned_tokenizer(
    settings: Settings, dataset: Path
) -> tuple[BenchTokenizer, TokenizerManifest]:
    """Load the pinned tokenizer, re-verifying every file hash first."""
    manifest_path = paths.tokenizer_manifest_path(dataset, settings.tokenizer.name)
    if not manifest_path.exists():
        raise TokenizerError(
            f"no tokenizer manifest at {manifest_path}; run "
            "`moe-bench data acquire-tokenizer` first."
        )
    manifest = TokenizerManifest.from_dict(jsonlio.read_json(manifest_path))
    manifest.validate()
    tokenizer_directory = dataset / manifest.tokenizer_dir
    for name, digest in manifest.files_sha256.items():
        hashing.assert_file_sha256(tokenizer_directory / name, digest, f"tokenizer file {name}")
    tokenizer = _load_transformers_tokenizer(tokenizer_directory)
    return tokenizer, manifest


def encode_document(
    tokenizer: BenchTokenizer, text: str, *, append_eod: bool, eod_token_id: int
) -> list[int]:
    """Encode one canonical document with the recorded EOD policy."""
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    if not isinstance(token_ids, list) or not all(
        isinstance(value, int) and not isinstance(value, bool) for value in token_ids
    ):
        raise TokenizerError("tokenizer.encode returned a non-list-of-int result.")
    if append_eod:
        token_ids = [*token_ids, eod_token_id]
    for value in token_ids:
        if value < 0:
            raise TokenizerError(f"tokenizer produced a negative token id: {value}.")
    return token_ids


def tokenizer_manifest_file_sha256(settings: Settings, dataset: Path) -> str:
    """SHA-256 of the tokenizer manifest file itself (identity binding)."""
    manifest_path = paths.tokenizer_manifest_path(dataset, settings.tokenizer.name)
    if not manifest_path.exists():
        raise TokenizerError(
            f"no tokenizer manifest at {manifest_path}; run "
            "`moe-bench data acquire-tokenizer` first."
        )
    return hashing.sha256_file(manifest_path)


def remove_tokenizer_directory(settings: Settings, dataset: Path) -> None:
    """Operator escape hatch: remove an un-frozen tokenizer directory.

    Only usable before any build references the manifest; the CLI exposes it
    because the manifest itself refuses to be overwritten.
    """
    tokenizer_directory = paths.tokenizer_dir(dataset, settings.tokenizer.name)
    manifest_path = paths.tokenizer_manifest_path(dataset, settings.tokenizer.name)
    if not tokenizer_directory.exists() and not manifest_path.exists():
        raise TokenizerError(f"no tokenizer directory at {tokenizer_directory}.")
    shutil.rmtree(tokenizer_directory)
    logger.info("removed tokenizer directory %s", tokenizer_directory)
