"""Offline word-level tokenizer for the smoke datamodule (Phase 1).

This is NOT a production tokenizer and NOT GPT-2. It exists so the
pipeline can tokenize, pack, and export on a machine with no network
and no HuggingFace packages, using only the bench's own code. Its
vocabulary is built from the smoke pages themselves, so every smoke
document tokenizes without unknowns; anything else maps to ``<unk>``
rather than silently becoming end-of-document.

Tokenization rule (deterministic, no state): words are maximal runs of
``[A-Za-z0-9]``; every other non-space character is its own token.
Reserved ids: 0 = ``<eod>`` (also EOS, matching the bench's eod==eos
convention), 1 = ``<unk>``. Word ids start at 2 in first-seen order.

Phase 2 replaces this encoder with a generated HuggingFace WordLevel
tokenizer.json whose token stream must equal this one id for id (see
the plan, section 5.2). Until then, the tokenizer manifest records
``library="transformers"`` only because ``TokenizerManifest.validate``
requires it; the version string names the substitute, exactly as the
test suite does for its injected fake tokenizer.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING

from moe_bench.data import hashing, jsonlio, paths
from moe_bench.data.errors import DataProtocolError
from moe_bench.data.manifest import TokenizerManifest, utc_now_iso

if TYPE_CHECKING:
    from moe_bench.settings import Settings

EOD_TOKEN_ID = 0
UNK_TOKEN_ID = 1

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]")

TOKENIZER_CONFIG_TEXT = (
    "{"
    '"tokenizer_class": "SmokeWordLevel", '
    '"eod_token": "<eod>", "unk_token": "<unk>", '
    '"note": "Offline smoke tokenizer (Phase 1); not a HuggingFace tokenizer. '
    'Phase 2 replaces it with a generated tokenizer.json."'
    "}\n"
)


def tokenize_text(text: str) -> list[str]:
    """Split text into word/punctuation tokens, in order."""
    return _TOKEN_RE.findall(text)


def build_vocab(documents: list[tuple[str, str]]) -> dict[str, int]:
    """First-seen word vocabulary over the documents."""
    vocab: dict[str, int] = {}
    for _doc_id, text in documents:
        for token in tokenize_text(text):
            if token not in vocab:
                vocab[token] = len(vocab) + 2  # ids 0, 1 are reserved
    return vocab


def vocab_file_bytes(vocab: dict[str, int]) -> bytes:
    """Deterministic vocab.json bytes (sorted keys, so the hash is stable)."""
    payload = {
        "eod_token_id": EOD_TOKEN_ID,
        "unk_token_id": UNK_TOKEN_ID,
        "vocab": vocab,
    }
    return (json.dumps(payload, sort_keys=True, indent=2) + "\n").encode("utf-8")


def vocab_sha40(vocab: dict[str, int]) -> str:
    """First 40 hex chars of SHA-256(vocab.json): the tokenizer pin."""
    return hashing.sha256_bytes(vocab_file_bytes(vocab))[:40]


def load_vocab_file(path: Path) -> dict[str, int]:
    """Load a vocab.json written by :func:`vocab_file_bytes`."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {str(word): int(idx) for word, idx in payload["vocab"].items()}


class SmokeTokenizer:
    """Minimal tokenizer surface the bench pipeline consumes.

    Implements the same ``encode(text, add_special_tokens=False)`` call
    the pipeline uses; see ``moe_bench.data.tokenizer.BenchTokenizer``.
    """

    def __init__(self, vocab: dict[str, int]):
        self.vocab = dict(vocab)
        self.vocab_size = len(vocab) + 2

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if add_special_tokens:
            raise ValueError("SmokeTokenizer never injects special tokens.")
        return [self.vocab.get(token, UNK_TOKEN_ID) for token in tokenize_text(text)]


def build_tokenizer(
    settings: Settings, dataset: Path, documents: list[tuple[str, str]], *, force: bool = False
) -> TokenizerManifest:
    """Write the smoke tokenizer directory + manifest (fail-closed).

    Verifies the computed vocab hash against the pinned
    ``settings.tokenizer.revision``; a mismatch means the pages changed
    without a re-pin. Refuses to overwrite an existing tokenizer tree
    unless ``force`` is set.
    """
    vocab = build_vocab(documents)
    revision = vocab_sha40(vocab)
    if settings.tokenizer.revision is None:
        raise DataProtocolError(
            "smoke tokenizer revision is not pinned; run "
            "`moe-bench data seed-smoke --repin` first."
        )
    if revision != settings.tokenizer.revision:
        raise DataProtocolError(
            f"smoke tokenizer revision mismatch: pages imply {revision}, "
            f"but the config pins {settings.tokenizer.revision}; run "
            "`moe-bench data seed-smoke --repin` to re-pin (reviewed change)."
        )
    tokenizer_directory = paths.tokenizer_dir(dataset, settings.tokenizer.name)
    manifest_path = paths.tokenizer_manifest_path(dataset, settings.tokenizer.name)
    if (tokenizer_directory.exists() or manifest_path.exists()) and not force:
        raise DataProtocolError(
            f"smoke tokenizer already exists at {tokenizer_directory}; "
            "pass --force to rebuild it (this deletes the tree)."
        )
    if tokenizer_directory.exists():
        import shutil

        shutil.rmtree(tokenizer_directory)
    tokenizer_directory.mkdir(parents=True, exist_ok=True)
    (tokenizer_directory / "vocab.json").write_bytes(vocab_file_bytes(vocab))
    (tokenizer_directory / "tokenizer_config.json").write_text(
        TOKENIZER_CONFIG_TEXT, encoding="utf-8"
    )
    files_sha256 = {
        name: hashing.sha256_file(tokenizer_directory / name)
        for name in ("vocab.json", "tokenizer_config.json")
    }
    manifest = TokenizerManifest(
        protocol_name=settings.protocol.name,
        repo_id=settings.tokenizer.repo_id,
        revision=revision,
        files_sha256=files_sha256,
        vocab_size=len(vocab) + 2,
        bos_token_id=None,
        eos_token_id=EOD_TOKEN_ID,
        pad_token_id=None,
        eod_token_id=EOD_TOKEN_ID,
        append_eod=True,
        encode_add_special_tokens=False,
        library="transformers",
        # Schema-required value; the real encoder is this module's
        # word-level tokenizer (Phase 1 interim — see module docstring).
        library_version="smoke-wordlevel-substitute (not transformers)",
        tokenizer_dir=tokenizer_directory.relative_to(dataset).as_posix(),
        created_at_utc=utc_now_iso(),
    )
    manifest.validate()
    jsonlio.write_json_atomic(manifest_path, manifest.to_dict())
    return manifest
