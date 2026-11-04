"""Offline word-level tokenizer for the CPU smoke path.

This is NOT a production tokenizer and NOT GPT-2. It exists so the
pipeline can tokenize, pack, and export on a machine with no network
and no HuggingFace packages, using only the standard library plus the
bench's own code. Its vocabulary is built from the smoke text itself,
so every smoke document tokenizes without unknowns; anything else maps
to ``<unk>`` rather than silently becoming end-of-document.

Tokenization rule (deterministic, no state): words are maximal runs of
``[A-Za-z0-9]``; every other non-space character is its own token.
Reserved ids: 0 = ``<eod>`` (also EOS, matching the bench's eod==eos
convention), 1 = ``<unk>``. Word ids start at 2 in first-seen order.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

EOD_TOKEN_ID = 0
UNK_TOKEN_ID = 1

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]")


def tokenize_text(text: str) -> list[str]:
    """Split text into word/punctuation tokens, in order."""
    return _TOKEN_RE.findall(text)


def build_vocab(documents: list[tuple[str, str]]) -> dict[str, int]:
    """First-seen word vocabulary over the smoke documents."""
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


def load_vocab_file(path: Path) -> dict[str, int]:
    """Load a vocab.json written by :func:`vocab_file_bytes`."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    vocab = {str(word): int(idx) for word, idx in payload["vocab"].items()}
    return vocab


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
