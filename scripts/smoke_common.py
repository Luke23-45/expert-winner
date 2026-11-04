"""Shared helpers for the CPU smoke-data path.

The smoke path never touches the network. It reads the authored two-page
text in ``scripts/smoke_text.md``, splits it into documents, and derives
every pinned identity from content hashes:

* data revision = first 40 hex chars of SHA-256(smoke text file)
* tokenizer revision = first 40 hex chars of SHA-256(vocab.json)

Those are content fingerprints standing in for Hub revisions, because
there is no Hub repository for local smoke data. They are labeled as
such everywhere they appear; they must never be presented as FineWeb
or tokenizer Hub commits.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SMOKE_TEXT_PATH = REPO_ROOT / "scripts" / "smoke_text.md"

SMOKE_DATA_NAME = "smoke-2page"
SMOKE_REPO_ID = "local/smoke-2page"
SMOKE_DATASET_CONFIG = "smoke-2page"
SMOKE_SOURCE_PREFIX = "smoke/"
SMOKE_SHARD = "smoke/000_00000.parquet"
SMOKE_LICENSE = "smoke-local"
SMOKE_CARD_URL = "https://github.com/Luke23-45/expert-winner/blob/main/scripts/smoke_text.md"

SMOKE_TOKENIZER_NAME = "smoke-wordlevel"
SMOKE_TOKENIZER_REPO_ID = "local/smoke-wordlevel"

SMOKE_SEQUENCE_LENGTH = 128


def load_smoke_documents() -> list[tuple[str, str]]:
    """Split the smoke text into documents.

    The title block (every line starting with ``#``) is skipped; every
    blank-line-separated paragraph after it becomes one document, in
    file order, with a stable ``smoke-doc-NNN`` id. Wrapped lines inside
    a paragraph are joined with single spaces.
    """
    raw = SMOKE_TEXT_PATH.read_text(encoding="utf-8")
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
    documents: list[tuple[str, str]] = []
    for block in blocks:
        lines = [ln for ln in block.splitlines() if ln.strip()]
        if lines and all(ln.lstrip().startswith("#") for ln in lines):
            continue  # title/comment block, not a document
        text = " ".join(ln.strip() for ln in lines)
        if text:
            documents.append((f"smoke-doc-{len(documents) + 1:03d}", text))
    if not documents:
        raise ValueError(f"no smoke documents found in {SMOKE_TEXT_PATH}")
    return documents


def sha40(data: bytes) -> str:
    """First 40 hex chars of SHA-256: a full-length hex revision stand-in."""
    return hashlib.sha256(data).hexdigest()[:40]


def smoke_settings_overrides(data_revision: str, tokenizer_revision: str) -> list[str]:
    """Hydra overrides that switch the bench from FineWeb to smoke data.

    Only identity and size knobs change. Salts, split fractions, the EOD
    policy, and the dedup policy stay exactly as configured, so the
    smoke run exercises the same rules as the full run.
    """
    return [
        f"data.name={SMOKE_DATA_NAME}",
        f"data.repo_id={SMOKE_REPO_ID}",
        f"data.dataset_config={SMOKE_DATASET_CONFIG}",
        f"data.source_prefix={SMOKE_SOURCE_PREFIX}",
        f"data.revision={data_revision}",
        f"data.license={SMOKE_LICENSE}",
        f"data.card_url={SMOKE_CARD_URL}",
        f"data.sequence_length={SMOKE_SEQUENCE_LENGTH}",
        "build.flush_documents=2",
        "build.flush_rows=4",
        f"tokenizer.name={SMOKE_TOKENIZER_NAME}",
        f"tokenizer.repo_id={SMOKE_TOKENIZER_REPO_ID}",
        f"tokenizer.revision={tokenizer_revision}",
    ]
