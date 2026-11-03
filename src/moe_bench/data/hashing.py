"""Deterministic hashing: file digests, canonical text, and the pinned
data-protocol digest formulas.

The three formulas below are transcribed from
``docs/implementation_plan/dataset_snapshot_and_subset_protocol.md``:

* shard selection (section 3):
  ``SHA256(UTF8(shard_salt + NUL + dataset_commit + NUL + relative_path))``,
  sorted ascending by digest bytes with the UTF-8 relative path as tie-break.
* document split (section 4.2):
  ``digest = SHA256(UTF8(split_salt + NUL + dataset_commit + NUL + document_id))``,
  ``u = unsigned_big_endian_integer(digest[0:8])``, and the real-number rule
  ``u / 2^64 < train_max -> train`` etc.
* document order (section 5):
  sort on ``SHA256(UTF8(order_salt + NUL + decimal_seed + NUL + document_id))``
  with the document ID as tie-break.

Rounding note for the split rule: the protocol states the comparison over
reals (``u / 2^64 < 0.98``). Evaluating it in float64 can round a quotient
that is exactly below a boundary onto the boundary, so :func:`assign_split`
evaluates the identical inequality over exact rationals via
:class:`fractions.Fraction`. For the decimal boundaries in the config this is
the mathematically exact statement of the protocol rule with zero rounding;
the conversion path (``Fraction(repr(value))``) is exact for decimal inputs
and validated in :mod:`moe_bench.settings`.
"""

from __future__ import annotations

import hashlib
import unicodedata
from fractions import Fraction
from pathlib import Path
from typing import Union

from moe_bench.data.errors import DataProtocolError

NUL = "\x00"
DEFAULT_SHARD_SALT = "moe-feedback-shard-v1"
DEFAULT_SPLIT_SALT = "moe-feedback-data-split-v1"
DEFAULT_ORDER_SALT = "moe-feedback-data-order-v1"

_CHUNK_BYTES = 1 << 20

HashValue = Union[Fraction, float]


def sha256_bytes(data: bytes) -> str:
    """Lowercase hex SHA-256 digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    """Lowercase hex SHA-256 digest of the UTF-8 encoding of ``text``."""
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: str | Path) -> str:
    """Streaming hex SHA-256 of a file's raw bytes (1 MiB chunks)."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def assert_file_sha256(path: str | Path, expected: str, what: str) -> str:
    """Recompute a file's SHA-256 and fail closed on any mismatch.

    Every stage calls this on the payload files recorded by its inputs'
    manifests, so a changed or truncated file can never silently flow into a
    downstream stage.
    """
    actual = sha256_file(path)
    if actual != expected:
        raise DataProtocolError(
            f"{what}: content hash changed since it was recorded "
            f"(expected {expected}, got {actual})."
        )
    return actual


def canonical_text(text: str) -> str:
    """Canonical document text (dataset protocol section 4.1).

    Unicode NFC normalization followed by conversion of CRLF and bare CR
    line endings to LF. No whitespace trimming, case folding, markup
    stripping, or any other transformation: the protocol forbids them.
    """
    normalized = unicodedata.normalize("NFC", text)
    normalized = normalized.replace("\r\n", "\n")
    normalized = normalized.replace("\r", "\n")
    return normalized


def canonical_bytes(text: str) -> bytes:
    """Canonical document bytes: :func:`canonical_text` encoded as UTF-8."""
    return canonical_text(text).encode("utf-8")


def shard_digest(shard_salt: str, dataset_commit: str, relative_path: str) -> bytes:
    """Raw SHA-256 digest bytes for one shard under the selection rule."""
    payload = shard_salt + NUL + dataset_commit + NUL + relative_path
    return hashlib.sha256(payload.encode("utf-8")).digest()


def shard_sort_key(
    shard_salt: str, dataset_commit: str, relative_path: str
) -> tuple[bytes, bytes]:
    """Sort key for the deterministic shard order (digest, then UTF-8 path)."""
    return (shard_digest(shard_salt, dataset_commit, relative_path), relative_path.encode("utf-8"))


def split_digest(split_salt: str, dataset_commit: str, document_id: str) -> bytes:
    """Raw SHA-256 digest bytes for one document under the split rule."""
    payload = split_salt + NUL + dataset_commit + NUL + document_id
    return hashlib.sha256(payload.encode("utf-8")).digest()


def split_unit(digest: bytes) -> int:
    """``u = unsigned_big_endian_integer(digest[0:8])`` (dataset protocol 4.2)."""
    if len(digest) < 8:
        raise ValueError(f"split digest must be at least 8 bytes, got {len(digest)}.")
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def decimal_fraction(value: HashValue) -> Fraction:
    """Exact rational for a decimal boundary value.

    Floats are converted through their shortest round-trip repr so the
    configured decimal (``0.98``) becomes the exact rational ``49/50`` rather
    than its binary approximation.
    """
    if isinstance(value, Fraction):
        return value
    return Fraction(repr(float(value)))


def assign_split(
    u: int, train_max: HashValue, validation_max: HashValue
) -> str:
    """Document split from ``u`` under the exact real-arithmetic rule.

    ``u / 2^64 < train_max`` -> ``"train"``; ``train_max <= u / 2^64 <
    validation_max`` -> ``"validation"``; otherwise ``"test"``.
    """
    unit = Fraction(u, 1 << 64)
    train_boundary = decimal_fraction(train_max)
    validation_boundary = decimal_fraction(validation_max)
    if train_boundary >= validation_boundary:
        raise ValueError(
            "split boundaries are inconsistent: "
            f"train_max={train_boundary} >= validation_max={validation_boundary}."
        )
    if unit < train_boundary:
        return "train"
    if unit < validation_boundary:
        return "validation"
    return "test"


def order_digest(order_salt: str, seed: int, document_id: str) -> bytes:
    """Raw SHA-256 digest bytes for one document under the order rule."""
    if seed < 0:
        raise ValueError(f"order seed must be a nonnegative decimal, got {seed}.")
    payload = order_salt + NUL + str(seed) + NUL + document_id
    return hashlib.sha256(payload.encode("utf-8")).digest()


def order_sort_key(
    order_salt: str, seed: int, document_id: str
) -> tuple[bytes, str]:
    """Sort key for the per-seed document order (digest, then document ID)."""
    return (order_digest(order_salt, seed, document_id), document_id)
