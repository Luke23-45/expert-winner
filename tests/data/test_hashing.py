"""Protocol digest formulas and canonical text (offline, deterministic)."""

from __future__ import annotations

import hashlib
from fractions import Fraction

import pytest

from moe_bench.data import hashing
from tests.conftest import FAKE_COMMIT


def test_canonical_text_composes_nfc_and_newlines():
    assert hashing.canonical_text("e\u0301") == "\xe9"
    assert hashing.canonical_text("a\r\nb\rc\nd") == "a\nb\nc\nd"
    # No trimming, case folding, or other transformation.
    assert hashing.canonical_text("  MiXeD Case \t ") == "  MiXeD Case \t "


def test_sha256_file_matches_hashlib():
    import tempfile
    from pathlib import Path

    payload = b"moe-bench file digest fixture\n"
    with tempfile.NamedTemporaryFile(delete=False) as handle:
        handle.write(payload)
        path = Path(handle.name)
    try:
        assert hashing.sha256_file(path) == hashlib.sha256(payload).hexdigest()
        assert hashing.sha256_bytes(payload) == hashlib.sha256(payload).hexdigest()
    finally:
        path.unlink()


def test_split_formula_matches_independent_reimplementation():
    salt = "moe-feedback-data-split-v1"
    for document_id in ("id-1", "dup", "fallback document", "\xe9clair", "x" * 100):
        digest = hashlib.sha256(
            (salt + "\x00" + FAKE_COMMIT + "\x00" + document_id).encode("utf-8")
        ).digest()
        expected_u = int.from_bytes(digest[:8], "big", signed=False)
        assert hashing.split_unit(hashing.split_digest(salt, FAKE_COMMIT, document_id)) == expected_u


def _expected_split(u: int) -> str:
    """Independent integer-arithmetic predicate for u/2^64 vs 0.98/0.99."""
    if 50 * u < 49 * (1 << 64):
        return "train"
    if 100 * u < 99 * (1 << 64):
        return "validation"
    return "test"


def test_assign_split_matches_exact_real_arithmetic():
    train_boundary = (49 * (1 << 64)) // 50
    validation_boundary = (99 * (1 << 64)) // 100
    # Exact boundary neighborhoods: floor(k*2^64/d) is below the boundary,
    # floor+1 is at-or-above it.
    assert hashing.assign_split(train_boundary, 0.98, 0.99) == "train"
    assert hashing.assign_split(train_boundary + 1, 0.98, 0.99) == "validation"
    assert hashing.assign_split(validation_boundary, 0.98, 0.99) == "validation"
    assert hashing.assign_split(validation_boundary + 1, 0.98, 0.99) == "test"
    assert hashing.assign_split(0, 0.98, 0.99) == "train"
    assert hashing.assign_split((1 << 64) - 1, 0.98, 0.99) == "test"
    # Sweep a deterministic pseudo-random sample and compare against the
    # independent predicate.
    state = 12345
    for _ in range(2000):
        state = (state * 6364136223846793005 + 1442695040888963407) % (1 << 64)
        assert hashing.assign_split(state, 0.98, 0.99) == _expected_split(state)


def test_decimal_fraction_is_exact():
    assert hashing.decimal_fraction(0.98) == Fraction(49, 50)
    assert hashing.decimal_fraction(0.99) == Fraction(99, 100)
    assert hashing.decimal_fraction(Fraction(1, 3)) == Fraction(1, 3)


def test_order_formula_matches_independent_reimplementation():
    salt = "moe-feedback-data-order-v1"
    seed = 17
    for document_id in ("id-1", "aaa-id-2", "id-6"):
        expected = hashlib.sha256(
            (salt + "\x00" + str(seed) + "\x00" + document_id).encode("utf-8")
        ).digest()
        assert hashing.order_digest(salt, seed, document_id) == expected


def test_order_sort_key_is_digest_then_id():
    first = hashing.order_sort_key("s", 1, "doc")
    second = hashing.order_sort_key("s", 1, "doc")
    assert first == second  # deterministic
    assert first[1] == "doc"
    assert first[0] == hashing.order_digest("s", 1, "doc")


def test_shard_sort_key_uses_digest_then_path():
    salt = "moe-feedback-shard-v1"
    paths = ["sample/10BT/a.parquet", "sample/10BT/b.parquet"]
    keyed = sorted(paths, key=lambda p: hashing.shard_sort_key(salt, FAKE_COMMIT, p))
    independently = sorted(
        paths,
        key=lambda p: (
            hashlib.sha256(
                (salt + "\x00" + FAKE_COMMIT + "\x00" + p).encode("utf-8")
            ).digest(),
            p.encode("utf-8"),
        ),
    )
    assert keyed == independently


def test_negative_seed_rejected():
    with pytest.raises(ValueError):
        hashing.order_digest("s", -1, "doc")


def test_split_unit_rejects_short_digest():
    with pytest.raises(ValueError, match="at least 8 bytes"):
        hashing.split_unit(b"short")


def test_order_digest_rejects_negative_seed():
    with pytest.raises(ValueError, match="nonnegative"):
        hashing.order_digest("salt", -1, "doc")


def test_assign_split_rejects_inconsistent_boundaries():
    with pytest.raises(ValueError, match="inconsistent"):
        hashing.assign_split(0, 0.99, 0.98)


def test_assert_file_sha256_fails_closed_on_mismatch(tmp_path):
    from moe_bench.data.errors import DataProtocolError

    path = tmp_path / "payload.bin"
    path.write_bytes(b"original bytes")
    expected = hashing.sha256_bytes(b"original bytes")
    assert hashing.assert_file_sha256(path, expected, "payload") == expected
    path.write_bytes(b"tampered bytes")
    with pytest.raises(DataProtocolError, match="content hash changed"):
        hashing.assert_file_sha256(path, expected, "payload")


def test_split_distribution_roughly_matches_fractions():
    # 2000 deterministic ids under 0.98/0.99: each 1% split should hold
    # ~20 documents; loose bounds (no flakiness: ids are fixed, but the
    # test asserts the distribution shape, not exact counts).
    from collections import Counter

    counts = Counter(
        hashing.assign_split(
            hashing.split_unit(
                hashing.split_digest(
                    "moe-feedback-data-split-v1", FAKE_COMMIT, f"dist-{i:04d}"
                )
            ),
            0.98,
            0.99,
        )
        for i in range(2000)
    )
    assert counts["train"] > 1900
    assert 5 <= counts["validation"] <= 60
    assert 5 <= counts["test"] <= 60
