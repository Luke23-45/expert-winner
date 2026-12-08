"""Byte-level tests for the Megatron MMap index format transcription."""

from __future__ import annotations

import struct

import numpy as np
import pytest

from moe_bench.data.errors import ExportError
from moe_bench.export.indexed_format import (
    INDEX_HEADER,
    TOKEN_DTYPE_CODE,
    read_index,
    write_data,
    write_index,
)


def _write_simple(tmp_path, name="t.idx", lengths=(4, 2, 9)):
    lengths_array = np.asarray(lengths, dtype=np.int64)
    docs = np.arange(lengths_array.size + 1, dtype=np.int64)
    path = tmp_path / name
    write_index(path, lengths_array, dtype_code=TOKEN_DTYPE_CODE, document_indices=docs)
    return path, lengths_array, docs


def test_golden_header_bytes(tmp_path):
    path, lengths, _docs = _write_simple(tmp_path)
    raw = path.read_bytes()
    assert raw[:9] == INDEX_HEADER == b"MMIDIDX\x00\x00"
    assert struct.unpack_from("<Q", raw, 9)[0] == 1
    assert struct.unpack_from("<B", raw, 17)[0] == TOKEN_DTYPE_CODE == 4
    assert struct.unpack_from("<Q", raw, 18)[0] == 3  # sequence count
    # Megatron stores len(document_indices) here (documents + 1), not the
    # document count; its reader reads exactly this many int64 entries.
    assert struct.unpack_from("<Q", raw, 26)[0] == 4  # document-indices length
    # int32 lengths then int64 pointers then int64 document indices.
    assert raw[34:46] == lengths.astype("<i4").tobytes()
    pointers = np.cumsum(np.concatenate([[0], lengths[:-1]]), dtype=np.int64) * 4
    assert raw[46:70] == pointers.astype("<i8").tobytes()
    assert raw[70:102] == np.arange(4, dtype="<i8").tobytes()


def test_read_index_roundtrip(tmp_path):
    path, lengths, docs = _write_simple(tmp_path)
    meta = read_index(path)
    assert meta.sequence_count == 3
    assert meta.document_count == 3
    assert meta.dtype_code == TOKEN_DTYPE_CODE
    assert meta.sequence_lengths.tolist() == lengths.tolist()
    assert meta.document_indices.tolist() == docs.tolist()
    expected_pointers = (np.cumsum(lengths) - lengths) * 4
    assert meta.sequence_pointers.tolist() == expected_pointers.tolist()
    assert meta.token_total == int(lengths.sum())


def test_read_index_rejects_bad_magic(tmp_path):
    path, *_ = _write_simple(tmp_path)
    raw = bytearray(path.read_bytes())
    raw[0] = 0x58
    path.write_bytes(bytes(raw))
    with pytest.raises(ExportError, match="magic"):
        read_index(path)


def test_read_index_rejects_bad_version(tmp_path):
    path, *_ = _write_simple(tmp_path)
    raw = bytearray(path.read_bytes())
    raw[9] = 0x2A
    path.write_bytes(bytes(raw))
    with pytest.raises(ExportError, match="version"):
        read_index(path)


def test_read_index_rejects_truncated_file(tmp_path):
    path, *_ = _write_simple(tmp_path)
    raw = path.read_bytes()
    path.write_bytes(raw[:-8])
    with pytest.raises(ExportError, match="layout"):
        read_index(path)


def test_read_index_rejects_pointer_drift(tmp_path):
    path, *_ = _write_simple(tmp_path)
    raw = bytearray(path.read_bytes())
    # Flip a byte inside the pointers array (offset 50, second pointer).
    raw[58] ^= 0xFF
    path.write_bytes(bytes(raw))
    with pytest.raises(ExportError, match="pointers"):
        read_index(path)


def test_write_index_rejects_unanchored_documents(tmp_path):
    lengths = np.asarray([3, 4], dtype=np.int64)
    # The write-time message for a first index != 0 names the start/end
    # rule ("must start at 0..."); the word "anchor" appears only in the
    # read-time check (read_index), not in write_index.
    with pytest.raises(ExportError, match="must start at 0"):
        write_index(
            tmp_path / "x.idx", lengths, dtype_code=4, document_indices=np.array([1, 2, 3])
        )
    with pytest.raises(ExportError, match="monotone"):
        # Genuine decrease with valid endpoints (starts 0, ends at the
        # sequence count 3): the old [0,2,1] also violated the range rule
        # (last != count), so the range check fired first.
        write_index(
            tmp_path / "y.idx", np.asarray([3, 4, 5], dtype=np.int64),
            dtype_code=4, document_indices=np.array([0, 2, 1, 3]),
        )


def test_write_index_rejects_negative_lengths(tmp_path):
    with pytest.raises(ExportError, match="nonnegative"):
        write_index(
            tmp_path / "n.idx",
            np.asarray([3, -1], dtype=np.int64),
            dtype_code=4,
            document_indices=np.array([0, 1, 2]),
        )


def test_write_index_rejects_int32_overflow(tmp_path):
    with pytest.raises(ExportError, match="int32"):
        write_index(
            tmp_path / "big.idx",
            np.asarray([2**31], dtype=np.int64),
            dtype_code=4,
            document_indices=np.array([0, 1]),
        )


def test_write_data_validates_int32_bounds(tmp_path):
    target = tmp_path / "d.bin"
    size = write_data(target, [np.asarray([1, 2, 3], dtype=np.int64)])
    assert size == 12
    assert np.fromfile(target, dtype="<i4").tolist() == [1, 2, 3]
    with pytest.raises(ExportError, match="int32"):
        write_data(tmp_path / "bad.bin", [np.asarray([2**31], dtype=np.int64)])
    with pytest.raises(ExportError, match="aligned"):
        write_data(tmp_path / "mis.bin", [b"\x01\x02\x03"])


def test_empty_index_rejected(tmp_path):
    from moe_bench.export.indexed_format import write_index

    # Empty sequences are not representable: write_index fails closed
    # rather than writing a degenerate index.
    with pytest.raises(ExportError, match="nonempty"):
        write_index(tmp_path / "empty.idx", np.asarray([], dtype=np.int64),
                    dtype_code=4, document_indices=np.array([0]))


def test_zero_length_sequence_round_trips(tmp_path):
    from moe_bench.export.indexed_format import read_index, write_index

    idx_path = tmp_path / "zero.idx"
    write_index(idx_path, np.asarray([0, 3], dtype=np.int64), dtype_code=4,
                document_indices=np.array([0, 1, 2]))
    meta = read_index(idx_path)
    assert meta.sequence_count == 2
    assert meta.token_total == 3
    assert list(meta.sequence_lengths) == [0, 3]


def test_dtype_code_round_trips_and_unknown_rejected(tmp_path):
    from moe_bench.export.indexed_format import read_index, write_index

    idx_path = tmp_path / "int8.idx"
    write_index(idx_path, np.asarray([2], dtype=np.int64), dtype_code=2,
                document_indices=np.array([0, 1]))
    meta = read_index(idx_path)
    assert meta.dtype_code == 2
    assert meta.sequence_pointers[0] == 0
    # write_index looks the code up in DTYPE_CODE_TO_NAME: unknown codes
    # fail with KeyError rather than writing a corrupt index.
    with pytest.raises(KeyError):
        write_index(tmp_path / "bad.idx", np.asarray([1], dtype=np.int64),
                    dtype_code=99, document_indices=np.array([0, 1]))


def test_header_field_matches_megatron_reader_convention(tmp_path):
    """Regression: Megatron's _IndexReader reads exactly the header field's
    worth of int64 document indices, and its writer stores
    len(document_indices) there. Writing the document count instead made
    Megatron read one entry short, so document_indices[-1] was
    sequence_count - 1 and IndexedDataset.__init__ asserted (Colab T4,
    2026-12-08: 37 sequences vs 36)."""
    path, lengths, docs = _write_simple(tmp_path)
    raw = path.read_bytes()
    header_field = struct.unpack_from("<Q", raw, 26)[0]
    assert header_field == len(docs) == 4  # documents + 1, not documents
    # Parse exactly as Megatron's _IndexReader does: sequence lengths,
    # pointers, then `header_field` int64 document indices.
    seq_count = struct.unpack_from("<Q", raw, 18)[0]
    offset = 34 + seq_count * 4 + seq_count * 8
    meg_docs = np.frombuffer(raw, dtype="<i8", count=header_field, offset=offset)
    assert meg_docs.tolist() == docs.tolist()
    assert int(meg_docs[-1]) == seq_count
