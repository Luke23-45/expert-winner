"""Megatron MMap indexed-dataset byte format (clean-room transcription).

The `.idx` layout below is transcribed from Megatron-LM's
``megatron/core/datasets/indexed_dataset.py`` (the module that superseded
``mmap_dataset.py``). Layout, little-endian throughout:

1. magic: ``b"MMIDIDX\\x00\\x00"`` (9 bytes)
2. version: ``struct.pack("<Q", 1)``
3. dtype code: ``struct.pack("<B", code)`` with the table
   ``1=uint8 2=int8 3=int16 4=int32 5=int64 6=float64 7=float32 8=uint16``
4. sequence count: ``struct.pack("<Q", n)``
5. document-indices length: ``struct.pack("<Q", m + 1)`` where m is the
   document count — Megatron's writer stores ``len(document_indices)``
   (the array length) here, and its reader reads exactly that many
   int64 entries. Storing m instead is an off-by-one: Megatron reads
   one entry short and ``document_indices[-1]`` comes back as
   ``sequence_count - 1``.

(1-5 total 34 bytes, then the arrays)

6. sequence lengths: ``int32[sequence_count]``
7. sequence pointers: ``int64[sequence_count]`` — BYTE offsets into the
   companion `.bin`, cumulative ``length * itemsize`` (written explicitly;
   the reader does not recompute them)
8. document indices: ``int64[header field]`` — starts at 0, ends at
   sequence_count
9. multimodal sequence modes (``int8``) — written only by multimodal
   builders; this module never writes them

The `.bin` file is raw tokens in the header's dtype. Token data is written
as int32 (code 4); the export refuses vocabularies that do not fit.

Provenance note: this transcription was byte-verified against the pinned
checkout (``62c063f2b731b57b1c2031b2b4f4c6a769271ccb``) on 2026-12-08.
That check caught an off-by-one: the header field is the length of the
document_indices array (documents + 1), not the document count — the
first transcription stored the document count, so the pinned Megatron's
reader read one entry short and ``IndexedDataset`` asserted
``sequence_lengths.shape[0] == document_indices[-1]`` (37 vs 36 on the
smoke train prefix, Colab T4). The writer and reader here now store and
parse the field as the array length, matching Megatron's own writer.
"""

from __future__ import annotations

import logging
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from moe_bench.data.errors import ExportError

logger = logging.getLogger(__name__)

INDEX_HEADER = b"MMIDIDX\x00\x00"
FORMAT_VERSION = 1

DTYPE_CODE_TO_NAME: dict[int, str] = {
    1: "uint8",
    2: "int8",
    3: "int16",
    4: "int32",
    5: "int64",
    6: "float64",
    7: "float32",
    8: "uint16",
}
DTYPE_NAME_TO_CODE: dict[str, int] = {
    name: code for code, name in DTYPE_CODE_TO_NAME.items()
}

TOKEN_DTYPE_NAME = "int32"
TOKEN_DTYPE_CODE = DTYPE_NAME_TO_CODE[TOKEN_DTYPE_NAME]
_TOKEN_DTYPE = np.dtype("<i4")
_TOKEN_ITEMSIZE = _TOKEN_DTYPE.itemsize

_HEADER_BYTES = len(INDEX_HEADER) + 8 + 1 + 8 + 8
assert _HEADER_BYTES == 34


@dataclass(frozen=True)
class IndexMeta:
    """Parsed contents of one `.idx` file."""

    dtype_code: int
    sequence_lengths: np.ndarray  # int32[sequence_count]
    sequence_pointers: np.ndarray  # int64[sequence_count], byte offsets
    document_indices: np.ndarray  # int64[document_count + 1]

    @property
    def sequence_count(self) -> int:
        return int(self.sequence_lengths.shape[0])

    @property
    def document_count(self) -> int:
        return int(self.document_indices.shape[0]) - 1

    @property
    def token_total(self) -> int:
        return int(self.sequence_lengths.astype(np.int64).sum())


def write_index(
    idx_path: Path,
    sequence_lengths: np.ndarray,
    *,
    dtype_code: int,
    document_indices: np.ndarray,
) -> None:
    """Write one `.idx` file per the transcribed layout.

    ``sequence_lengths`` must be a nonnegative int64-convertible array;
    ``document_indices`` must start at 0, end at the sequence count, and be
    strictly monotone. Pointers are computed here as byte offsets and
    written explicitly.
    """
    lengths = np.asarray(sequence_lengths, dtype=np.int64)
    if lengths.ndim != 1 or lengths.size < 1:
        raise ExportError("sequence lengths must be a nonempty 1-D array.")
    if (lengths < 0).any():
        raise ExportError("sequence lengths must be nonnegative.")
    if lengths.size and lengths.max() >= 2**31:
        raise ExportError("a sequence length exceeds the int32 index field.")
    docs = np.asarray(document_indices, dtype=np.int64)
    if docs.ndim != 1 or docs.size < 2:
        raise ExportError("document indices must have at least two entries.")
    if int(docs[0]) != 0 or int(docs[-1]) != int(lengths.size):
        raise ExportError(
            "document indices must start at 0 and end at the sequence count: "
            f"{int(docs[0])}..{int(docs[-1])} vs count {int(lengths.size)}."
        )
    if (np.diff(docs) <= 0).any():
        raise ExportError("document indices must be strictly monotone.")

    itemsize = np.dtype(DTYPE_CODE_TO_NAME[dtype_code]).itemsize
    pointers = np.zeros(lengths.size, dtype=np.int64)
    if lengths.size > 1:
        np.cumsum(lengths[:-1], out=pointers[1:])
    pointers *= itemsize

    idx_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = idx_path.with_name(idx_path.name + ".tmp")
    with open(tmp_path, "wb") as handle:
        handle.write(INDEX_HEADER)
        handle.write(struct.pack("<Q", FORMAT_VERSION))
        handle.write(struct.pack("<B", dtype_code))
        handle.write(struct.pack("<Q", lengths.size))
        # Megatron's writer stores len(document_indices) (documents + 1),
        # and its reader reads exactly that many entries. Storing the
        # document count here made Megatron read one entry short.
        handle.write(struct.pack("<Q", docs.size))
        handle.write(lengths.astype(np.int32, copy=False).tobytes(order="C"))
        handle.write(pointers.astype(np.int64, copy=False).tobytes(order="C"))
        handle.write(docs.astype(np.int64, copy=False).tobytes(order="C"))
        handle.flush()
        import os

        os.fsync(handle.fileno())
    import os

    os.replace(tmp_path, idx_path)
    logger.info(
        "wrote index %s: %d sequences, %d documents, %d tokens",
        idx_path,
        lengths.size,
        docs.size - 1,
        int(lengths.sum()),
    )


def read_index(idx_path: Path) -> IndexMeta:
    """Strictly parse one `.idx` file, re-deriving every invariant.

    The parser enforces the layout (header, version, dtype code) and the
    internal consistency of the arrays (pointer arithmetic, document-index
    monotonicity) so a malformed or truncated index fails closed here
    instead of inside a training run.
    """

    raw = Path(idx_path).read_bytes()
    if raw[: len(INDEX_HEADER)] != INDEX_HEADER:
        raise ExportError(f"{idx_path}: bad index magic.")
    offset = len(INDEX_HEADER)
    (version,) = struct.unpack_from("<Q", raw, offset)
    if version != FORMAT_VERSION:
        raise ExportError(f"{idx_path}: unsupported index version {version}.")
    offset += 8
    (dtype_code,) = struct.unpack_from("<B", raw, offset)
    if dtype_code not in DTYPE_CODE_TO_NAME:
        raise ExportError(f"{idx_path}: unknown dtype code {dtype_code}.")
    offset += 1
    (sequence_count,) = struct.unpack_from("<Q", raw, offset)
    offset += 8
    # Megatron's header field is the length of the document_indices array
    # (documents + 1), not the document count: its writer stores
    # len(document_indices) and its reader reads exactly that many entries.
    (doc_array_len,) = struct.unpack_from("<Q", raw, offset)
    offset += 8
    if doc_array_len < 2:
        raise ExportError(
            f"{idx_path}: document-indices length {doc_array_len} is too small."
        )
    document_count = doc_array_len - 1

    lengths_bytes = sequence_count * 4
    pointers_bytes = sequence_count * 8
    docs_bytes = doc_array_len * 8
    expected_size = offset + lengths_bytes + pointers_bytes + docs_bytes
    if len(raw) != expected_size:
        raise ExportError(
            f"{idx_path}: index size {len(raw)} does not match the layout "
            f"({expected_size} bytes for {sequence_count} sequences / "
            f"{document_count} documents)."
        )

    lengths = np.frombuffer(raw, dtype="<i4", count=sequence_count, offset=offset)
    offset += lengths_bytes
    pointers = np.frombuffer(raw, dtype="<i8", count=sequence_count, offset=offset)
    offset += pointers_bytes
    docs = np.frombuffer(raw, dtype="<i8", count=doc_array_len, offset=offset)

    if (lengths < 0).any():
        raise ExportError(f"{idx_path}: negative sequence lengths.")
    itemsize = np.dtype(DTYPE_CODE_TO_NAME[dtype_code]).itemsize
    expected_pointers = np.zeros(sequence_count, dtype=np.int64)
    if sequence_count > 1:
        np.cumsum(lengths[:-1], out=expected_pointers[1:])
    expected_pointers *= itemsize
    if not np.array_equal(pointers.astype(np.int64), expected_pointers):
        raise ExportError(f"{idx_path}: sequence pointers disagree with the sizes.")
    if docs.size < 2 or int(docs[0]) != 0 or int(docs[-1]) != sequence_count:
        raise ExportError(f"{idx_path}: document indices are not anchored correctly.")
    if (np.diff(docs.astype(np.int64)) <= 0).any():
        raise ExportError(f"{idx_path}: document indices are not strictly monotone.")

    return IndexMeta(
        dtype_code=dtype_code,
        sequence_lengths=lengths.astype(np.int64),
        sequence_pointers=pointers.astype(np.int64),
        document_indices=docs.astype(np.int64),
    )


def write_data(bin_path: Path, token_chunks) -> int:
    """Stream int32 token chunks into a `.bin` file; returns byte size.

    ``token_chunks`` is an iterable of int arrays (or raw bytes); each chunk
    is validated to be int32-representable before writing.
    """
    import os

    bin_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = bin_path.with_name(bin_path.name + ".tmp")
    written = 0
    try:
        with open(tmp_path, "wb") as handle:
            for chunk in token_chunks:
                if isinstance(chunk, (bytes, bytearray)):
                    payload = bytes(chunk)
                    if len(payload) % _TOKEN_ITEMSIZE != 0:
                        raise ExportError("token chunk is not int32-aligned.")
                else:
                    array = np.asarray(chunk, dtype=np.int64)
                    if array.size and (
                        array.min() < -(2**31) or array.max() >= 2**31
                    ):
                        raise ExportError(
                            "token value does not fit in int32; the vocabulary "
                            "exceeds the export dtype."
                        )
                    payload = array.astype(_TOKEN_DTYPE).tobytes(order="C")
                handle.write(payload)
                written += len(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, bin_path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return written
