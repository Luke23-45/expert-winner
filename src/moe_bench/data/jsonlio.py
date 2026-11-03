"""Strict JSON/JSONL I/O with atomic writes.

Manifests and JSONL payloads are written to a temporary sibling file,
flushed and fsynced, then moved into place with :func:`os.replace`, so a
reader never observes a partially written file and a crashed stage leaves
either the old file or nothing. Portability note: directory fsync is not
available on all platforms, so only the file itself is synced; the atomic
rename is the durability boundary.

Readers are strict by design: a malformed line or a non-object document
raises :class:`~moe_bench.data.errors.ManifestError` with the file and line
number instead of being skipped or coerced.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

from moe_bench.data.errors import ManifestError


def _atomic_write(path: Path, write: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    try:
        with open(tmp_path, "w", encoding="utf-8", newline="\n") as handle:
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        # A mid-write failure (e.g. a generator raising) must not leave a
        # truncated temp file behind for the next run to trip over.
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def dumps_json_canonical(payload: Mapping[str, Any]) -> str:
    """Canonical JSON text used for hashing manifests: sorted keys, no extra
    whitespace, trailing newline."""
    return (
        json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False, default=str)
        + "\n"
    )


def write_json_atomic(path: str | Path, payload: Mapping[str, Any]) -> None:
    """Write one JSON object atomically."""
    text = dumps_json_canonical(payload)
    _atomic_write(Path(path), lambda handle: handle.write(text))


def write_jsonl_atomic(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> None:
    """Write a JSONL file atomically (all rows buffered, then one rename)."""

    def write(handle: Any) -> None:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, default=str))
            handle.write("\n")

    _atomic_write(Path(path), write)


def read_json(path: str | Path) -> dict[str, Any]:
    """Read one JSON object; any deviation is a :class:`ManifestError`."""
    file_path = Path(path)
    try:
        text = file_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ManifestError(f"cannot read JSON file {file_path}: {exc}") from exc
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ManifestError(f"invalid JSON in {file_path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ManifestError(f"{file_path} must contain a JSON object.")
    return payload


def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    """Iterate a JSONL file strictly.

    Blank lines are allowed and skipped (they carry no data); anything that
    is not a JSON object fails with the file and line number.
    """
    file_path = Path(path)
    try:
        handle = open(file_path, "r", encoding="utf-8")
    except OSError as exc:
        raise ManifestError(f"cannot read JSONL file {file_path}: {exc}") from exc
    with handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ManifestError(
                    f"invalid JSON on {file_path}:{line_number}: {exc}"
                ) from exc
            if not isinstance(payload, dict):
                raise ManifestError(
                    f"{file_path}:{line_number} must be a JSON object."
                )
            yield payload


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Materialize a JSONL file (use :func:`iter_jsonl` for large files)."""
    return list(iter_jsonl(path))


class incremental_jsonl_writer:
    """Streaming JSONL writer with the same atomic rename as the batch writer.

    Rows are written one at a time to a temporary sibling file; ``finish()``
    flushes, fsyncs, closes, and renames into place. If the process dies
    before ``finish()``, the final file never appears, so downstream stages
    fail closed instead of reading a partial stream. Use this for index files
    with tens of millions of rows where buffering everything is wasteful.
    """

    def __init__(self, path: str | Path) -> None:
        self._final_path = Path(path)
        self._tmp_path = self._final_path.with_name(self._final_path.name + ".tmp")
        self._handle = open(
            self._tmp_path, "w", encoding="utf-8", newline="\n"
        )

    def write_row(self, row: Mapping[str, Any]) -> None:
        self._handle.write(json.dumps(row, ensure_ascii=False, default=str))
        self._handle.write("\n")

    def flush(self) -> None:
        """Durability checkpoint without completing the file.

        ``finish()`` remains the only operation that closes and renames the
        temporary file into place; ``flush()`` just pushes buffered bytes to
        the OS so a long stream does not hold an unbounded Python-side
        buffer.
        """
        self._handle.flush()

    def finish(self) -> None:
        self._handle.flush()
        os.fsync(self._handle.fileno())
        self._handle.close()
        os.replace(self._tmp_path, self._final_path)

    def abort(self) -> None:
        """Close and remove the temporary file (failure path)."""
        if not self._handle.closed:
            self._handle.close()
        if self._tmp_path.exists():
            self._tmp_path.unlink()

    def __enter__(self) -> "incremental_jsonl_writer":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is None:
            self.finish()
        else:
            self.abort()
