"""Step 7 export manifest: private HF Hub, hashed, never overwrite.

Builds and verifies the manifest for one completed execution unit
(telemetry, config, log, final metrics) before any upload. This
module never uploads: ``plan_hf_upload`` only describes the private
repo paths an operator/uploader would use, so the manifest can be
reviewed and hash-verified out of Colab before the runtime resets.
A completed unit is immutable: writing a manifest where one exists,
or verifying against changed/missing/extra files, fails closed.

Session policy (Krishna, 24 Dec 2026): dataset and results live on
the private HF Hub and are downloaded fresh at the start of every
Colab session -- the download is fast, so no session depends on
Drive persistence or on files surviving a runtime reset. Each
finished unit uploads to the private repo immediately; the next
session re-downloads dataset + prior units and verifies hashes
against their manifests before launching anything.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from moe_bench.data import hashing, jsonlio
from moe_bench.data.errors import BenchError
from moe_bench.data.manifest import utc_now_iso

MANIFEST_FILENAME = "export_manifest.json"
MANIFEST_SCHEMA = "moe-bench-export-manifest-v1"
_UNIT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")


def _validate_unit_id(unit_id: Any) -> str:
    if not isinstance(unit_id, str) or not _UNIT_ID_RE.match(unit_id) or ".." in unit_id:
        raise BenchError(f"invalid export unit_id {unit_id!r}.")
    return unit_id


def _validate_repo_id(repo_id: Any) -> str:
    if not isinstance(repo_id, str) or not _REPO_ID_RE.match(repo_id):
        raise BenchError(
            f"invalid HF repo_id {repo_id!r}; expected 'owner/name'."
        )
    return repo_id


def _unit_files(unit_dir: Path) -> list[Path]:
    files: list[Path] = []
    for path in sorted(unit_dir.rglob("*")):
        if path.is_symlink():
            raise BenchError(
                f"export unit contains a symlink {path}; refusing to "
                "hash through it."
            )
        if path.is_file() and path.name != MANIFEST_FILENAME:
            files.append(path)
    return files


def build_export_manifest(
    unit_id: str,
    unit_dir: Path,
    *,
    repo_id: str,
    files: Sequence[str] | None = None,
) -> dict:
    """Hash every file of a completed unit into an export manifest.

    ``files`` optionally restricts to explicit relative paths; the
    default is every file under ``unit_dir`` (manifest excluded).
    Empty units, paths escaping the unit, symlinks, and duplicate
    entries fail closed.
    """
    unit_id = _validate_unit_id(unit_id)
    repo_id = _validate_repo_id(repo_id)
    unit_dir = Path(unit_dir)
    if not unit_dir.is_dir():
        raise BenchError(f"export unit dir {unit_dir} does not exist.")
    if files is None:
        paths = _unit_files(unit_dir)
        relative = [p.relative_to(unit_dir).as_posix() for p in paths]
    else:
        if isinstance(files, (str, bytes)) or not files:
            raise BenchError("export files must be a non-empty sequence.")
        relative = []
        for item in files:
            if not isinstance(item, str) or not item:
                raise BenchError(f"export file path must be a string: {item!r}.")
            candidate = Path(item)
            if candidate.is_absolute() or ".." in candidate.parts:
                raise BenchError(
                    f"export file {item!r} escapes the unit dir."
                )
            if candidate.name == MANIFEST_FILENAME:
                raise BenchError("the manifest cannot list itself.")
            relative.append(candidate.as_posix())
        if len(set(relative)) != len(relative):
            raise BenchError("duplicate export file entries.")
        paths = [unit_dir / rel for rel in relative]
    if not paths:
        raise BenchError(f"export unit {unit_id} has no files to export.")
    entries = []
    for rel, path in zip(relative, paths):
        if path.is_symlink() or not path.is_file():
            raise BenchError(f"export file {path} is missing or a symlink.")
        entries.append(
            {
                "path": rel,
                "sha256": hashing.sha256_file(path),
                "size_bytes": path.stat().st_size,
            }
        )
    entries.sort(key=lambda entry: entry["path"])
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "unit_id": unit_id,
        "repo_id": repo_id,
        "private": True,
        "created_at_utc": utc_now_iso(),
        "files": entries,
    }
    manifest["manifest_sha256"] = hashing.sha256_text(
        jsonlio.dumps_json_canonical(
            {k: manifest[k] for k in ("schema", "unit_id", "repo_id", "files")}
        )
    )
    return manifest


def write_export_manifest(unit_dir: Path, manifest: Mapping[str, Any]) -> Path:
    """Write the manifest into the unit; never overwrite a completed unit."""
    unit_dir = Path(unit_dir)
    if not unit_dir.is_dir():
        raise BenchError(f"export unit dir {unit_dir} does not exist.")
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise BenchError("not an export manifest (schema mismatch).")
    _validate_unit_id(manifest.get("unit_id"))
    target = unit_dir / MANIFEST_FILENAME
    if target.exists():
        raise BenchError(
            f"export manifest already exists at {target}; a completed "
            "unit is never overwritten. Export under a new unit_id."
        )
    jsonlio.write_json_atomic(target, dict(manifest))
    return target


def verify_export_manifest(unit_dir: Path, manifest: Mapping[str, Any]) -> dict:
    """Re-hash the unit against its manifest; any drift fails closed."""
    unit_dir = Path(unit_dir)
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise BenchError("not an export manifest (schema mismatch).")
    if manifest.get("private") is not True:
        raise BenchError("export manifest must declare private=True.")
    _validate_unit_id(manifest.get("unit_id"))
    _validate_repo_id(manifest.get("repo_id"))
    entries = manifest.get("files")
    if not isinstance(entries, list) or not entries:
        raise BenchError("export manifest has no file entries.")
    expected_hash = hashing.sha256_text(
        jsonlio.dumps_json_canonical(
            {
                k: manifest[k]
                for k in ("schema", "unit_id", "repo_id", "files")
            }
        )
    )
    if manifest.get("manifest_sha256") != expected_hash:
        raise BenchError("export manifest_sha256 does not match its contents.")
    listed: set[str] = set()
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise BenchError(f"malformed manifest entry: {entry!r}.")
        rel = entry.get("path")
        if (
            not isinstance(rel, str)
            or Path(rel).is_absolute()
            or ".." in Path(rel).parts
        ):
            raise BenchError(f"manifest path escapes the unit: {rel!r}.")
        if rel in listed:
            raise BenchError(f"duplicate manifest entry {rel!r}.")
        listed.add(rel)
        path = unit_dir / rel
        if path.is_symlink() or not path.is_file():
            raise BenchError(f"export file {rel} is missing or a symlink.")
        if path.stat().st_size != entry.get("size_bytes"):
            raise BenchError(f"export file {rel} size drifted from manifest.")
        if hashing.sha256_file(path) != entry.get("sha256"):
            raise BenchError(f"export file {rel} sha256 drifted from manifest.")
    on_disk = {
        p.relative_to(unit_dir).as_posix() for p in _unit_files(unit_dir)
    }
    extra = on_disk - listed
    if extra:
        raise BenchError(
            f"unit contains files absent from the manifest: {sorted(extra)}; "
            "the export would silently omit them."
        )
    return {
        "status": "verified",
        "unit_id": manifest["unit_id"],
        "files_verified": len(listed),
        "manifest_sha256": manifest["manifest_sha256"],
    }


def plan_hf_upload(manifest: Mapping[str, Any]) -> dict:
    """Describe (never perform) the private HF upload for a manifest."""
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise BenchError("not an export manifest (schema mismatch).")
    if manifest.get("private") is not True:
        raise BenchError("refusing to plan a non-private HF upload.")
    unit_id = _validate_unit_id(manifest.get("unit_id"))
    repo_id = _validate_repo_id(manifest.get("repo_id"))
    entries = manifest.get("files")
    if not isinstance(entries, list) or not entries:
        raise BenchError("export manifest has no file entries.")
    uploads = [
        {
            "path_in_repo": f"units/{unit_id}/{entry['path']}",
            "sha256": entry["sha256"],
            "size_bytes": entry["size_bytes"],
        }
        for entry in entries
    ]
    uploads.append(
        {
            "path_in_repo": f"units/{unit_id}/{MANIFEST_FILENAME}",
            "sha256": manifest["manifest_sha256"],
            "size_bytes": None,
        }
    )
    return {
        "repo_id": repo_id,
        "repo_type": "dataset",
        "private": True,
        "unit_id": unit_id,
        "never_overwrite": True,
        # Krishna 24 Dec 2026: re-download dataset + results fresh
        # from the private HF repo every Colab session (fast); never
        # rely on Drive/runtime persistence across sessions.
        "download_fresh_each_session": True,
        "uploads": uploads,
    }
