"""Verified shard acquisition (dataset protocol section 3, items 3-4).

Downloads the selected shards at the pinned revision via
``snapshot_download`` with explicit ``allow_patterns`` (never a moving
branch), then verifies every acquired file against the resolved source
manifest: byte size always, local SHA-256 against the Hub LFS digest whenever
the Hub exposes one. Missing, foreign, or mismatched files fail closed.

The results are stored twice with the same content: ``source_files.jsonl``
(the protocol's per-file audit artifact) and ``source_files_manifest.json``
(the typed manifest the stages validate). The checks layer re-verifies the
two never diverge.

Extending a selection is allowed and stays deterministic: the selection is
always a prefix of the salted shard-digest order, and shards at a pinned
revision are immutable, so a later ``--shards N`` with larger N re-verifies
only the newly added files and re-records the union. Shrinking a selection is
refused.
"""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path

from moe_bench.data import hashing, jsonlio, paths
from moe_bench.data.errors import AcquisitionError
from moe_bench.data.manifest import (
    SourceFilesEntry,
    SourceFilesManifest,
    SourceManifest,
    utc_now_iso,
)
from moe_bench.data.source import load_source_manifest, select_shards
from moe_bench.settings import Settings

logger = logging.getLogger(__name__)

# huggingface_hub keeps download metadata under local_dir/.cache/huggingface;
# it is tooling state, not data, and is excluded from the foreign-file audit.
_HUB_CACHE_PREFIX = ".cache/"


def _write_artifacts(
    source_files_path: Path, manifest_path: Path, manifest: SourceFilesManifest
) -> None:
    rows = [dataclasses.asdict(entry) for entry in manifest.entries]
    jsonlio.write_jsonl_atomic(source_files_path, rows)
    jsonlio.write_json_atomic(manifest_path, manifest.to_dict())


def acquire_shards(
    settings: Settings,
    dataset: Path,
    *,
    shard_count: int | None = None,
    acquire_all: bool = False,
) -> SourceFilesManifest:
    """Acquire and verify the first ``shard_count`` shards (or the full pool).

    Exactly one of ``shard_count`` / ``acquire_all`` selects the mode.
    """
    from huggingface_hub import snapshot_download

    if acquire_all == (shard_count is not None):
        raise AcquisitionError(
            "specify exactly one of --shards N or --all for the acquisition mode."
        )

    source_manifest = load_source_manifest(settings, dataset)
    raw_directory = paths.raw_dir(dataset)

    if acquire_all:
        selected = list(source_manifest.files)
    else:
        assert shard_count is not None
        selected = select_shards(source_manifest, settings.data.salts.shard, shard_count)
    selected_paths = [info.relative_path for info in selected]

    raw_directory.mkdir(parents=True, exist_ok=True)

    logger.info(
        "acquiring %d shard(s) of %d at revision %s",
        len(selected_paths),
        len(source_manifest.files),
        source_manifest.revision,
    )
    try:
        snapshot_download(
            repo_id=source_manifest.repo_id,
            repo_type="dataset",
            revision=source_manifest.revision,
            allow_patterns=selected_paths,
            local_dir=str(raw_directory),
        )
    except Exception as exc:
        raise AcquisitionError(f"snapshot_download failed: {exc}") from exc

    # Carry forward previously verified entries; refuse to shrink a selection.
    source_files_path = paths.source_files_path(dataset)
    manifest_path = raw_directory / "source_files_manifest.json"
    prior: dict[str, SourceFilesEntry] = {}
    if manifest_path.exists():
        prior_manifest = SourceFilesManifest.from_dict(jsonlio.read_json(manifest_path))
        prior_manifest.validate()
        for entry in prior_manifest.entries:
            prior[entry.relative_path] = entry
        missing_from_selection = set(prior) - set(selected_paths)
        if missing_from_selection:
            raise AcquisitionError(
                "refusing to shrink the acquisition: previously acquired shards not in "
                f"the current selection: {sorted(missing_from_selection)}."
            )

    entries: list[SourceFilesEntry] = []
    expected_set = set(selected_paths)
    for info in selected:
        local_path = raw_directory / info.relative_path
        if not local_path.is_file():
            raise AcquisitionError(f"acquired shard missing on disk: {info.relative_path}")
        byte_size = local_path.stat().st_size
        if byte_size != info.byte_size:
            raise AcquisitionError(
                f"shard {info.relative_path} has {byte_size} bytes; the source manifest "
                f"records {info.byte_size}."
            )
        if info.relative_path in prior:
            local_sha256 = prior[info.relative_path].local_sha256
            logger.info("reusing prior verification for %s", info.relative_path)
        else:
            local_sha256 = hashing.sha256_file(local_path)
        if info.hub_sha256 is not None and local_sha256 != info.hub_sha256:
            raise AcquisitionError(
                f"shard {info.relative_path} local sha256 {local_sha256} does not match "
                f"the Hub LFS digest {info.hub_sha256}."
            )
        entries.append(
            SourceFilesEntry(
                relative_path=info.relative_path,
                byte_size=byte_size,
                hub_sha256=info.hub_sha256,
                local_sha256=local_sha256,
                status="verified",
            )
        )

    _audit_foreign_files(raw_directory, expected_set)

    manifest = SourceFilesManifest(
        protocol_name=settings.protocol.name,
        repo_id=source_manifest.repo_id,
        revision=source_manifest.revision,
        entries=tuple(entries),
        verified_byte_total=sum(entry.byte_size for entry in entries),
        completed_at_utc=utc_now_iso(),
        created_at_utc=utc_now_iso(),
    )
    manifest.validate()
    _write_artifacts(source_files_path, manifest_path, manifest)
    logger.info(
        "verified %d shard(s), %d bytes total", len(entries), manifest.verified_byte_total
    )
    return manifest


def _audit_foreign_files(raw_directory: Path, expected_set: set[str]) -> None:
    """Fail closed on any local file that is not an expected shard or bookkeeping."""
    allowed = expected_set | {"source_files.jsonl", "source_files_manifest.json"}
    foreign: list[str] = []
    for local_path in raw_directory.rglob("*"):
        if not local_path.is_file():
            continue
        relative = local_path.relative_to(raw_directory).as_posix()
        if relative.startswith(_HUB_CACHE_PREFIX):
            continue
        if relative not in allowed:
            foreign.append(relative)
    if foreign:
        raise AcquisitionError(
            f"foreign files present in {raw_directory}: {sorted(foreign)}; remove them "
            "before acquiring (fail-closed on extra files, dataset protocol section 3)."
        )


def load_source_files_manifest(settings: Settings, dataset: Path) -> SourceFilesManifest:
    """Load and validate the acquisition record; fail closed if absent."""
    manifest_path = paths.raw_dir(dataset) / "source_files_manifest.json"
    if not manifest_path.exists():
        raise AcquisitionError(
            f"no acquisition record at {manifest_path}; run `moe-bench data acquire` first."
        )
    manifest = SourceFilesManifest.from_dict(jsonlio.read_json(manifest_path))
    manifest.validate()
    return manifest
