"""Gate 0 source identity: resolve the FineWeb revision and record the
complete shard listing (dataset protocol section 3).

Network-touching and read-only with respect to the Hub, except for the
dataset card (``README.md`` at the resolved revision), which is snapshotted
into the source directory as provenance. Nothing else is downloaded here.

The result is the identity the whole benchmark pins: a full 40-character
commit SHA plus the complete parquet listing with Hub-provided sizes and LFS
sha256 digests. Moving branches and abbreviated SHAs are rejected upstream by
the typed settings layer.
"""

from __future__ import annotations

import importlib.metadata
import logging
import platform
import shutil
from pathlib import Path
from typing import Any

from moe_bench.data import hashing, jsonlio, paths
from moe_bench.data.errors import SourceIdentityError
from moe_bench.data.manifest import (
    SourceFileInfo,
    SourceManifest,
    utc_now_iso,
)
from moe_bench.settings import Settings, is_full_commit_sha

logger = logging.getLogger(__name__)


def _tool_versions() -> dict[str, str]:
    try:
        hub_version = importlib.metadata.version("huggingface_hub")
    except importlib.metadata.PackageNotFoundError as exc:
        raise SourceIdentityError(
            "huggingface_hub is required to resolve the dataset source identity."
        ) from exc
    return {"python": platform.python_version(), "huggingface_hub": hub_version}


def _listing_equal(left: tuple[SourceFileInfo, ...], right: tuple[SourceFileInfo, ...]) -> bool:
    if len(left) != len(right):
        return False
    for a, b in zip(left, right):
        if (
            a.relative_path != b.relative_path
            or a.byte_size != b.byte_size
            or a.hub_sha256 != b.hub_sha256
        ):
            return False
    return True


def _hub_file_size(sibling: Any, relative_path: str) -> int:
    size = getattr(sibling, "size", None)
    if size is None:
        lfs = getattr(sibling, "lfs", None)
        size = getattr(lfs, "size", None) if lfs is not None else None
    if size is None:
        raise SourceIdentityError(
            f"Hub metadata has no size for shard {relative_path!r}; "
            "fail-closed verification requires sizes."
        )
    return int(size)


def _hub_lfs_sha256(sibling: Any) -> str | None:
    lfs = getattr(sibling, "lfs", None)
    if lfs is None:
        return None
    sha256 = getattr(lfs, "sha256", None)
    return str(sha256) if sha256 else None


def _resolve_card_license(info: Any) -> str:
    card_data = getattr(info, "card_data", None)
    license_value = getattr(card_data, "license", None) if card_data is not None else None
    if not license_value:
        raise SourceIdentityError(
            "the dataset card metadata exposes no license; the protocol requires "
            "recording the license at the pinned revision."
        )
    return str(license_value)


def _snapshot_card(api: Any, repo_id: str, revision: str, card_path: Path) -> str:
    """Download README.md at the exact revision and copy it to card_path.

    Returns the card file's sha256. An existing card with a different hash at
    the same revision indicates tampering and fails closed.
    """
    from huggingface_hub import hf_hub_download

    downloaded = hf_hub_download(
        repo_id=repo_id, repo_type="dataset", filename="README.md", revision=revision
    )
    digest = hashing.sha256_file(downloaded)
    if card_path.exists():
        existing_digest = hashing.sha256_file(card_path)
        if existing_digest != digest:
            raise SourceIdentityError(
                "dataset_card.md already exists with a different content hash for the "
                f"same revision {revision}; refusing to overwrite (card content is "
                "immutable at a pinned revision)."
            )
    else:
        card_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(downloaded, card_path)
    return digest


def resolve_source(settings: Settings, dataset: Path) -> SourceManifest:
    """Resolve and record the source identity; idempotent for equal revisions."""
    from huggingface_hub import HfApi

    manifest_path = paths.resolved_source_path(dataset)
    if manifest_path.exists():
        existing = SourceManifest.from_dict(jsonlio.read_json(manifest_path))
        existing.validate()
        if settings.data.revision is not None and existing.revision != settings.data.revision:
            raise SourceIdentityError(
                f"resolved_source.json pins revision {existing.revision} but the config "
                f"pins {settings.data.revision}; a different source identity is a new "
                "data build, not an overwrite."
            )
        logger.info("source identity already resolved at revision %s", existing.revision)
        return existing

    api = HfApi()
    requested_revision = settings.data.revision
    try:
        # files_metadata=True is required for sibling sizes and LFS digests;
        # without it the listing carries names only and fail-closed
        # verification has nothing to verify against.
        info = api.dataset_info(
            settings.data.repo_id, revision=requested_revision, files_metadata=True
        )
    except Exception as exc:
        raise SourceIdentityError(
            f"failed to resolve dataset {settings.data.repo_id!r} at "
            f"revision {requested_revision!r}: {exc}"
        ) from exc

    revision = getattr(info, "sha", None)
    if not isinstance(revision, str) or not is_full_commit_sha(revision):
        raise SourceIdentityError(
            f"Hub returned a non-commit revision identifier: {revision!r}."
        )
    if requested_revision is not None and revision != requested_revision:
        raise SourceIdentityError(
            f"Hub resolved revision {revision} but the config pins {requested_revision}."
        )

    prefix = settings.data.source_prefix
    siblings = list(getattr(info, "siblings", None) or [])
    shard_siblings = [
        sibling
        for sibling in siblings
        if sibling.rfilename.startswith(prefix) and sibling.rfilename.endswith(".parquet")
    ]
    if not shard_siblings:
        raise SourceIdentityError(
            f"no parquet shards found under {prefix!r} at revision {revision}."
        )
    shard_siblings.sort(key=lambda sibling: sibling.rfilename)

    files = tuple(
        SourceFileInfo(
            relative_path=sibling.rfilename,
            byte_size=_hub_file_size(sibling, sibling.rfilename),
            hub_sha256=_hub_lfs_sha256(sibling),
        )
        for sibling in shard_siblings
    )

    license_name = _resolve_card_license(info)
    normalized_recorded = settings.data.license.lower().replace("_", "-")
    normalized_hub = license_name.lower().replace("_", "-")
    if normalized_hub != normalized_recorded:
        raise SourceIdentityError(
            f"dataset card license {license_name!r} does not match the configured "
            f"license {settings.data.license!r}."
        )

    card_sha256 = _snapshot_card(
        api, settings.data.repo_id, revision, paths.dataset_card_path(dataset)
    )

    manifest = SourceManifest(
        protocol_name=settings.protocol.name,
        repo_id=settings.data.repo_id,
        dataset_config=settings.data.dataset_config,
        source_prefix=prefix,
        split="train",
        revision=revision,
        license=license_name,
        card_url=settings.data.card_url,
        card_sha256=card_sha256,
        access_date_utc=utc_now_iso(),
        files=files,
        tool_versions=_tool_versions(),
        created_at_utc=utc_now_iso(),
    )
    manifest.validate()
    jsonlio.write_json_atomic(manifest_path, manifest.to_dict())
    logger.info(
        "resolved %s@%s: %d shards, %d bytes",
        settings.data.repo_id,
        revision,
        len(files),
        sum(info.byte_size for info in files),
    )
    return manifest


def load_source_manifest(settings: Settings, dataset: Path) -> SourceManifest:
    """Load and validate the resolved source manifest; fail closed if absent."""
    manifest_path = paths.resolved_source_path(dataset)
    if not manifest_path.exists():
        raise SourceIdentityError(
            f"no resolved source identity at {manifest_path}; run "
            "`moe-bench data resolve-source` first."
        )
    manifest = SourceManifest.from_dict(jsonlio.read_json(manifest_path))
    manifest.validate()
    if manifest.repo_id != settings.data.repo_id:
        raise SourceIdentityError(
            f"resolved source repo {manifest.repo_id!r} does not match config "
            f"{settings.data.repo_id!r}."
        )
    if settings.data.revision is not None and manifest.revision != settings.data.revision:
        raise SourceIdentityError(
            f"resolved source revision {manifest.revision} does not match config "
            f"revision {settings.data.revision}."
        )
    return manifest


def shard_order(manifest: SourceManifest, shard_salt: str) -> list[SourceFileInfo]:
    """Shards in the predeclared deterministic selection order.

    Ascending by ``SHA256(UTF8(shard_salt + NUL + dataset_commit + NUL +
    relative_path))`` digest bytes, ties broken by the UTF-8 relative path
    (dataset protocol section 3).
    """
    ordered = sorted(
        manifest.files,
        key=lambda info: hashing.shard_sort_key(shard_salt, manifest.revision, info.relative_path),
    )
    return ordered


def select_shards(manifest: SourceManifest, shard_salt: str, count: int) -> list[SourceFileInfo]:
    """The first ``count`` shards of the deterministic order."""
    ordered = shard_order(manifest, shard_salt)
    if not 1 <= count <= len(ordered):
        raise SourceIdentityError(
            f"shard count must be between 1 and {len(ordered)}, got {count}."
        )
    return ordered[:count]
