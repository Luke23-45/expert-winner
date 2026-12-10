"""Stage orchestration: build identity, stage gates, and manifest persistence.

The actual stage logic lives in the sibling modules (documents, splits,
ordering, tokenizer, packing); this module owns the machinery around it:

* **Build identity.** A build is identified by a deterministic digest of the
  protocol, the pinned source and tokenizer revisions, the acquisition
  record, and the frozen rule parameters. The digest is the build directory
  name; a build directory records its identity and refuses to run under a
  different one.
* **Stage gates.** A stage writes a ``.pending`` marker at start and its
  manifest at the end. A surviving marker means the previous attempt crashed
  mid-stage; the build directory must be removed and the build rerun.
  Manifests are never overwritten.
* **Manifest persistence.** Stage functions return typed manifests; this
  module writes them atomically to ``<stage>_manifest.json``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from moe_bench.data import hashing, jsonlio, paths
from moe_bench.data.acquire import load_source_files_manifest
from moe_bench.data.documents import build_documents, load_documents_manifest
from moe_bench.data.errors import BuildStateError, DataProtocolError
from moe_bench.data.manifest import (
    DocumentRecord,
    DocumentsManifest,
    OrderManifest,
    PackedManifest,
    SplitManifest,
    TokenizedManifest,
    manifest_from_dict,
)
from moe_bench.data.ordering import build_order
from moe_bench.data.packing import pack_split, tokenize_build
from moe_bench.data.source import load_source_manifest
from moe_bench.data.splits import assign_splits
from moe_bench.data.subset import build_documents_from_subset
from moe_bench.settings import Settings

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# build identity
# ---------------------------------------------------------------------------


def resolve_build_identity(settings: Settings, dataset: Path) -> dict[str, Any]:
    """Deterministic identity payload for a build directory.

    Requires the Gate 0 source identity, an acquisition record, and a
    tokenizer manifest: the identity binds everything a downstream consumer
    must know to trust the build.
    """
    source = load_source_manifest(settings, dataset)
    acquisition = load_source_files_manifest(settings, dataset)
    if source.revision != acquisition.revision:
        raise DataProtocolError(
            f"source revision {source.revision} differs from acquisition revision "
            f"{acquisition.revision}."
        )
    tokenizer_manifest_path = paths.tokenizer_manifest_path(
        dataset, settings.tokenizer.name
    )
    if not tokenizer_manifest_path.exists():
        raise DataProtocolError(
            "no tokenizer manifest; run `moe-bench data acquire-tokenizer` before "
            "starting a build."
        )
    identity: dict[str, Any] = {
        "protocol": {"name": settings.protocol.name, "version": settings.protocol.version},
        "dataset": {
            "repo_id": source.repo_id,
            "dataset_config": source.dataset_config,
            "source_prefix": source.source_prefix,
            "revision": source.revision,
        },
        "acquisition_manifest_sha256": hashing.sha256_file(
            paths.raw_dir(dataset) / "source_files_manifest.json"
        ),
        "tokenizer": {
            "repo_id": settings.tokenizer.repo_id,
            "name": settings.tokenizer.name,
            "manifest_sha256": hashing.sha256_file(tokenizer_manifest_path),
        },
        "rules": {
            "salts": {
                "shard": settings.data.salts.shard,
                "split": settings.data.salts.split,
                "order": settings.data.salts.order,
            },
            "split_fractions": {
                "train_max": settings.data.split_fractions.train_max,
                "validation_max": settings.data.split_fractions.validation_max,
            },
            "sequence_length": settings.data.sequence_length,
            "eod_appended": settings.data.eod_appended,
            "dedup_policy": settings.data.dedup_policy,
        },
    }
    identity["build_id"] = hashing.sha256_text(
        jsonlio.dumps_json_canonical(identity)
    )[:16]
    return identity


def ensure_build_dir(settings: Settings, dataset: Path) -> Path:
    """Return this build's directory, creating it (once) if needed."""
    identity = resolve_build_identity(settings, dataset)
    build = paths.build_dir(dataset, identity["build_id"])
    identity_path = paths.build_identity_path(build)
    if build.exists():
        stored = jsonlio.read_json(identity_path)
        if stored != identity:
            raise BuildStateError(
                f"build directory {build} exists with a different identity; "
                "builds are immutable. Rebuild under the new identity instead."
            )
        return build
    build.mkdir(parents=True)
    jsonlio.write_json_atomic(identity_path, identity)
    logger.info("created build %s", build)
    return build


def find_build_dirs(dataset: Path) -> list[Path]:
    """List existing build directories (read-only; no creation).

    Used by the verification layer, which must never mutate the tree it is
    verifying: a build directory exists iff it carries an identity file.
    """
    builds_root = paths.builds_dir(dataset)
    if not builds_root.is_dir():
        return []
    return sorted(
        entry
        for entry in builds_root.iterdir()
        if entry.is_dir() and paths.build_identity_path(entry).exists()
    )


# ---------------------------------------------------------------------------
# stage gates and persistence
# ---------------------------------------------------------------------------


def _gate_stage(build: Path, stage: str) -> None:
    pending = paths.stage_pending_path(build, stage)
    if pending.exists():
        raise BuildStateError(
            f"stage {stage!r} has a pending marker from a crashed run at {build}; "
            "remove the build directory and rerun the build."
        )
    manifest_path = paths.stage_manifest_path(build, stage)
    if manifest_path.exists():
        raise BuildStateError(
            f"stage {stage!r} is already built at {manifest_path}; builds are immutable."
        )


def _run_stage(
    build: Path,
    stage: str,
    work: Callable[[], Any],
) -> Any:
    """Run one stage under its gate, persisting the returned manifest."""
    _gate_stage(build, stage)
    pending = paths.stage_pending_path(build, stage)
    pending.write_text("pending\n", encoding="utf-8")
    try:
        manifest = work()
        jsonlio.write_json_atomic(paths.stage_manifest_path(build, stage), manifest.to_dict())
    finally:
        if pending.exists():
            pending.unlink()
    return manifest


# ---------------------------------------------------------------------------
# stage entry points (used by the CLI)
# ---------------------------------------------------------------------------


def stage_build_documents(
    settings: Settings,
    dataset: Path,
    subset_manifest: str | Path | None = None,
) -> DocumentsManifest:
    """Build documents from the full acquisition, or from a verified subset.

    ``subset_manifest`` is the path to a subset's ``subset_manifest.json``
    (or the subset directory holding it); when given, the subset adapter
    verifies the subset by SHA-256 and builds from it instead of the raw
    shards, under the same stage gate and manifest persistence.
    """
    build = ensure_build_dir(settings, dataset)
    if subset_manifest is not None:
        return _run_stage(
            build,
            paths.DOCUMENTS_STAGE,
            lambda: build_documents_from_subset(
                settings, dataset, build, subset_manifest
            ),
        )
    return _run_stage(
        build, paths.DOCUMENTS_STAGE, lambda: build_documents(settings, dataset, build)
    )


def stage_assign_splits(settings: Settings, dataset: Path) -> SplitManifest:
    build = ensure_build_dir(settings, dataset)
    return _run_stage(build, paths.SPLITS_STAGE, lambda: assign_splits(settings, dataset, build))


def stage_build_order(settings: Settings, dataset: Path, seed: int) -> OrderManifest:
    build = ensure_build_dir(settings, dataset)
    return _run_stage(
        build,
        paths.order_stage_name(seed),
        lambda: build_order(settings, dataset, build, seed),
    )


def stage_tokenize(
    settings: Settings, dataset: Path, *, tokenizer: Any = None
) -> TokenizedManifest:
    build = ensure_build_dir(settings, dataset)
    return _run_stage(
        build,
        paths.TOKENIZE_STAGE,
        lambda: tokenize_build(settings, dataset, build, tokenizer=tokenizer),
    )


def stage_pack(settings: Settings, dataset: Path, seed: int) -> PackedManifest:
    build = ensure_build_dir(settings, dataset)
    return _run_stage(
        build,
        paths.pack_stage_name(seed),
        lambda: pack_split(settings, dataset, build, seed),
    )


# ---------------------------------------------------------------------------
# planning aid (non-authoritative)
# ---------------------------------------------------------------------------


def plan_shard_supply(
    settings: Settings, dataset: Path, token_budget: int | None
) -> dict[str, Any]:
    """Report the token supply of acquired shards in deterministic order.

    Token counts come from FineWeb's GPT-2 ``token_count`` column and are
    PLANNING metadata only (dataset protocol section 1); authoritative counts
    are produced by ``tokenize`` with the pinned model tokenizer. The
    recommendation assumes one model token per GPT-2 token and exists purely
    to size an acquisition; it is never written into any manifest.
    """
    from moe_bench.data.acquire import load_source_files_manifest
    from moe_bench.data.source import load_source_manifest, shard_order

    source = load_source_manifest(settings, dataset)
    acquisition = load_source_files_manifest(settings, dataset)
    acquired = {entry.relative_path for entry in acquisition.entries}
    ordered = [
        info for info in shard_order(source, settings.data.salts.shard)
        if info.relative_path in acquired
    ]
    raw_directory = paths.raw_dir(dataset)
    shards: list[dict[str, Any]] = []
    cumulative = 0
    for info in ordered:
        table = pq.read_table(
            raw_directory / info.relative_path, columns=[settings.data.token_count_field]
        )
        shard_tokens = int(sum(table.column(0).to_pylist()))
        cumulative += shard_tokens
        shards.append(
            {
                "relative_path": info.relative_path,
                "byte_size": info.byte_size,
                "nominal_gpt2_tokens": shard_tokens,
                "cumulative_nominal_gpt2_tokens": cumulative,
            }
        )
    recommendation: dict[str, Any] | None = None
    if token_budget is not None:
        needed = 0
        for shard in shards:
            needed += 1
            if shard["cumulative_nominal_gpt2_tokens"] >= token_budget:
                break
        enough = needed <= len(shards) and shards[needed - 1][
            "cumulative_nominal_gpt2_tokens"
        ] >= token_budget
        recommendation = {
            "shards_needed_nominal": needed if enough else None,
            "sufficient_from_acquired": enough,
            "note": "nominal GPT-2-based estimate; extend acquisition and rerun "
            "tokenize for authoritative counts",
        }
    return {
        "note": "planning aid only; FineWeb token_count is GPT-2-based and never "
        "authoritative (dataset protocol section 1)",
        "acquired_shards": len(acquired),
        "pool_shards": len(source.files),
        "shards": shards,
        "recommendation": recommendation,
    }


# ---------------------------------------------------------------------------
# verification helpers shared with checks
# ---------------------------------------------------------------------------


def iter_document_assignment_pairs(build: Path):
    """Yield (DocumentRecord, split) in file order; verifies file hashes."""
    documents_manifest = load_documents_manifest(build)
    documents_path = build / documents_manifest.documents_file
    hashing.assert_file_sha256(
        documents_path, documents_manifest.documents_sha256, "documents.jsonl"
    )
    splits_manifest = SplitManifest.from_dict(
        jsonlio.read_json(paths.stage_manifest_path(build, paths.SPLITS_STAGE))
    )
    splits_manifest.validate()
    assignment_path = build / splits_manifest.assignment_file
    hashing.assert_file_sha256(
        assignment_path, splits_manifest.assignment_sha256, "split_assignment.jsonl"
    )
    assignments = jsonlio.iter_jsonl(assignment_path)
    for row in jsonlio.iter_jsonl(documents_path):
        assignment = next(assignments, None)
        if assignment is None:
            raise DataProtocolError("split_assignment.jsonl is shorter than documents.jsonl.")
        if assignment["document_id"] != row["document_id"]:
            raise DataProtocolError(
                "split_assignment.jsonl is not aligned with documents.jsonl at "
                f"{row['document_id']!r}."
            )
        record = manifest_from_dict(row, DocumentRecord)
        record.validate()
        yield record, assignment["split"]


def load_split_manifest(build: Path) -> SplitManifest:
    manifest = SplitManifest.from_dict(
        jsonlio.read_json(paths.stage_manifest_path(build, paths.SPLITS_STAGE))
    )
    manifest.validate()
    return manifest


def load_build_identity(build: Path) -> dict[str, Any]:
    return jsonlio.read_json(paths.build_identity_path(build))
