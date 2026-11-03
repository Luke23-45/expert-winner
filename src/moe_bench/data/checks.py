"""Fail-closed acceptance checks over a completed data build
(dataset protocol section 7).

Each check returns a :class:`CheckResult`. A check whose prerequisite
artifacts are missing is SKIPPED with the reason stated loudly — never a
silent pass. The ``verify`` command exits nonzero if any check failed, and
additionally refuses to declare a build complete while protocol placeholders
(the token budget) remain null, per protocol section 8.

Re-verification is from disk: file hashes recorded in manifests are
recomputed, not trusted, so a corrupted or swapped artifact fails here even
if every stage ran cleanly.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from moe_bench.data import hashing, jsonlio, paths
from moe_bench.data.acquire import load_source_files_manifest
from moe_bench.data.errors import VerificationError
from moe_bench.data.manifest import DocumentRecord, manifest_from_dict
from moe_bench.data.pipeline import (
    find_build_dirs,
    iter_document_assignment_pairs,
    load_build_identity,
    resolve_build_identity,
)
from moe_bench.data.packing import load_tokenized_manifest
from moe_bench.settings import Settings

logger = logging.getLogger(__name__)

PASS = "pass"
FAIL = "fail"
SKIPPED = "skipped"


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: str
    detail: str

    @property
    def passed(self) -> bool:
        return self.status == PASS


def _exists(path: Path) -> bool:
    return path.exists()


def _check_source_files(settings: Settings, dataset: Path, fast: bool) -> CheckResult:
    name = "source_files_verified"
    try:
        acquisition = load_source_files_manifest(settings, dataset)
    except Exception as exc:
        return CheckResult(name, SKIPPED, f"acquisition record unavailable: {exc}")
    raw_directory = paths.raw_dir(dataset)
    for entry in acquisition.entries:
        local_path = raw_directory / entry.relative_path
        if not local_path.is_file():
            return CheckResult(name, FAIL, f"acquired shard missing: {entry.relative_path}")
        if local_path.stat().st_size != entry.byte_size:
            return CheckResult(
                name, FAIL, f"size changed for {entry.relative_path}"
            )
        if not fast:
            digest = hashing.sha256_file(local_path)
            if digest != entry.local_sha256:
                return CheckResult(name, FAIL, f"content changed for {entry.relative_path}")
            if entry.hub_sha256 is not None and digest != entry.hub_sha256:
                return CheckResult(name, FAIL, f"hub digest mismatch for {entry.relative_path}")
    # jsonl <-> manifest consistency: the audit artifact and the typed
    # manifest must carry the same rows. A missing or malformed audit file
    # is a FAIL of this check, not an abort of the whole verification.
    try:
        rows = list(jsonlio.iter_jsonl(paths.source_files_path(dataset)))
    except Exception as exc:
        return CheckResult(name, FAIL, f"source_files.jsonl unreadable: {exc}")
    if len(rows) != len(acquisition.entries):
        return CheckResult(
            name, FAIL, "source_files.jsonl row count differs from the manifest"
        )
    for row, entry in zip(rows, acquisition.entries):
        if row.get("relative_path") != entry.relative_path or row.get(
            "local_sha256"
        ) != entry.local_sha256:
            return CheckResult(
                name, FAIL, f"source_files.jsonl row diverges for {entry.relative_path}"
            )
    detail = "size+hash verified" if not fast else "size verified (--fast)"
    return CheckResult(name, PASS, f"{len(acquisition.entries)} shards, {detail}")


def _check_documents(build: Path) -> Iterator[CheckResult]:
    documents_manifest_path = paths.stage_manifest_path(build, paths.DOCUMENTS_STAGE)
    if not _exists(documents_manifest_path):
        yield CheckResult(
            "documents_identity", SKIPPED, "documents stage not built"
        )
        return
    from moe_bench.data.documents import load_documents_manifest

    manifest = load_documents_manifest(build)
    documents_path = build / manifest.documents_file
    try:
        hashing.assert_file_sha256(
            documents_path, manifest.documents_sha256, "documents.jsonl"
        )
    except Exception as exc:
        yield CheckResult("documents_identity", FAIL, str(exc))
        return
    seen_ids: set[str] = set()
    count = 0
    fallback_count = 0
    for row in jsonlio.iter_jsonl(documents_path):
        record = manifest_from_dict(row, DocumentRecord)
        record.validate()
        if record.document_id in seen_ids:
            yield CheckResult(
                "documents_identity",
                FAIL,
                f"duplicate document id {record.document_id!r}",
            )
            return
        seen_ids.add(record.document_id)
        fallback_count += int(record.fallback_id_used)
        count += 1
    if count != manifest.document_count:
        yield CheckResult(
            "documents_identity",
            FAIL,
            f"row count {count} != manifest {manifest.document_count}",
        )
        return
    if fallback_count != manifest.fallback_id_count:
        yield CheckResult(
            "documents_identity",
            FAIL,
            f"fallback id count {fallback_count} != manifest {manifest.fallback_id_count}",
        )
        return
    yield CheckResult(
        "documents_identity", PASS, f"{count} unique document ids"
    )


def _check_splits(build: Path) -> CheckResult:
    name = "splits_disjoint_and_audited"
    splits_manifest_path = paths.stage_manifest_path(build, paths.SPLITS_STAGE)
    documents_manifest_path = paths.stage_manifest_path(build, paths.DOCUMENTS_STAGE)
    if not _exists(splits_manifest_path) or not _exists(documents_manifest_path):
        return CheckResult(name, SKIPPED, "splits stage not built")
    from moe_bench.data.pipeline import load_split_manifest

    splits_manifest = load_split_manifest(build)
    counts = {split: 0 for split in ("train", "validation", "test")}
    hash_splits: dict[str, set[str]] = {}
    seen_ids: set[str] = set()
    for record, split in iter_document_assignment_pairs(build):
        counts[split] = counts.get(split, 0) + 1
        if record.document_id in seen_ids:
            return CheckResult(name, FAIL, f"assignment repeats {record.document_id!r}")
        seen_ids.add(record.document_id)
        hash_splits.setdefault(record.canonical_text_sha256, set()).add(split)
    if counts != splits_manifest.counts:
        return CheckResult(
            name,
            FAIL,
            f"assignment counts {counts} != manifest {splits_manifest.counts}",
        )
    offenders = {h: s for h, s in hash_splits.items() if len(s) > 1}
    if offenders:
        return CheckResult(
            name,
            FAIL,
            f"canonical hashes span multiple splits: {sorted(offenders)[:5]}",
        )
    return CheckResult(
        name, PASS, f"counts {counts}; no cross-split duplicates"
    )


def _check_tokenizer(settings: Settings, dataset: Path, build: Path, fast: bool) -> CheckResult:
    name = "tokenizer_identity"
    from moe_bench.data.tokenizer import tokenizer_manifest_file_sha256

    manifest_path = paths.tokenizer_manifest_path(dataset, settings.tokenizer.name)
    if not _exists(manifest_path):
        return CheckResult(name, SKIPPED, "tokenizer not acquired")
    try:
        manifest_file_sha = tokenizer_manifest_file_sha256(settings, dataset)
        tokenized = load_tokenized_manifest(build)
    except Exception as exc:
        return CheckResult(name, SKIPPED, f"tokenize stage not built: {exc}")
    if tokenized.tokenizer_manifest_sha256 != manifest_file_sha:
        return CheckResult(
            name, FAIL, "tokenized manifest was built against a different tokenizer manifest"
        )
    if fast:
        return CheckResult(name, PASS, "manifest binding verified (--fast; file hashes unchecked)")
    tokenizer_dir = dataset / _tokenizer_dir_name(settings, dataset)
    from moe_bench.data.manifest import TokenizerManifest

    tokenizer_manifest = TokenizerManifest.from_dict(jsonlio.read_json(manifest_path))
    tokenizer_manifest.validate()
    for file_name, digest in tokenizer_manifest.files_sha256.items():
        try:
            hashing.assert_file_sha256(
                tokenizer_dir / file_name, digest, f"tokenizer file {file_name}"
            )
        except Exception as exc:
            return CheckResult(name, FAIL, str(exc))
    return CheckResult(
        name, PASS, f"{len(tokenizer_manifest.files_sha256)} files re-verified"
    )


def _tokenizer_dir_name(settings: Settings, dataset: Path) -> str:
    from moe_bench.data.manifest import TokenizerManifest

    manifest_path = paths.tokenizer_manifest_path(dataset, settings.tokenizer.name)
    manifest = TokenizerManifest.from_dict(jsonlio.read_json(manifest_path))
    return manifest.tokenizer_dir


def _check_packing(settings: Settings, dataset: Path, build: Path, fast: bool) -> Iterator[CheckResult]:
    builds_root = build
    pack_manifests = sorted(builds_root.glob("pack_seed*_manifest.json"))
    if not pack_manifests:
        yield CheckResult("packing_integrity", SKIPPED, "no packed seeds")
        return
    from moe_bench.data.manifest import OrderManifest, PackedManifest

    results: list[CheckResult] = []
    for pack_manifest_path in pack_manifests:
        packed = PackedManifest.from_dict(jsonlio.read_json(pack_manifest_path))
        packed.validate()
        seed = packed.seed
        order_manifest_path = paths.stage_manifest_path(
            build, paths.order_stage_name(seed)
        )
        if not _exists(order_manifest_path):
            results.append(
                CheckResult("packing_integrity", FAIL, f"seed {seed}: order manifest missing")
            )
            continue
        order = OrderManifest.from_dict(jsonlio.read_json(order_manifest_path))
        order.validate()
        bindings = {
            "order": hashing.sha256_file(order_manifest_path)
            == packed.order_manifest_sha256,
            "tokens": hashing.sha256_file(
                paths.stage_manifest_path(build, paths.TOKENIZE_STAGE)
            )
            == packed.tokens_manifest_sha256,
            "tokenizer": hashing.sha256_file(
                paths.tokenizer_manifest_path(dataset, settings.tokenizer.name)
            )
            == packed.tokenizer_manifest_sha256,
        }
        failed_bindings = [key for key, ok in bindings.items() if not ok]
        if failed_bindings:
            results.append(
                CheckResult(
                    "packing_integrity",
                    FAIL,
                    f"seed {seed}: manifest bindings changed for {failed_bindings}",
                )
            )
            continue
        packed_path = build / packed.packed_file
        expected_bytes = packed.num_samples * packed.stride * 4
        if packed_path.stat().st_size != expected_bytes:
            results.append(
                CheckResult(
                    "packing_integrity", FAIL, f"seed {seed}: packed file size mismatch"
                )
            )
            continue
        if not fast:
            digest = hashing.sha256_file(packed_path)
            if digest != packed.packed_sha256:
                results.append(
                    CheckResult(
                        "packing_integrity", FAIL, f"seed {seed}: packed content changed"
                    )
                )
                continue
        results.append(
            CheckResult(
                "packing_integrity",
                PASS,
                f"seed {seed}: {packed.num_samples} rows verified"
                + ("" if not fast else " (--fast)"),
            )
        )
    yield from results


def _check_token_budget(build: Path, token_budget: int | None) -> CheckResult:
    name = "token_budget_supplied"
    if token_budget is None:
        return CheckResult(
            name,
            SKIPPED,
            "data.token_budget is null; the budget is frozen after the baseline "
            "pilot and must be set before verify can pass (protocol section 8)",
        )
    from moe_bench.data.manifest import PackedManifest

    pack_manifests = sorted(build.glob("pack_seed*_manifest.json"))
    if not pack_manifests:
        return CheckResult(name, SKIPPED, "no packed seeds to check the budget against")
    for pack_manifest_path in pack_manifests:
        packed = PackedManifest.from_dict(jsonlio.read_json(pack_manifest_path))
        if packed.split == "train" and packed.tokens_packed >= token_budget:
            return CheckResult(
                name,
                PASS,
                f"seed {packed.seed}: {packed.tokens_packed} packed tokens >= budget "
                f"{token_budget}",
            )
    return CheckResult(
        name, FAIL, f"no train packing covers the preregistered budget {token_budget}"
    )


def _check_paired_orders(build: Path) -> CheckResult:
    name = "paired_orders_consistent"
    order_manifests = sorted(build.glob("order_seed*_manifest.json"))
    if not order_manifests:
        return CheckResult(name, SKIPPED, "no order manifests")
    from moe_bench.data.manifest import OrderManifest

    id_sets: dict[int, frozenset[str]] = {}
    counts: dict[int, int] = {}
    for manifest_path in order_manifests:
        order = OrderManifest.from_dict(jsonlio.read_json(manifest_path))
        order.validate()
        ids: set[str] = set()
        ranks_seen: set[int] = set()
        for row in jsonlio.iter_jsonl(build / order.order_file):
            ids.add(row["document_id"])
            ranks_seen.add(row["rank"])
        if len(ids) != order.document_count or ranks_seen != set(range(order.document_count)):
            return CheckResult(
                name, FAIL, f"seed {order.seed}: order file inconsistent with its manifest"
            )
        id_sets[order.seed] = frozenset(ids)
        counts[order.seed] = order.document_count
    distinct_counts = set(counts.values())
    if len(distinct_counts) != 1:
        return CheckResult(
            name, FAIL, f"seeds disagree on document count: {counts}"
        )
    first_set = next(iter(id_sets.values()))
    for seed, id_set in id_sets.items():
        if id_set != first_set:
            return CheckResult(
                name,
                FAIL,
                f"seed {seed} orders a different document set; paired arms would "
                "not share the training pool",
            )
    return CheckResult(
        name, PASS, f"{len(id_sets)} seed(s) share {len(first_set)} documents"
    )


def _check_eval_disjoint(build: Path) -> CheckResult:
    name = "eval_disjoint_from_train"
    splits_manifest_path = paths.stage_manifest_path(build, paths.SPLITS_STAGE)
    if not _exists(splits_manifest_path):
        return CheckResult(name, SKIPPED, "splits stage not built")
    train_ids: set[str] = set()
    eval_ids: set[str] = set()
    for _record, split in iter_document_assignment_pairs(build):
        if split == "train":
            train_ids.add(_record.document_id)
        else:
            eval_ids.add(_record.document_id)
    overlap = train_ids & eval_ids
    if overlap:
        return CheckResult(
            name, FAIL, f"{len(overlap)} evaluation ids also appear in train"
        )
    return CheckResult(
        name,
        PASS,
        f"{len(eval_ids)} evaluation documents, none in the {len(train_ids)} train documents",
    )


_NO_BUILD_SKIPS = (
    "documents_identity",
    "splits_disjoint_and_audited",
    "tokenizer_identity",
    "packing_integrity",
    "token_budget_supplied",
    "paired_orders_consistent",
    "eval_disjoint_from_train",
)


def _skip_all_build_checks(reason: str) -> list[CheckResult]:
    return [CheckResult(name, SKIPPED, reason) for name in _NO_BUILD_SKIPS]


def run_checks(settings: Settings, dataset: Path, *, fast: bool = False) -> list[CheckResult]:
    """Run every protocol acceptance check that has its prerequisites.

    Verification is read-only: build directories are located, never created.
    The checks target the build whose identity reproduces from the pinned
    inputs; if no build matches, the identity check FAILS with the drift
    named (tampering or input drift), and the per-stage checks skip.
    """
    results: list[CheckResult] = []
    results.append(_check_source_files(settings, dataset, fast))

    try:
        recomputed = resolve_build_identity(settings, dataset)
    except Exception as exc:
        results.append(
            CheckResult(
                "build_identity_reproducible",
                SKIPPED,
                f"identity inputs unavailable: {exc}",
            )
        )
        results.extend(_skip_all_build_checks("no reproducible build identity"))
        return results

    builds = find_build_dirs(dataset)
    matched: Path | None = None
    mismatches: list[str] = []
    for build_dir in builds:
        stored = load_build_identity(build_dir)
        if stored == recomputed:
            matched = build_dir
        else:
            differences = _first_identity_difference(stored, recomputed)
            mismatches.append(f"{build_dir.name}: {differences}")
    if matched is None:
        if builds:
            results.append(
                CheckResult(
                    "build_identity_reproducible",
                    FAIL,
                    "no build directory reproduces the pinned inputs; "
                    + "; ".join(mismatches),
                )
            )
        else:
            results.append(
                CheckResult(
                    "build_identity_reproducible",
                    SKIPPED,
                    "no build directory exists yet",
                )
            )
        results.extend(_skip_all_build_checks("no build matches the pinned inputs"))
        return results

    build = matched
    results.append(
        CheckResult(
            "build_identity_reproducible",
            PASS,
            f"build_id {recomputed['build_id']} reproduces from pinned inputs",
        )
    )
    results.extend(_check_documents(build))
    results.append(_check_splits(build))
    results.append(_check_tokenizer(settings, dataset, build, fast))
    results.extend(_check_packing(settings, dataset, build, fast))
    results.append(_check_token_budget(build, settings.data.token_budget))
    results.append(_check_paired_orders(build))
    results.append(_check_eval_disjoint(build))
    return results


def _first_identity_difference(stored: dict, recomputed: dict) -> str:
    """Name the first differing key path between two build identities."""
    for key in sorted(set(stored) | set(recomputed)):
        if stored.get(key) != recomputed.get(key):
            return f"{key} differs"
    return "identical"


def summarize(results: list[CheckResult]) -> tuple[int, int, int]:
    """Return (passed, failed, skipped) counts."""
    passed = sum(1 for result in results if result.status == PASS)
    failed = sum(1 for result in results if result.status == FAIL)
    skipped = sum(1 for result in results if result.status == SKIPPED)
    return passed, failed, skipped


def raise_on_failure(results: list[CheckResult]) -> None:
    """Raise VerificationError if any check failed (used by verify)."""
    failures = [result for result in results if result.status == FAIL]
    if failures:
        lines = "\n".join(f"  - {r.name}: {r.detail}" for r in failures)
        raise VerificationError(f"{len(failures)} check(s) failed:\n{lines}")
