"""Run the bench pipeline end to end on CPU with smoke data — and prove it.

This is the command that must pass before any paid GPU run is started.
It exercises, on an ordinary CPU with zero downloads and zero GPU:

    seed (if needed) -> documents -> splits -> tokenize -> order
    -> pack -> Megatron export -> export verification -> protocol checks
    -> analyzer wiring check on synthetic completed runs

What it does NOT prove (stated plainly, so nobody over-reads it):
  * Megatron-LM itself cannot run on this CPU box: there is no Megatron
    checkout here, no CUDA device, and Megatron requires CUDA. The GPU
    adapter wiring is covered instead by the mock-data smoke command
    (see docs/smoke-cpu-run.md) and by the test suite's execute tests.
  * The smoke export validates the indexed format byte-for-byte
    (verify_export + read_index), but a GPU run must use the full
    FineWeb build with the GPT-2 tokenizer: smoke token ids come from
    a word-level vocab and are NOT interchangeable with GPT-2 ids.

The switch between smoke and full data is the data root plus the
pinned revisions. The stages, the export code, and the analysis code
are identical; only the inputs change:

    smoke:  python scripts/smoke_cpu_run.py --data-root ./data-smoke
    full:   moe-bench data resolve-source / acquire / ... --data-root ./data
            (then the same stages, with the pinned FineWeb revisions)

Usage:
    python scripts/smoke_cpu_run.py [--data-root PATH] [--seed N]
                                   [--rebuild] [--no-analyzer-check]
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "experiments" / "megatron_feedback"))

from seed_smoke_data import (  # noqa: E402
    compute_smoke_identities,
    load_smoke_settings,
)
from seed_smoke_data import (  # noqa: E402
    seed as seed_dataset,
)
from smoke_tokenizer import SmokeTokenizer  # noqa: E402

from moe_bench.data import checks, jsonlio, paths, pipeline  # noqa: E402
from moe_bench.data.errors import BuildStateError, ExportError  # noqa: E402
from moe_bench.export.indexed_format import read_index  # noqa: E402
from moe_bench.export.megatron import export_split, verify_export  # noqa: E402

SMOKE_SEED = 17
SMOKE_STEPS = 20


def _run_or_reuse(label: str, fn):
    """Run a pipeline stage, reusing it if this build already has it."""
    try:
        manifest = fn()
        print(f"  [{label}] built")
        return manifest
    except BuildStateError as exc:
        if "already built" in str(exc):
            print(f"  [{label}] reused (already built)")
            return None
        raise


def _split_counts(build: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in jsonlio.iter_jsonl(build / paths.SPLIT_ASSIGNMENT_FILENAME):
        counts[row["split"]] = counts.get(row["split"], 0) + 1
    return counts


def _telemetry_row(step: int, *, requested, admitted, capacity):
    return {
        "step": step,
        "layer": 1,
        "requested_local": requested,
        "admitted_local": admitted,
        "capacity_local": capacity,
        "bias_before": [0.0] * len(admitted),
        "bias_after": [0.0] * len(admitted),
    }


def _analyzer_wiring_check(runs_root: Path) -> tuple[int, list]:
    """Complete 4 synthetic smoke runs and run the REAL analyzer on them.

    This checks the analysis step's wiring only. The telemetry and loss
    lines are synthetic, labeled as such in the report; they are not
    training results and must never be quoted as any.
    """
    from unittest import mock

    from analyze import main as analyze_main

    if runs_root.exists():
        shutil.rmtree(runs_root)
    requested = [2, 2, 0, 2, 1, 1, 0, 0]  # 8 experts, sum 8
    cells = [
        ("seed17_off_requested_global_s20", "disabled", "requested"),
        ("seed17_off_admitted_global_s20", "disabled", "admitted"),
        ("seed17_cf1.0_requested_global_s20", 1.0, "requested"),
        ("seed17_cf1.0_admitted_global_s20", 1.0, "admitted"),
    ]
    for name, capacity_factor, feedback in cells:
        run_dir = runs_root / name
        telemetry_dir = run_dir / "telemetry"
        telemetry_dir.mkdir(parents=True)
        cell = {
            "seed": 17,
            "capacity_factor": capacity_factor,
            "scope": "global",
            "feedback": feedback,
            "top_k": 2,
        }
        (run_dir / "cell.json").write_text(json.dumps(cell), encoding="utf-8")
        capacity = [4] * 8 if capacity_factor != "disabled" else None
        with (telemetry_dir / "rank0_layers.jsonl").open("w", encoding="utf-8") as handle:
            for step in range(SMOKE_STEPS):
                handle.write(
                    json.dumps(
                        _telemetry_row(
                            step,
                            requested=requested,
                            admitted=requested,
                            capacity=capacity,
                        )
                    )
                    + "\n"
                )
        (run_dir / "stdout.log").write_text(
            f"validation loss at iteration {SMOKE_STEPS} on validation set: "
            "lm loss value: 2.5\n",
            encoding="utf-8",
        )
    with mock.patch.object(sys, "argv", ["analyze.py", str(runs_root)]):
        rc = analyze_main()
    checks_path = runs_root / "telemetry_checks.json"
    violations = []
    if checks_path.is_file():
        violations = json.loads(checks_path.read_text(encoding="utf-8"))["violations"]
    return rc, violations


def run(data_root: Path, *, seed: int, rebuild: bool, analyzer_check: bool) -> dict:
    """Seed (if needed) and run every CPU stage. Returns the report dict."""
    _documents, vocab, data_revision, tokenizer_revision = compute_smoke_identities()
    settings = load_smoke_settings(data_revision, tokenizer_revision)
    dataset = paths.dataset_dir(data_root, settings.data.name)
    if rebuild and dataset.exists():
        shutil.rmtree(dataset)
    if not paths.resolved_source_path(dataset).is_file():
        print(f"seeding smoke dataset at {dataset} ...")
        seed_dataset(data_root)
    else:
        print(f"reusing seeded smoke dataset at {dataset}")
    if rebuild:
        builds = paths.builds_dir(dataset)
        if builds.exists():
            shutil.rmtree(builds)
        exports = data_root / "exports"
        if exports.exists():
            shutil.rmtree(exports)

    print("pipeline stages:")
    _run_or_reuse("documents", lambda: pipeline.stage_build_documents(settings, dataset))
    _run_or_reuse("splits", lambda: pipeline.stage_assign_splits(settings, dataset))
    tokenizer = SmokeTokenizer(vocab)
    _run_or_reuse(
        "tokenize",
        lambda: pipeline.stage_tokenize(settings, dataset, tokenizer=tokenizer),
    )
    _run_or_reuse(
        "order", lambda: pipeline.stage_build_order(settings, dataset, seed)
    )
    _run_or_reuse("pack", lambda: pipeline.stage_pack(settings, dataset, seed))
    build = pipeline.ensure_build_dir(settings, dataset)
    print(f"  build: {build.name}")

    counts = _split_counts(build)
    print(f"  split counts: {counts}")

    exports_dir = data_root / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)
    export_reports = {}
    for split, count in sorted(counts.items()):
        if count == 0:
            continue
        prefix = exports_dir / f"smoke_{split}"
        try:
            export_split(settings, dataset, build, split, prefix)
            print(f"  [export {split}] wrote {count} documents")
        except ExportError as exc:
            if "already exist" not in str(exc):
                raise
            print(f"  [export {split}] reused existing prefix")
        report = verify_export(prefix)
        meta = read_index(prefix.with_name(prefix.name + ".idx"))
        export_reports[split] = {
            "documents": count,
            "sequences": report["sequence_count"],
            "tokens": report["token_total"],
            "idx_sequences": meta.sequence_count,
            "idx_tokens": meta.token_total,
        }
        print(f"  [verify {split}] sequences={report['sequence_count']} "
              f"tokens={report['token_total']} (idx agrees: "
              f"{meta.sequence_count}/{meta.token_total})")

    results = checks.run_checks(settings, dataset)
    passed, failed, skipped = checks.summarize(results)
    print(f"  [checks] passed={passed} failed={failed} skipped={skipped}")
    for result in results:
        if result.status == checks.FAIL:
            print(f"    FAIL {result.name}: {result.detail}")

    analyzer_rc = None
    analyzer_violations: list = []
    if analyzer_check:
        analyzer_rc, analyzer_violations = _analyzer_wiring_check(
            data_root / "analyzer-smoke"
        )
        print(f"  [analyzer wiring] rc={analyzer_rc} "
              f"violations={analyzer_violations}")

    report = {
        "data_root": str(data_root),
        "dataset": str(dataset),
        "build_id": build.name,
        "split_counts": counts,
        "exports": export_reports,
        "checks": {"passed": passed, "failed": failed, "skipped": skipped},
        "analyzer_rc": analyzer_rc,
        "analyzer_violations": analyzer_violations,
    }
    if failed != 0:
        raise SystemExit(f"smoke run FAILED: {failed} protocol check(s) failed.")
    if analyzer_check and (analyzer_rc != 0 or analyzer_violations):
        raise SystemExit(
            f"smoke run FAILED: analyzer wiring rc={analyzer_rc} "
            f"violations={analyzer_violations}."
        )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=REPO_ROOT / "data-smoke",
        help="smoke data root (default: <repo>/data-smoke)",
    )
    parser.add_argument("--seed", type=int, default=SMOKE_SEED)
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="delete builds/exports under the dataset and rerun everything",
    )
    parser.add_argument(
        "--no-analyzer-check",
        action="store_true",
        help="skip the analyzer wiring stage",
    )
    args = parser.parse_args(argv)
    try:
        report = run(
            args.data_root,
            seed=args.seed,
            rebuild=args.rebuild,
            analyzer_check=not args.no_analyzer_check,
        )
    except SystemExit as exc:
        if exc.code:
            print(f"error: {exc.code}", file=sys.stderr)
            return 1
        raise
    print()
    print("SMOKE CPU RUN: PASS")
    print(f"  dataset: {report['dataset']}")
    print(f"  build: {report['build_id']}")
    print(f"  splits: {report['split_counts']}")
    for split, info in report["exports"].items():
        print(f"  export {split}: {info['sequences']} sequences, "
              f"{info['tokens']} tokens")
    print(f"  checks: {report['checks']}")
    print("  analyzer wiring: synthetic completed runs only, "
          "not training results")
    print()
    print("switch to full data (GPU path):")
    print("  moe-bench data resolve-source --data-root ./data")
    print("  moe-bench data acquire --data-root ./data  # then tokenizer, "
          "build stages, export")
    print("  (GPU adapter wiring, no data needed: run_matrix.py --data-mode "
          "mock --profile smoke --steps 20 --execute)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
