"""Operator CLI for moe-bench.

argparse with a ``main(argv) -> int`` exit-code convention (PhaseForge
pattern): 0 on success, 1 on any :class:`MoebenchError` (printed to stderr),
2 on usage errors (argparse). Configuration comes from the Hydra tree via
``moe_bench.settings.load_settings``; ``--set section.key=value`` passes
 Hydra overrides through for one-off pinning (e.g.
``--set data.revision=<40-hex>``).
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence

from moe_bench import __version__
from moe_bench.bench.protocol import CONFIRMATORY_SEEDS, DEV_SEED, PLAN_KINDS
from moe_bench.data import acquire, checks, paths, pipeline, source
from moe_bench.data import tokenizer as tokenizer_mod
from moe_bench.data.errors import MoebenchError
from moe_bench.settings import DATASET_GROUPS, Settings, dataset_overrides, load_settings

logger = logging.getLogger(__name__)


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    """Attach the common flags to a leaf subparser.

    Defaults use ``argparse.SUPPRESS`` so the attribute is only set when the
    user passes the flag after the subcommand; otherwise the top-level value
    (or ``None``) survives. argparse routes everything after the subcommand
    name to the leaf parser, so the flags must exist there too.
    """
    parser.add_argument(
        "--data-root",
        default=argparse.SUPPRESS,
        help="data root directory (default: $MOE_BENCH_DATA_DIR or ./data)",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=argparse.SUPPRESS,
        metavar="KEY=VALUE",
        help="Hydra config override, repeatable (e.g. --set data.revision=<sha>)",
    )
    parser.add_argument(
        "--dataset",
        default=argparse.SUPPRESS,
        choices=sorted(DATASET_GROUPS),
        help="dataset selection: named config-group pair (default: fineweb). "
        "Applied before --set, so explicit --set overrides still win.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="moe-bench",
        description=(
            "Clean-room real-workload benchmark for requested vs admitted MoE "
            "routing feedback. The `data` subcommand implements the pinned "
            "FineWeb dataset protocol."
        ),
    )
    parser.add_argument("--version", action="version", version=f"moe-bench {__version__}")
    parser.add_argument(
        "--data-root",
        default=None,
        help="data root directory (default: $MOE_BENCH_DATA_DIR or ./data)",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    data_parser = subparsers.add_parser("data", help="pinned FineWeb data build stages")
    data_sub = data_parser.add_subparsers(dest="data_command", required=True)

    resolve = data_sub.add_parser(
        "resolve-source", help="Gate 0: resolve and record the dataset commit + listing"
    )
    resolve.add_argument(
        "--revision",
        default=None,
        help="pin a specific full 40-char commit (default: current default branch)",
    )
    _add_common_args(resolve)

    plan = data_sub.add_parser(
        "plan", help="report acquired-shard token supply (planning aid, non-authoritative)"
    )
    plan.add_argument("--token-budget", type=int, default=None)
    _add_common_args(plan)

    acquire = data_sub.add_parser("acquire", help="download and verify shards")
    mode = acquire.add_mutually_exclusive_group(required=True)
    mode.add_argument("--shards", type=int, help="first N shards of the deterministic order")
    mode.add_argument("--all", action="store_true", help="acquire the complete pool")
    _add_common_args(acquire)

    acquire_tokenizer = data_sub.add_parser(
        "acquire-tokenizer", help="download and hash the pinned tokenizer files"
    )
    acquire_tokenizer.add_argument("--revision", default=None)
    _add_common_args(acquire_tokenizer)

    seed_smoke = data_sub.add_parser(
        "seed-smoke", help="build the local smoke dataset tree (no network)"
    )
    seed_smoke.add_argument(
        "--pages-dir",
        default=None,
        help="smoke pages directory (default: auto-found smoke_data/pages)",
    )
    seed_smoke.add_argument(
        "--repin",
        action="store_true",
        help="re-pin the smoke revisions and regenerate the canonical "
        "tokenizer files from the current pages (no build; commit the "
        "pages + tokenizer files + yaml edits together)",
    )
    seed_smoke.add_argument(
        "--force",
        action="store_true",
        help="rebuild an existing smoke dataset tree (deletes it first)",
    )
    _add_common_args(seed_smoke)

    smoke_run = data_sub.add_parser(
        "smoke-run",
        help="one-command CPU gate for the smoke dataset: seed, build, "
        "tokenize, order, pack, verify, export (always rebuilds from "
        "scratch; the dataset is tiny)",
    )
    smoke_run.add_argument(
        "--pages-dir",
        default=None,
        help="smoke pages directory (default: auto-found smoke_data/pages)",
    )
    smoke_run.add_argument(
        "--seed", type=int, default=17, help="order/pack seed (default 17)"
    )
    smoke_run.add_argument(
        "--export-dir",
        default=None,
        help="export directory (default: <data-root>/exports)",
    )
    _add_common_args(smoke_run)

    build_documents = data_sub.add_parser(
        "build-documents", help="IDs, canonical text, dedup"
    )
    build_documents.add_argument(
        "--subset-manifest",
        default=None,
        metavar="PATH",
        help="build documents from a verified FineWeb subset instead of the "
        "full acquisition: path to the subset's subset_manifest.json (or "
        "the subset directory holding it). The subset parquet files are "
        "verified by SHA-256 before any row is read.",
    )
    _add_common_args(build_documents)

    assign_splits = data_sub.add_parser(
        "assign-splits", help="salted document-hash split assignment"
    )
    _add_common_args(assign_splits)

    tokenize = data_sub.add_parser("tokenize", help="tokenize all retained documents once")
    _add_common_args(tokenize)

    build_order = data_sub.add_parser("build-order", help="per-seed document order")
    build_order.add_argument("--seed", type=int, action="append", required=True)
    _add_common_args(build_order)

    pack = data_sub.add_parser("pack", help="materialize packed rows for a seed")
    pack.add_argument("--seed", type=int, action="append", required=True)
    _add_common_args(pack)

    verify = data_sub.add_parser("verify", help="run the protocol acceptance checks")
    verify.add_argument(
        "--fast", action="store_true", help="skip full content re-hashing (sizes only)"
    )
    verify.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="exit 0 while the token budget is still unfrozen (other failures still exit 1)",
    )
    _add_common_args(verify)

    replay_parser = subparsers.add_parser(
        "replay", help="Track A: formal gauge replay over saved router scores"
    )
    replay_sub = replay_parser.add_subparsers(dest="replay_command", required=True)

    replay_run = replay_sub.add_parser(
        "run", help="run paired formal-controller arms over a scores directory"
    )
    replay_run.add_argument("--scores", required=True, help="scores directory (manifest + blocks)")
    replay_run.add_argument("--out", required=True, help="fresh output directory (immutable)")
    replay_run.add_argument("--top-k", type=int, default=2)
    replay_run.add_argument("--eta", type=float, default=0.05)
    replay_run.add_argument("--gamma", type=float, default=1.0)
    replay_run.add_argument("--delta", type=float, default=0.0)
    replay_run.add_argument(
        "--capacity-factor", type=float, default=0.75,
        help="uniform integer capacity floor(factor*K*T/E); 0.75 = protocol stress cell",
    )
    replay_run.add_argument(
        "--arms", default="requested,admitted", help="comma-separated subset of requested,admitted"
    )
    replay_run.add_argument("--max-steps", type=int, default=None, help="smoke-run step limit")

    replay_analyze = replay_sub.add_parser(
        "analyze", help="paired-effect analysis and report for a completed run"
    )
    replay_analyze.add_argument("--run-dir", required=True)
    replay_analyze.add_argument("--bootstrap", type=int, default=10000)
    replay_analyze.add_argument("--seed", type=int, default=0)

    export_parser = subparsers.add_parser(
        "export", help="Track B: export frozen builds to Megatron indexed datasets"
    )
    export_sub = export_parser.add_subparsers(dest="export_command", required=True)

    export_megatron = export_sub.add_parser(
        "megatron", help="export one split as a Megatron MMap prefix (.bin/.idx)"
    )
    export_megatron.add_argument(
        "--split", required=True, choices=["train", "validation", "test"]
    )
    export_megatron.add_argument(
        "--out-prefix", required=True, help="output path stem; <prefix>.bin/.idx are written"
    )
    export_megatron.add_argument(
        "--build-id", default=None, help="build to export (required when several exist)"
    )
    export_megatron.add_argument(
        "--max-docs", type=int, default=None, help="smoke-truncate the export (recorded as such)"
    )
    _add_common_args(export_megatron)

    export_verify = export_sub.add_parser(
        "verify", help="re-verify an exported prefix from disk"
    )
    export_verify.add_argument("--prefix", required=True, help="the path stem that was exported")
    export_verify.add_argument("--fast", action="store_true", help="skip content re-hashing")

    bench_parser = subparsers.add_parser(
        "bench", help="Track B: experiment bench (plan / preflight / launch / analyze)"
    )
    bench_sub = bench_parser.add_subparsers(dest="bench_command", required=True)

    bench_plan = bench_sub.add_parser(
        "plan",
        help="expand the versioned JSON protocol source into a reviewable run plan",
    )
    bench_plan.add_argument("--out", required=True, help="plan.json path (immutable once written)")
    bench_plan.add_argument(
        "--seeds",
        default=None,
        help="comma-separated seeds (default: the frozen confirmatory "
        f"set {','.join(str(seed) for seed in CONFIRMATORY_SEEDS)}, or "
        f"{DEV_SEED} for --plan-kind dev)",
    )
    bench_plan.add_argument(
        "--plan-kind",
        default="confirmatory",
        choices=list(PLAN_KINDS),
        help="confirmatory (default) or explicitly marked dev plan "
        f"(seed {DEV_SEED} only, never complete)",
    )
    bench_plan.add_argument(
        "--arms", default=None,
        help="comma-separated arm ids (default: ungated arms from source protocol JSON)",
    )
    bench_plan.add_argument("--capacities", default=None,
                            help="comma-separated capacities (default: source protocol JSON)")
    bench_plan.add_argument("--token-budget", type=int, default=None)
    bench_plan.add_argument("--data-manifest-sha", default=None)
    bench_plan.add_argument(
        "--gate-arm",
        action="append",
        default=[],
        help="record a method-admission gate as passed; requires matching "
        "--gate-evidence (a bare gate declaration is refused)",
    )
    bench_plan.add_argument(
        "--gate-evidence",
        action="append",
        default=[],
        metavar="ARM=PATH.json",
        help="passed gate-evidence JSON for a gated arm (seed-999 smoke "
        "checklist, all capacities, distinct evidence refs)",
    )
    _add_common_args(bench_plan)

    bench_preflight = bench_sub.add_parser(
        "preflight", help="run the preflight gates against a plan"
    )
    bench_preflight.add_argument("--plan", required=True)
    bench_preflight.add_argument("--megatron-root", default=None)
    bench_preflight.add_argument("--nproc", type=int, default=None)
    bench_preflight.add_argument("--export-prefix", action="append", default=[])
    bench_preflight.add_argument(
        "--require-cuda", action="store_true", help="fail when CUDA is unavailable"
    )
    bench_preflight.add_argument(
        "--require-complete-plan",
        action="store_true",
        help="fail while the plan still has unfrozen values",
    )
    bench_preflight.add_argument(
        "--allow-skipped",
        action="store_true",
        help="dev mode: allow loud skips (off-training-box runs)",
    )

    bench_launch = bench_sub.add_parser(
        "launch", help="launch one plan cell (argv-only command after '--')"
    )
    bench_launch.add_argument("--plan", required=True)
    bench_launch.add_argument("--cell-id", required=True)
    bench_launch.add_argument("--out-root", required=True)
    bench_launch.add_argument("--timeout-s", type=float, default=None)
    bench_launch.add_argument(
        "launch_command", nargs=argparse.REMAINDER,
        help="the exact argv, after a '--' separator",
    )

    bench_analyze = bench_sub.add_parser(
        "analyze", help="paired-seed analysis over completed runs"
    )
    bench_analyze.add_argument("--plan", required=True)
    bench_analyze.add_argument("--run-root", required=True)
    bench_analyze.add_argument("--out-dir", default=None)

    def _add_launch_args(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--plan", required=True)
        parser.add_argument("--cell-id", required=True)
        parser.add_argument("--megatron-root", required=True)
        parser.add_argument("--megatron-script", default=None)
        parser.add_argument("--nproc-per-node", type=int, required=True)
        parser.add_argument("--device-ids", default=None, help="e.g. 0,1,2")
        parser.add_argument("--data-train", required=True)
        parser.add_argument("--data-valid", required=True)
        parser.add_argument("--data-test", default=None, help="dev plans only; confirmatory launches reject a test prefix (Step 4)")
        parser.add_argument("--tokenizer-dir", required=True)
        parser.add_argument(
            "--extra-arg",
            action="append",
            default=[],
            help=(
                "additional Megatron flags: none allowed (strict "
                "allowlist is empty; builder emits the full frozen "
                "config); every flag is refused"
            ),
        )
        parser.add_argument(
            "--scope", default="global", choices=["global", "local"],
            help="controller aggregation scope (local is a labeled secondary factor)",
        )
        parser.add_argument(
            "--allow-incomplete",
            action="store_true",
            help="dev smoke: allow an incomplete plan (never the primary stress cell)",
        )

    bench_build_command = bench_sub.add_parser(
        "build-command",
        help="compose the torchrun argv + adapter env for one cell (review only)",
    )
    _add_launch_args(bench_build_command)

    bench_launch_megatron = bench_sub.add_parser(
        "launch-megatron", help="build and launch one cell on the training box"
    )
    _add_launch_args(bench_launch_megatron)
    bench_launch_megatron.add_argument("--out-root", required=True)
    bench_launch_megatron.add_argument("--timeout-s", type=float, default=None)

    bench_sweep = bench_sub.add_parser(
        "sweep",
        help="preview or sequentially run selected cells with resume and attempt tracking",
    )
    bench_sweep.add_argument("--plan", required=True)
    bench_sweep.add_argument("--out-root", required=True)
    bench_sweep.add_argument("--megatron-root", required=True)
    bench_sweep.add_argument("--megatron-script", default=None)
    bench_sweep.add_argument("--nproc-per-node", type=int, required=True)
    bench_sweep.add_argument("--device-ids", default=None, help="e.g. 0,1,2")
    bench_sweep.add_argument("--data-train", required=True)
    bench_sweep.add_argument("--data-valid", required=True)
    bench_sweep.add_argument("--data-test", default=None, help="dev plans only; confirmatory sweeps reject a test prefix (Step 4)")
    bench_sweep.add_argument("--tokenizer-dir", required=True)
    bench_sweep.add_argument(
        "--extra-arg",
        action="append",
        default=[],
        help="additional Megatron flags (owned/denied flags are refused)",
    )
    bench_sweep.add_argument(
        "--scope", default="global", choices=["global", "local"],
        help="controller aggregation scope (local is a labeled secondary factor)",
    )
    bench_sweep.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="dev smoke: allow an incomplete plan (never the primary stress cell)",
    )
    bench_sweep.add_argument("--arms", default=None, help="comma-separated plan arm ids")
    bench_sweep.add_argument(
        "--capacities", default=None, help="comma-separated plan capacity names"
    )
    bench_sweep.add_argument("--seeds", default=None, help="comma-separated plan seeds")
    bench_sweep.add_argument(
        "--expect-cells", type=int, default=None,
        help="fail closed unless selection expands to this many cells",
    )
    bench_sweep.add_argument("--timeout-s", type=float, default=None)
    bench_sweep.add_argument(
        "--continue-on-error", action="store_true",
        help="record a failed cell and continue to later cells",
    )
    bench_sweep.add_argument(
        "--dry-run", action="store_true",
        help="print the full selected command manifest without creating run outputs",
    )
    bench_sweep.add_argument(
        "--no-progress", action="store_true",
        help=(
            "disable live progress (step/loss/ETA lines, heartbeats, "
            "failure tails); logs and results are unchanged"
        ),
    )

    bench_timing = bench_sub.add_parser(
        "timing",
        help=(
            "run non-evidence timing-only mini-runs for session scheduling "
            "(never gate or confirmatory evidence)"
        ),
    )
    bench_timing.add_argument("--plan", required=True, help="seed-999 dev plan")
    bench_timing.add_argument("--out-root", required=True)
    bench_timing.add_argument("--megatron-root", required=True)
    bench_timing.add_argument("--megatron-script", default=None)
    bench_timing.add_argument("--data-train", required=True)
    bench_timing.add_argument("--data-valid", required=True)
    bench_timing.add_argument("--tokenizer-dir", required=True)
    bench_timing.add_argument(
        "--phase",
        required=True,
        choices=["pilot", "matrix", "sentinel"],
        help="pilot extremes, full arm x capacity matrix, or seed sentinels",
    )
    bench_timing.add_argument(
        "--steps",
        type=int,
        default=None,
        help="optimizer steps per timing run (default: pilot 15, matrix/sentinel 10)",
    )
    bench_timing.add_argument("--warmup-steps", type=int, default=2)
    bench_timing.add_argument("--timeout-s", type=float, default=None)
    bench_timing.add_argument(
        "--dry-run",
        action="store_true",
        help="print the timing manifest and exact argv/env diffs; create nothing",
    )

    bench_timing_summary = bench_sub.add_parser(
        "timing-summary",
        help="aggregate completed non-evidence timing roots into scheduling bounds",
    )
    bench_timing_summary.add_argument(
        "--out-root",
        action="append",
        required=True,
        help="timing phase root; repeat for pilot/matrix/sentinel",
    )
    bench_timing_summary.add_argument(
        "--eval-allowance-s-per-cell", type=float, default=None
    )
    bench_timing_summary.add_argument("--session-overhead-s", type=float, default=None)
    bench_timing_summary.add_argument(
        "--session-budget-s", type=float, default=5.0 * 3600.0
    )
    bench_timing_summary.add_argument(
        "--required-spare-s", type=float, default=30.0 * 60.0
    )
    return parser


def _print_plan(report: dict) -> None:
    print(report["note"])
    print(
        f"acquired {report['acquired_shards']} of {report['pool_shards']} pool shards"
    )
    for shard in report["shards"]:
        print(
            f"  {shard['relative_path']}: {shard['nominal_gpt2_tokens']} nominal tokens "
            f"(cumulative {shard['cumulative_nominal_gpt2_tokens']})"
        )
    recommendation = report["recommendation"]
    if recommendation is not None:
        print(f"recommendation: {recommendation}")


def _run_verify(
    settings: Settings, dataset, *, fast: bool, allow_incomplete: bool
) -> int:
    results = checks.run_checks(settings, dataset, fast=fast)
    for result in results:
        marker = {"pass": "PASS", "fail": "FAIL", "skipped": "SKIP"}[result.status]
        print(f"[{marker}] {result.name}: {result.detail}")
    passed, failed, skipped = checks.summarize(results)
    print(f"checks: {passed} passed, {failed} failed, {skipped} skipped")
    if failed:
        return 1
    budget_frozen = settings.data.token_budget is not None
    if not budget_frozen and not allow_incomplete:
        print(
            "INCOMPLETE: data.token_budget is not frozen; the manifest is not "
            "complete while a placeholder remains (dataset protocol section 8). "
            "Pass --allow-incomplete for interim verification."
        )
        return 1
    return 0


def _dispatch_replay(args: argparse.Namespace) -> int:
    from pathlib import Path

    from moe_bench.replay import ReplayParams, analyze_replay_run, run_replay

    if args.replay_command == "run":
        params = ReplayParams(
            top_k=args.top_k,
            eta=args.eta,
            gamma=args.gamma,
            delta=args.delta,
            capacity_factor=args.capacity_factor,
        )
        arms = tuple(item.strip() for item in args.arms.split(",") if item.strip())
        summary = run_replay(
            Path(args.scores),
            Path(args.out),
            params,
            arms=arms,
            max_steps=args.max_steps,
        )
        print(
            f"replay: {summary['steps_executed']} steps, arms {list(summary['arms'])}, "
            f"realized c={summary['realized_capacity_ratio']:.4f}"
        )
        return 0
    if args.replay_command == "analyze":
        analysis = analyze_replay_run(
            Path(args.run_dir), bootstrap_replicates=args.bootstrap, seed=args.seed
        )
        paired = analysis["paired_effect"]
        if paired.get("status") == "ok":
            line = f"paired effect {paired['effect']:.6f} ({paired['label']})"
            if "interval_95" in paired:
                lower, upper = paired["interval_95"]
                line += f", 95% CI [{lower:.6f}, {upper:.6f}]"
            print(line)
        control = analysis["no_drop_control"]
        print(f"no-drop control: {control['status']} — {control['detail']}")
        print(f"report: {Path(args.run_dir) / 'report.md'}")
        return 0
    raise MoebenchError(f"unknown replay command {args.replay_command!r}.")


def _dispatch_export(args: argparse.Namespace) -> int:
    from pathlib import Path

    from moe_bench.data import paths as data_paths
    from moe_bench.export.megatron import export_split, resolve_build_dir, verify_export

    if args.export_command == "megatron":
        settings = _settings_for_data_command(args)
        dataset = data_paths.dataset_dir(
            data_paths.resolve_data_root(args.data_root), settings.data.name
        )
        build = resolve_build_dir(settings, dataset, args.build_id)
        manifest = export_split(
            settings,
            dataset,
            build,
            args.split,
            Path(args.out_prefix),
            max_documents=args.max_docs,
        )
        print(
            f"exported {manifest.split}: {manifest.sequence_count} sequences, "
            f"{manifest.token_total} tokens -> {manifest.prefix}.bin/.idx "
            f"(build {manifest.build_id}"
            + (", SMOKE-TRUNCATED" if manifest.smoke_truncated else "")
            + ")"
        )
        return 0
    if args.export_command == "verify":
        report = verify_export(Path(args.prefix), fast=args.fast)
        print(
            f"verified {report['split']}: {report['sequence_count']} sequences, "
            f"{report['token_total']} tokens ({report['verified']})"
            + (" [SMOKE-TRUNCATED]" if report["smoke_truncated"] else "")
        )
        return 0
    raise MoebenchError(f"unknown export command {args.export_command!r}.")


def _dispatch_bench(args: argparse.Namespace) -> int:
    from pathlib import Path

    from moe_bench.bench.analysis import analyze_plan
    from moe_bench.bench.launcher import (
        STATE_SUCCEEDED,
        launch,
        prepare_run_dir,
    )
    from moe_bench.bench.preflight import gate, run_preflight
    from moe_bench.bench.protocol import default_protocol, load_plan, write_plan

    if args.bench_command == "plan":
        # The bench protocol is built from explicit flags, not the Hydra
        # tree: silently dropping --set here would hide a typo'd override.
        if getattr(args, "set", None):
            raise MoebenchError(
                "bench plan does not consume Hydra overrides (--set); pass the "
                "values as explicit flags (--token-budget, --data-manifest-sha)."
            )
        # --dataset is a real flag, not an override: it binds the plan to
        # one built dataset by recording that build's identity hash.
        # It needs exactly one build; with several, pass --data-manifest-sha.
        from moe_bench.data import hashing

        data_manifest_sha = args.data_manifest_sha
        dataset_name = getattr(args, "dataset", None)
        build_name = None
        if dataset_name is not None:
            if data_manifest_sha is not None:
                raise MoebenchError(
                    "pass either --dataset or --data-manifest-sha, not both."
                )
            plan_settings = load_settings(dataset_overrides(dataset_name))
            plan_dataset = paths.dataset_dir(
                paths.resolve_data_root(args.data_root), plan_settings.data.name
            )
            builds = pipeline.find_build_dirs(plan_dataset)
            if not builds:
                raise MoebenchError(
                    f"no builds for dataset {dataset_name!r} under "
                    f"{plan_dataset}; build it first."
                )
            if len(builds) > 1:
                raise MoebenchError(
                    f"multiple builds for dataset {dataset_name!r}: "
                    f"{[b.name for b in builds]}; pass --data-manifest-sha "
                    "explicitly."
                )
            build_name = builds[0].name
            data_manifest_sha = hashing.sha256_file(
                paths.build_identity_path(builds[0])
            )
        seeds = (
            tuple(int(item) for item in args.seeds.split(",") if item.strip())
            if args.seeds is not None
            else None
        )
        arms = (
            tuple(item.strip() for item in args.arms.split(",") if item.strip())
            if args.arms is not None
            else None
        )
        capacities = (
            tuple(item.strip() for item in args.capacities.split(",") if item.strip())
            if args.capacities is not None
            else None
        )
        gate_evidence = {}
        for item in args.gate_evidence:
            arm_id, sep, evidence_path = item.partition("=")
            if not sep or not arm_id or not evidence_path:
                raise MoebenchError(
                    f"--gate-evidence must be ARM=PATH.json, got {item!r}."
                )
            from moe_bench.data import jsonlio as _jsonlio

            gate_evidence[arm_id] = _jsonlio.read_json(Path(evidence_path))
        protocol = default_protocol(
            seeds=seeds,
            plan_kind=args.plan_kind,
            arm_ids=arms,
            capacity_names=capacities,
            token_budget=args.token_budget,
            data_manifest_sha256=data_manifest_sha,
            gated_arms=tuple(args.gate_arm),
            gate_evidence=gate_evidence,
        )
        plan = write_plan(protocol, Path(args.out))
        print(
            f"plan written: {plan['cell_count']} cells "
            f"({plan['plan_kind']} plan, "
            f"{'complete' if protocol.complete else 'INCOMPLETE — frozen values missing'})"
        )
        source = plan.get("protocol_source")
        if source is not None:
            print(f"protocol source: {source['name']} (sha256 {source['sha256']})")
        if dataset_name is not None:
            print(
                f"data manifest: dataset {dataset_name}, build {build_name}, "
                f"sha {data_manifest_sha}"
            )
        return 0

    if args.bench_command == "preflight":
        plan = load_plan(args.plan)
        # The adapter records the compatibility patch (Phase 4b); pass
        # it, or preflight rejects the very patched state the launcher
        # requires (it previously passed nothing, so any patched
        # checkout failed this gate).
        from moe_bench.bench.adapters.patch import (
            COMBINED_PATCH_SHA256,
            PATCHED_RELATIVE_PATHS,
        )

        results = run_preflight(
            plan=plan,
            megatron_root=Path(args.megatron_root) if args.megatron_root else None,
            allowed_patch_paths=list(PATCHED_RELATIVE_PATHS),
            patch_sha256=COMBINED_PATCH_SHA256,
            required_gpus=args.nproc,
            export_prefixes=[Path(item) for item in args.export_prefix],
            require_complete_plan=args.require_complete_plan,
        )
        for result in results:
            marker = {"pass": "PASS", "fail": "FAIL", "skipped": "SKIP"}[result.status]
            print(f"[{marker}] {result.name}: {result.detail}")
        gate(results, allow_skipped=args.allow_skipped)
        print("preflight gate: passed")
        return 0

    if args.bench_command == "launch":
        plan = load_plan(args.plan)
        cell_ids = {cell["cell_id"] for cell in plan["cells"]}
        if args.cell_id not in cell_ids:
            raise MoebenchError(
                f"cell {args.cell_id!r} is not in the plan; review plan.json for cell ids."
            )
        command = list(args.launch_command)
        if command and command[0] == "--":
            command = command[1:]
        run_dir = prepare_run_dir(Path(args.out_root), args.cell_id, plan)
        state = launch(
            command,
            run_dir,
            timeout_s=args.timeout_s,
        )
        print(f"run {args.cell_id}: {state['state']} (exit={state['exit_code']})")
        return 0 if state["state"] == STATE_SUCCEEDED else 1

    if args.bench_command in ("build-command", "launch-megatron", "sweep"):
        import json as json_module
        from pathlib import Path

        from moe_bench.bench.launch_builder import (
            LaunchConfig,
            build_and_launch,
            build_run_command,
        )
        from moe_bench.bench.protocol import load_plan

        sitecustomize_dir = (
            Path(__file__).resolve().parent
            / "bench" / "adapters" / "sitecustomize"
        )
        config = LaunchConfig(
            megatron_root=Path(args.megatron_root),
            megatron_script=(
                Path(args.megatron_script) if args.megatron_script else None
            ),
            nproc_per_node=args.nproc_per_node,
            device_ids=args.device_ids,
            data_train_prefix=Path(args.data_train),
            data_valid_prefix=Path(args.data_valid),
            data_test_prefix=Path(args.data_test) if args.data_test else None,
            tokenizer_dir=Path(args.tokenizer_dir),
            sitecustomize_dir=sitecustomize_dir,
            extra_args=tuple(args.extra_arg),
            scope=args.scope,
            allow_incomplete_plan=args.allow_incomplete,
        )
        if args.bench_command == "sweep":
            from moe_bench.bench.sweep import run_sweep

            result = run_sweep(
                Path(args.plan),
                Path(args.out_root),
                config,
                arms=args.arms,
                capacities=args.capacities,
                seeds=args.seeds,
                expected_cells=args.expect_cells,
                timeout_s=args.timeout_s,
                continue_on_error=args.continue_on_error,
                dry_run=args.dry_run,
                progress=not args.no_progress,
            )
            if result["dry_run"]:
                print(json_module.dumps(result["manifest"], indent=2, sort_keys=True))
                print(f"dry-run: {len(result['commands'])} cells; no run outputs created")
                return 0
            if not result.get("progress"):
                # With progress on, preflight was already printed live.
                for gate_result in result["preflight"]:
                    print(
                        f"[{gate_result['status'].upper()}] {gate_result['name']}: "
                        f"{gate_result['detail']}"
                    )
            print(f"OUT_ROOT={result['out_root']}")
            for warning in result.get("warnings", []):
                print(warning)
            if result.get("forked"):
                print(
                    f"forked v{result['parent_version']} -> "
                    f"v{result['version']} reason={result['fork_reason']} "
                    f"changed_fields={result['changed_fields']}"
                )
            for item in result["results"]:
                suffix = f" ({item['failure']})" if item.get("failure") else ""
                print(f"{item['cell_id']}: {item['status']} at {item['run_dir']}{suffix}")
            failed = any(
                item["status"] not in ("SUCCEEDED", "SKIPPED_SUCCEEDED")
                for item in result["results"]
            )
            incomplete = len(result["results"]) != result["expected_cells"]
            print(f"sweep registry: {result['registry']}")
            print(f"OUT_ROOT={result['out_root']}")
            return 1 if failed or incomplete else 0
        if args.bench_command == "build-command":
            plan = load_plan(args.plan)
            command = build_run_command(plan, args.cell_id, config)
            print(json_module.dumps(command, indent=2, sort_keys=True))
            return 0
        result = build_and_launch(
            Path(args.plan),
            args.cell_id,
            config,
            Path(args.out_root),
            timeout_s=args.timeout_s,
        )
        print(f"run {args.cell_id}: {result['state']['state']} at {result['run_dir']}")
        return 0 if result["state"]["state"] == "SUCCEEDED" else 1

    if args.bench_command == "timing":
        import json as json_module
        from pathlib import Path

        from moe_bench.bench.launch_builder import LaunchConfig
        from moe_bench.bench.timing import run_timing_phase

        sitecustomize_dir = (
            Path(__file__).resolve().parent
            / "bench" / "adapters" / "sitecustomize"
        )
        config = LaunchConfig(
            megatron_root=Path(args.megatron_root),
            megatron_script=(
                Path(args.megatron_script) if args.megatron_script else None
            ),
            nproc_per_node=1,
            device_ids=None,
            data_train_prefix=Path(args.data_train),
            data_valid_prefix=Path(args.data_valid),
            data_test_prefix=None,
            tokenizer_dir=Path(args.tokenizer_dir),
            sitecustomize_dir=sitecustomize_dir,
            extra_args=(),
            scope="global",
            allow_incomplete_plan=True,
        )
        result = run_timing_phase(
            Path(args.plan),
            Path(args.out_root),
            config,
            phase=args.phase,
            steps=args.steps,
            warmup_steps=args.warmup_steps,
            timeout_s=args.timeout_s,
            dry_run=args.dry_run,
        )
        if result["dry_run"]:
            print(json_module.dumps(result["manifest"], indent=2, sort_keys=True))
            print(
                f"dry-run: {len(result['commands'])} timing runs; "
                "no run outputs created; non-evidence only"
            )
            return 0
        for gate_result in result["preflight"]:
            print(
                f"[{gate_result['status'].upper()}] {gate_result['name']}: "
                f"{gate_result['detail']}"
            )
        for item in result["results"]:
            suffix = f" ({item['failure']})" if item.get("failure") else ""
            stats = item.get("primary_step_stats")
            timing_text = (
                f" median={stats['median_s']:.3f}s/step "
                f"p90={stats['p90_s']:.3f}s/step"
                if stats
                else ""
            )
            print(
                f"{item['run_id']}: {item['status']} at {item['run_dir']}"
                f"{timing_text}{suffix}"
            )
        print(f"timing registry: {result['registry']}")
        print(
            "timing summary: "
            f"{args.out_root}/timing_summary.json (non-evidence only)"
        )
        failed = any(
            item["status"] not in ("SUCCEEDED", "SKIPPED_SUCCEEDED")
            for item in result["results"]
        )
        incomplete = len(result["results"]) != result["expected_runs"]
        return 1 if failed or incomplete else 0

    if args.bench_command == "timing-summary":
        import json as json_module
        from pathlib import Path

        from moe_bench.bench.timing import summarize_timing_roots

        summary = summarize_timing_roots(
            [Path(item) for item in args.out_root],
            eval_allowance_s_per_cell=args.eval_allowance_s_per_cell,
            session_overhead_s=args.session_overhead_s,
            session_budget_s=args.session_budget_s,
            required_spare_s=args.required_spare_s,
        )
        print(json_module.dumps(summary, indent=2, sort_keys=True))
        return 0

    if args.bench_command == "analyze":
        analysis = analyze_plan(
            Path(args.plan),
            Path(args.run_root),
            out_dir=Path(args.out_dir) if args.out_dir else None,
        )
        primary = analysis["primary_contrast"]["effect"]
        if primary["status"] == "ok":
            lower, upper = primary["interval_95"]
            # Primary outcome is requested-TV (M2 - M3 at cf 0.75);
            # Δ_NLL is only the secondary preservation contrast.
            print(
                f"primary Δ_TV: {primary['mean_effect']:.6f} over {primary['n']} "
                f"paired seeds, 95% CI [{lower:.6f}, {upper:.6f}] "
                f"[{analysis['primary_contrast'].get('status_label', 'unknown')}]"
            )
        else:
            print(f"primary contrast: {primary['detail']}")
        print(f"run inventory: {analysis['run_inventory']}")
        return 0

    raise MoebenchError(f"unknown bench command {args.bench_command!r}.")


def _settings_for_data_command(args: argparse.Namespace) -> Settings:
    """Settings for data/export leaves: --dataset groups first, --set last.

    Dataset groups are applied before user --set overrides so an
    explicit --set pin still wins over the dataset default.
    """
    overrides = []
    dataset = getattr(args, "dataset", None)
    if dataset is not None:
        overrides.extend(dataset_overrides(dataset))
    overrides.extend(list(getattr(args, "set", None) or []))
    return load_settings(overrides)


def _require_hub_dataset(settings: Settings, command: str, repo_id: str) -> None:
    """Fail closed for Hub leaves on a local dataset (no Hub to talk to)."""
    if repo_id.startswith("local/"):
        raise MoebenchError(
            f"`data {command}` needs a Hub dataset, but the selected dataset "
            f"is local ({repo_id!r}); for smoke, use `data seed-smoke` instead."
        )


def _dispatch(args: argparse.Namespace) -> int:
    if args.command == "replay":
        return _dispatch_replay(args)
    if args.command == "export":
        return _dispatch_export(args)
    if args.command == "bench":
        return _dispatch_bench(args)
    # SUPPRESS defaults on the leaf parsers mean their values only exist when
    # the user passed the flag after the subcommand; the top-level parser
    # always sets args.data_root, so the merged value is already correct.
    command = args.data_command
    if command == "seed-smoke":
        # The leaf implies smoke: it builds the smoke tree even without an
        # explicit --dataset, and refuses any other --dataset value.
        from pathlib import Path

        from moe_bench.data.smoke import source as smoke_source

        requested = getattr(args, "dataset", None)
        if requested is not None and requested != "smoke":
            raise MoebenchError(
                f"seed-smoke only builds the smoke dataset, "
                f"not --dataset {requested!r}."
            )
        pages_dir = smoke_source.find_pages_dir(
            Path(args.pages_dir) if args.pages_dir else None
        )
        if args.repin:
            report = smoke_source.repin_configs(pages_dir)
            print(
                "re-pinned smoke data revision: "
                f"{report['data']['old']} -> {report['data']['new']}"
            )
            print(
                "re-pinned smoke tokenizer revision: "
                f"{report['tokenizer']['old']} -> {report['tokenizer']['new']}"
            )
            print("regenerated canonical tokenizer files:")
            for path in report["tokenizer_files"]:
                print(f"  {path}")
            print(
                f"documents: {report['documents']} "
                "(commit the pages + tokenizer files + yaml edits together; "
                "no tree built)"
            )
            return 0
        settings = load_settings(
            dataset_overrides("smoke")
            + list(getattr(args, "set", None) or [])
        )
        dataset = paths.dataset_dir(
            paths.resolve_data_root(args.data_root), settings.data.name
        )
        summary = smoke_source.seed_dataset(
            settings, dataset, pages_dir, force=args.force
        )
        print(f"seeded smoke dataset at {summary['dataset']}")
        print(
            f"  documents: {summary['documents']}, words: {summary['words']}, "
            f"vocab: {summary['vocab_size']}"
        )
        print(f"  data revision: {summary['data_revision']}")
        print(f"  tokenizer revision: {summary['tokenizer_revision']}")
        return 0
    if command == "smoke-run":
        # The one-command CPU gate for the smoke dataset. The leaf
        # implies smoke (like seed-smoke) and always rebuilds from
        # scratch: the dataset is tiny, so rebuilding is cheaper than
        # reasoning about stale stages. Bench plan / preflight /
        # training are separate steps (see docs/guides/smoke-bench-howto.md)
        # and are printed, not run, here.
        from pathlib import Path

        from moe_bench.data.smoke import source as smoke_source
        from moe_bench.export.megatron import export_split, verify_export

        requested = getattr(args, "dataset", None)
        if requested is not None and requested != "smoke":
            raise MoebenchError(
                f"smoke-run only runs the smoke dataset, "
                f"not --dataset {requested!r}."
            )
        pages_dir = smoke_source.find_pages_dir(
            Path(args.pages_dir) if args.pages_dir else None
        )
        settings = load_settings(
            dataset_overrides("smoke")
            + list(getattr(args, "set", None) or [])
        )
        data_root = paths.resolve_data_root(args.data_root)
        dataset = paths.dataset_dir(data_root, settings.data.name)
        summary = smoke_source.seed_dataset(settings, dataset, pages_dir, force=True)
        pipeline.stage_build_documents(settings, dataset)
        split_manifest = pipeline.stage_assign_splits(settings, dataset)
        token_manifest = pipeline.stage_tokenize(settings, dataset)
        pipeline.stage_build_order(settings, dataset, args.seed)
        pack_manifest = pipeline.stage_pack(settings, dataset, args.seed)
        verify_code = _run_verify(
            settings, dataset, fast=False, allow_incomplete=True
        )
        if verify_code != 0:
            raise MoebenchError("smoke run checks failed; see the report above.")
        export_dir = (
            Path(args.export_dir) if args.export_dir else data_root / "exports"
        )
        export_dir.mkdir(parents=True, exist_ok=True)
        build = pipeline.ensure_build_dir(settings, dataset)
        exported: dict[str, dict] = {}
        for split, count in sorted(split_manifest.counts.items()):
            if count == 0:
                continue
            prefix = export_dir / f"smoke_{split}"
            for suffix in (".bin", ".idx", ".export_manifest.json"):
                stale = Path(str(prefix) + suffix)
                if stale.exists():
                    stale.unlink()
            export_split(settings, dataset, build, split, prefix)
            exported[split] = verify_export(prefix)
        print(
            f"smoke run complete: {summary['documents']} documents, "
            f"splits {dict(split_manifest.counts)}, "
            f"{token_manifest.total_tokens} tokens, "
            f"{pack_manifest.num_samples} packed rows (seed {args.seed})"
        )
        for split, report in sorted(exported.items()):
            print(
                f"  exported {split}: {report['sequence_count']} sequences, "
                f"{report['token_total']} tokens"
            )
        print("next: bench plan + preflight + training (docs/guides/smoke-bench-howto.md):")
        print(
            "  moe-bench bench plan --dataset smoke --data-root "
            f"{data_root} --out plan-smoke.json --seeds {args.seed} "
            "--capacities disabled,slack_125,nominal_100"
        )
        return 0
    settings = _settings_for_data_command(args)
    dataset = paths.dataset_dir(
        paths.resolve_data_root(args.data_root), settings.data.name
    )

    if command == "resolve-source":
        _require_hub_dataset(settings, command, settings.data.repo_id)
        manifest = source.resolve_source(settings, dataset)
        print(
            f"source identity: {manifest.repo_id}@{manifest.revision} "
            f"({len(manifest.files)} shards, license {manifest.license})"
        )
        return 0
    if command == "plan":
        _print_plan(pipeline.plan_shard_supply(settings, dataset, args.token_budget))
        return 0
    if command == "acquire":
        _require_hub_dataset(settings, command, settings.data.repo_id)
        manifest = acquire.acquire_shards(
            settings,
            dataset,
            shard_count=args.shards,
            acquire_all=args.all,
        )
        print(
            f"verified {len(manifest.entries)} shards, "
            f"{manifest.verified_byte_total} bytes"
        )
        return 0
    if command == "acquire-tokenizer":
        _require_hub_dataset(settings, command, settings.tokenizer.repo_id)
        manifest = tokenizer_mod.acquire_tokenizer(
            settings, dataset, revision_override=args.revision
        )
        print(
            f"tokenizer pinned: {manifest.repo_id}@{manifest.revision} "
            f"(vocab {manifest.vocab_size}, eod {manifest.eod_token_id})"
        )
        return 0
    if command == "build-documents":
        manifest = pipeline.stage_build_documents(
            settings,
            dataset,
            subset_manifest=getattr(args, "subset_manifest", None),
        )
        print(
            f"documents: {manifest.document_count} retained, "
            f"{manifest.discarded_count} duplicates discarded, "
            f"{manifest.empty_text_count} empty"
        )
        return 0
    if command == "assign-splits":
        manifest = pipeline.stage_assign_splits(settings, dataset)
        print(f"split counts: {manifest.counts}")
        return 0
    if command == "tokenize":
        manifest = pipeline.stage_tokenize(settings, dataset)
        print(f"tokenized: {manifest.document_count} documents, {manifest.total_tokens} tokens")
        return 0
    if command == "build-order":
        for seed in args.seed:
            manifest = pipeline.stage_build_order(settings, dataset, seed)
            print(f"order seed {manifest.seed}: {manifest.document_count} documents")
        return 0
    if command == "pack":
        for seed in args.seed:
            manifest = pipeline.stage_pack(settings, dataset, seed)
            print(
                f"packed seed {manifest.seed}: {manifest.num_samples} rows, "
                f"{manifest.tokens_packed} tokens, {manifest.tokens_leftover} leftover"
            )
        return 0
    if command == "verify":
        return _run_verify(
            settings, dataset, fast=args.fast, allow_incomplete=args.allow_incomplete
        )
    raise MoebenchError(f"unknown data command {command!r}.")


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return _dispatch(args)
    except MoebenchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
