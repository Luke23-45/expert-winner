"""Paired Track A analysis: mechanism estimand, strata, and report.

Implements the benchmark protocol's primary mechanism estimand (section 6):
run-level mean request-allocation TV deviation from the frozen uniform
target over all replayed steps, compared between the formal requested-
feedback (F-R) and admitted-feedback (F-A) arms on identical score batches.
The paired effect uses the central-claim audit's convention,
``admitted_mean_tv - requested_mean_tv``; positive values favor requested
feedback on this metric.

Uncertainty discipline (protocol sections 6 and 8): steps inside a score
trace are repeated measures, so uncertainty clusters over independent
score-trace blocks (the files of the scores manifest, whose boundaries the
runner recorded). With a single block the estimate is labeled
``descriptive`` — never inferential.

The no-drop negative control (protocol H4, replay analog): when capacity is
generous enough that nothing is dropped, A = R, so both arms must produce
bit-identical telemetry. A failure invalidates the run's pairing.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from moe_bench.data import jsonlio
from moe_bench.data.errors import ReplayError
from moe_bench.replay.replay import (
    REPLAY_MANIFEST_FILENAME,
    SUMMARY_FILENAME,
    TELEMETRY_DIR_NAME,
    load_replay_manifest,
)

logger = logging.getLogger(__name__)

ANALYSIS_FILENAME = "analysis.json"
REPORT_FILENAME = "report.md"


def _load_arm_rows(run_dir: Path, arm: str) -> list[dict]:
    path = run_dir / TELEMETRY_DIR_NAME / f"{arm}.jsonl"
    if not path.exists():
        raise ReplayError(f"no telemetry for arm {arm!r} at {path}.")
    return list(jsonlio.iter_jsonl(path))


def _block_index(summary: dict, steps: int) -> np.ndarray:
    """Map each step to its score-trace block index."""
    boundaries = summary.get("block_boundaries") or []
    if not boundaries:
        return np.zeros(steps, dtype=np.int64)
    edges = np.cumsum([0, *boundaries])
    return np.clip(np.searchsorted(edges, np.arange(steps), side="right") - 1, 0, len(boundaries) - 1)


def _per_arm_metrics(rows: list[dict], top_k: int, tokens: int) -> dict:
    steps = len(rows)
    kt = float(top_k * tokens)
    dropped = sum(int(row["dropped_total"]) for row in rows)
    any_clipped = sum(1 for row in rows if row["clipped_experts"] >= 1)
    two_plus_clipped = sum(1 for row in rows if row["clipped_experts"] >= 2)
    all_saturated = sum(1 for row in rows if row["all_experts_saturated"])
    zero_drop = sum(1 for row in rows if row["dropped_total"] == 0)
    first_change = None
    initial = rows[0]["requested_counts"] if rows else None
    for row in rows:
        if row["requested_counts"] != initial:
            first_change = row["step"]
            break
    return {
        "steps": steps,
        "time_mean_tv_requested": (
            float(np.mean([row["tv_requested"] for row in rows])) if rows else None
        ),
        "fraction_steps_any_expert_clipped": any_clipped / steps if steps else None,
        "fraction_steps_two_plus_experts_clipped": two_plus_clipped / steps if steps else None,
        "fraction_steps_all_experts_saturated": all_saturated / steps if steps else None,
        "fraction_steps_zero_drops": zero_drop / steps if steps else None,
        "fraction_token_assignments_dropped": dropped / (kt * steps) if steps else None,
        "first_request_count_change": first_change,
    }


def _no_drop_control(rows_by_arm: dict[str, list[dict]], top_k: int, tokens: int) -> dict:
    arms = sorted(rows_by_arm)
    if len(arms) != 2:
        return {"status": "not_applicable", "detail": "paired control needs both arms"}
    any_drops = any(
        int(row["dropped_total"]) > 0 for rows in rows_by_arm.values() for row in rows
    )
    if any_drops:
        return {
            "status": "not_applicable",
            "detail": "capacity dropped assignments; the no-drop identity is "
            "exercised by a capacity>=1 control run",
        }
    first, second = (rows_by_arm[arm] for arm in arms)
    if len(first) != len(second):
        return {"status": "fail", "detail": "arms disagree on step count"}
    for row_a, row_b in zip(first, second):
        if (
            row_a["step"] != row_b["step"]
            or row_a["requested_counts"] != row_b["requested_counts"]
            or row_a["admitted_counts"] != row_b["admitted_counts"]
            or row_a["pressure_after"] != row_b["pressure_after"]
        ):
            return {
                "status": "fail",
                "detail": f"arms diverge at step {row_a['step']} despite zero drops",
            }
    return {
        "status": "pass",
        "detail": f"identical trajectories over {len(first)} steps with zero drops",
    }


def _paired_effect(
    rows_by_arm: dict[str, list[dict]],
    block_index: np.ndarray,
    n_blocks: int,
    *,
    bootstrap_replicates: int,
    seed: int,
) -> dict:
    arms = sorted(rows_by_arm)
    if len(arms) != 2:
        return {
            "status": "not_applicable",
            "detail": "paired effect needs both arms",
            "label": None,
        }
    first, second = (rows_by_arm[arm] for arm in arms)
    if len(first) != len(second):
        return {"status": "fail", "detail": "arms disagree on step count", "label": None}
    tv = {
        arm: np.array([row["tv_requested"] for row in rows_by_arm[arm]], dtype=np.float64)
        for arm in arms
    }
    # admitted_minus_requested: positive favors requested feedback.
    per_step_diff = tv["requested"] - tv["admitted"]
    requested_mean = float(tv["requested"].mean())
    admitted_mean = float(tv["admitted"].mean())
    effect = admitted_mean - requested_mean

    result: dict = {
        "convention": "admitted_mean_tv_minus_requested_mean_tv; positive favors requested",
        "requested_mean_tv": requested_mean,
        "admitted_mean_tv": admitted_mean,
        "effect": effect,
    }
    if n_blocks < 2:
        result["status"] = "ok"
        result["label"] = "descriptive"
        result["detail"] = (
            "single score-trace block; protocol section 6 labels single-source "
            "Track A estimates descriptive, not inferential"
        )
        return result

    block_means_requested = np.array(
        [tv["requested"][block_index == b].mean() for b in range(n_blocks)]
    )
    block_means_admitted = np.array(
        [tv["admitted"][block_index == b].mean() for b in range(n_blocks)]
    )
    block_diffs = block_means_admitted - block_means_requested
    rng = np.random.default_rng(seed)
    n = len(block_diffs)
    # Cluster bootstrap over blocks, vectorized: one index matrix of
    # (replicates, blocks) instead of a Python loop.
    draws = rng.integers(0, n, size=(bootstrap_replicates, n))
    replicates = block_diffs[draws].mean(axis=1)
    lower, upper = np.percentile(replicates, [2.5, 97.5])
    result["status"] = "ok"
    result["label"] = "cluster-bootstrap-over-blocks"
    result["blocks"] = n
    result["interval_95"] = [float(lower), float(upper)]
    result["bootstrap_replicates"] = bootstrap_replicates
    result["seed"] = seed
    return result


def analyze_replay_run(
    run_dir: Path,
    *,
    bootstrap_replicates: int = 10000,
    seed: int = 0,
) -> dict:
    """Analyze a completed replay run; writes analysis.json and report.md.

    Refuses to overwrite an existing analysis: reruns go to a fresh run
    directory (the analysis is versioned with the run it interprets).
    """
    manifest = load_replay_manifest(run_dir)
    summary = jsonlio.read_json(run_dir / SUMMARY_FILENAME)
    if int(summary.get("steps_executed", 0)) < 1:
        raise ReplayError(
            "the replay executed zero steps; an empty analysis is never written — "
            "rerun the replay with at least one step."
        )
    analysis_path = run_dir / ANALYSIS_FILENAME
    if analysis_path.exists():
        raise ReplayError(
            f"analysis already exists at {analysis_path}; replay runs are immutable — "
            "rerun the replay into a fresh directory."
        )

    arms = list(manifest["arms"])
    top_k = int(summary["top_k"])
    tokens = int(summary["tokens_per_batch"])
    realized_c = float(summary["realized_capacity_ratio"])
    rows_by_arm = {arm: _load_arm_rows(run_dir, arm) for arm in arms}
    for arm, rows in rows_by_arm.items():
        if len(rows) != int(summary["steps_executed"]):
            raise ReplayError(
                f"arm {arm!r} telemetry has {len(rows)} rows; the summary records "
                f"{summary['steps_executed']}."
            )

    n_blocks = len(summary.get("block_boundaries") or []) or 1
    block_index = _block_index(summary, int(summary["steps_executed"]))
    theorem_regime = {
        "realized_capacity_ratio": realized_c,
        "aggregate_capacity_shortage": int(summary["aggregate_capacity_shortage"]),
        "fraction_steps_all_saturated_strict": (
            float(np.mean([row["all_experts_saturated"] for row in rows_by_arm[arms[0]]]))
            if rows_by_arm[arms[0]]
            else None
        ),
        "note": (
            "the theorem regime is all experts saturated under aggregate shortage "
            "(c < 1); a single clipped expert is never global saturation"
        ),
    }
    analysis = {
        "replay_manifest_sha256": None,  # filled below
        "scores_source_id": manifest["scores_source_id"],
        "params": manifest["params"],
        "arms": arms,
        "steps_executed": int(summary["steps_executed"]),
        "replayed_all_available_steps": bool(summary["replayed_all_available_steps"]),
        "per_arm": {
            arm: _per_arm_metrics(rows, top_k, tokens) for arm, rows in rows_by_arm.items()
        },
        "theorem_regime": theorem_regime,
        "no_drop_control": _no_drop_control(rows_by_arm, top_k, tokens),
        "paired_effect": _paired_effect(
            rows_by_arm,
            block_index,
            n_blocks,
            bootstrap_replicates=bootstrap_replicates,
            seed=seed,
        ),
    }
    from moe_bench.data import hashing

    analysis["replay_manifest_sha256"] = hashing.sha256_file(
        run_dir / REPLAY_MANIFEST_FILENAME
    )
    # report.md first, analysis.json last: the analysis file is the
    # completion marker, so a crash never leaves a "complete" analysis
    # without its report.
    _write_report(run_dir, analysis)
    jsonlio.write_json_atomic(analysis_path, analysis)
    logger.info("analysis written to %s", analysis_path)
    return analysis


def _write_report(run_dir: Path, analysis: dict) -> None:
    per_arm = analysis["per_arm"]
    lines: list[str] = []
    lines.append("# Track A formal replay — analysis report")
    lines.append("")
    lines.append(f"Scores source: `{analysis['scores_source_id']}`; "
                 f"steps executed: {analysis['steps_executed']}; "
                 f"complete: {analysis['replayed_all_available_steps']}.")
    lines.append("")
    lines.append("## Arms (time-mean requested-load TV from the uniform target)")
    lines.append("")
    lines.append("| Arm | Mean TV | First R change | All-saturated steps | Steps with drops |")
    lines.append("|---|---:|---:|---:|---:|")
    for arm, metrics in per_arm.items():
        lines.append(
            f"| {arm} | {metrics['time_mean_tv_requested']:.6f} | "
            f"{metrics['first_request_count_change']} | "
            f"{metrics['fraction_steps_all_experts_saturated']:.3f} | "
            f"{1.0 - metrics['fraction_steps_zero_drops']:.3f} |"
        )
    paired = analysis["paired_effect"]
    lines.append("")
    if paired.get("status") == "ok":
        lines.append(
            f"Paired effect ({paired['convention']}): "
            f"**{paired['effect']:.6f}** — label: {paired['label']}."
        )
        if "interval_95" in paired:
            lower, upper = paired["interval_95"]
            lines.append(
                f"95% cluster-bootstrap interval over {paired['blocks']} blocks: "
                f"[{lower:.6f}, {upper:.6f}]."
            )
    else:
        lines.append(f"Paired effect: {paired.get('detail', 'unavailable')}.")
    lines.append("")
    control = analysis["no_drop_control"]
    lines.append(f"No-drop negative control: **{control['status']}** — {control['detail']}.")
    lines.append("")
    regime = analysis["theorem_regime"]
    lines.append(
        f"Theorem regime: realized c = {regime['realized_capacity_ratio']:.4f}, "
        f"aggregate shortage {regime['aggregate_capacity_shortage']}; "
        f"strict all-saturated steps: "
        f"{regime['fraction_steps_all_saturated_strict']:.3f}."
    )
    lines.append("")
    lines.append(
        "> Boundary: this is a mechanistic replay on saved scores. It is not a "
        "language-model quality claim and not evidence about deployed telemetry."
    )
    (run_dir / REPORT_FILENAME).write_text("\n".join(lines) + "\n", encoding="utf-8")
