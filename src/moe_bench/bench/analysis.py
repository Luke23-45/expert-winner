"""Paired-seed analysis over completed runs (benchmark protocol section 8).

The experimental unit is the independent training seed/run — never steps,
tokens, layers, or experts. The analyzer therefore works on a run
inventory validated against the plan (every plan cell must appear as
SUCCEEDED-with-summary, FAILED, or MISSING; missing runs are reported, not
silently dropped), and every effect is a paired seed-level difference with
a seed-level bootstrap interval.

Primary estimand (comparison design, section 6):

    Δ_NLL = NLL(requested, M3) - NLL(admitted, M2)

at the preregistered capacity condition and fixed seen-token budget;
negative values favor requested feedback. Secondary method comparisons get
Holm-corrected family-wise treatment. Report quality and system metrics
separately; nothing here combines them into a weighted score.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from moe_bench.bench.launcher import (
    STATE_SUCCEEDED,
    iter_run_dirs,
    summarize_run_dir,
)
from moe_bench.bench.protocol import (
    MATCHED_ARM,
    PRIMARY_ARM,
    RunCell,
    load_plan,
)
from moe_bench.bench.telemetry import TELEMETRY_DIR_NAME, iter_telemetry
from moe_bench.bench.sweep import registry_run_dirs
from moe_bench.data import jsonlio
from moe_bench.data.errors import BenchError

logger = logging.getLogger(__name__)

SUMMARY_FILENAME = "summary.json"
ANALYSIS_FILENAME = "analysis.json"
REPORT_FILENAME = "report.md"
SKIPPED_ITERATIONS_RE = re.compile(r"skipped iterations?\s*[:=]?\s*(\d+)", re.IGNORECASE)


def _check_run_has_no_skipped_steps(run_dir: Path, cell_id: str) -> None:
    """Enforce zero skipped optimizer iterations on succeeded runs."""
    for log_path in (run_dir / "logs" / "stdout.log", run_dir / "stdout.log"):
        if log_path.is_file():
            text = log_path.read_text(encoding="utf-8", errors="replace")
            counts = [int(value) for value in SKIPPED_ITERATIONS_RE.findall(text)]
            if max(counts, default=0) > 0:
                raise BenchError(
                    f"run {cell_id} reported {max(counts)} skipped optimizer iterations; "
                    "skipped steps invalidate paired comparison."
                )
    telemetry_dir = run_dir / TELEMETRY_DIR_NAME
    if telemetry_dir.is_dir():
        for path in sorted(telemetry_dir.glob("rank*.jsonl")):
            for row in iter_telemetry(path):
                metrics = row.get("controller_metrics")
                if isinstance(metrics, Mapping) and metrics.get("optimizer_update_applied") is False:
                    raise BenchError(
                        f"run {cell_id} recorded a skipped optimizer update in {path.name} "
                        f"(step={row.get('step')}); skipped steps invalidate paired comparison."
                    )


def load_run_inventory(plan: Mapping, run_root: Path) -> dict:
    """Map every plan cell to its run status; missing runs are explicit."""
    cells = [RunCell.from_dict(cell) for cell in plan["cells"]]
    resolved = registry_run_dirs(plan, run_root)
    inventory: dict[str, dict] = {}
    seen_dirs: set[str] = set()
    for run_dir in iter_run_dirs(Path(run_root)):
        seen_dirs.add(run_dir.name)
    for cell_id, run_dir in resolved.items():
        if run_dir.is_dir() and (run_dir / "state.json").is_file():
            inventory[cell_id] = summarize_run_dir(run_dir)
    rows = []
    for cell in cells:
        entry = inventory.get(cell.cell_id)
        if entry is None:
            rows.append({"cell": cell.to_dict(), "status": "missing"})
        else:
            rows.append(
                {
                    "cell": cell.to_dict(),
                    "status": entry["state"],
                    "exit_code": entry["exit_code"],
                    "failure": entry["failure"],
                    "has_summary": entry["has_summary"],
                    "run_dir": str(resolved[cell.cell_id]),
                }
            )
    if (Path(run_root) / "_runner" / "state.json").is_file():
        registry = jsonlio.read_json(Path(run_root) / "_runner" / "state.json")
        known_dirs = {
            attempt["run_dir"]
            for entry in registry.get("cells", {}).values()
            for attempt in entry.get("attempts", [])
            if isinstance(attempt, Mapping) and isinstance(attempt.get("run_dir"), str)
        }
        extra = sorted(seen_dirs - known_dirs)
    else:
        extra = sorted(seen_dirs - {cell.cell_id for cell in cells})
    summary = {
        "cells_total": len(cells),
        "succeeded_with_summary": sum(
            1
            for row in rows
            if row["status"] == STATE_SUCCEEDED and row["has_summary"]
        ),
        "succeeded_without_summary": sum(
            1
            for row in rows
            if row["status"] == STATE_SUCCEEDED and not row["has_summary"]
        ),
        "failed": sum(1 for row in rows if row["status"] == "FAILED"),
        "running": sum(1 for row in rows if row["status"] == "RUNNING"),
        "missing": sum(1 for row in rows if row["status"] == "missing"),
        "extra_directories": extra,
    }
    return {"summary": summary, "rows": rows}


def paired_effect(
    values_treatment: Mapping[int, float],
    values_control: Mapping[int, float],
    *,
    bootstrap_replicates: int,
    seed: int,
) -> dict:
    """Paired seed-level effect (treatment minus control) with bootstrap CI."""
    common_seeds = sorted(set(values_treatment) & set(values_control))
    if not common_seeds:
        return {
            "status": "no_paired_seeds",
            "n": 0,
            "detail": "no seed completes both arms; nothing to pair",
        }
    treatment = np.array([values_treatment[s] for s in common_seeds], dtype=np.float64)
    control = np.array([values_control[s] for s in common_seeds], dtype=np.float64)
    diffs = treatment - control
    rng = np.random.default_rng(seed)
    n = diffs.size
    # One index matrix instead of a Python loop over replicates: n is the
    # seed count (small), so the matrix is at most replicates x n integers.
    draws = rng.integers(0, n, size=(bootstrap_replicates, n))
    replicates = diffs[draws].mean(axis=1)
    lower, upper = np.percentile(replicates, [2.5, 97.5])
    return {
        "status": "ok",
        "n": int(n),
        "seeds": common_seeds,
        "per_seed_diffs": {str(s): float(d) for s, d in zip(common_seeds, diffs)},
        "mean_effect": float(diffs.mean()),
        "std_effect": float(diffs.std(ddof=1)) if n > 1 else None,
        "interval_95": [float(lower), float(upper)],
        "bootstrap_replicates": bootstrap_replicates,
        "seed": seed,
        "unpaired_treatment_seeds": sorted(
            set(values_treatment) - set(values_control)
        ),
        "unpaired_control_seeds": sorted(
            set(values_control) - set(values_treatment)
        ),
    }


def holm_adjust(pvalues: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values (family-wise, section 6)."""
    ordered = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    m = len(pvalues)
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, index in enumerate(ordered):
        value = min(1.0, (m - rank) * pvalues[index])
        running_max = max(running_max, value)
        adjusted[index] = running_max
    return adjusted


def analyze_plan(plan_path: Path, run_root: Path, *, out_dir: Path | None = None) -> dict:
    """Full paired analysis of a completed plan; writes analysis.json +
    report.md into the run root (refuses to overwrite)."""
    plan = load_plan(plan_path)
    protocol = plan["protocol"]
    inventory = load_run_inventory(plan, run_root)
    bootstrap_replicates = int(protocol["bootstrap_replicates"])
    bootstrap_seed = int(protocol["bootstrap_seed"])

    nlls: dict[tuple[str, str], dict[int, float]] = {}
    for row in inventory["rows"]:
        cell = row["cell"]
        if row["status"] != STATE_SUCCEEDED:
            continue
        if not row["has_summary"]:
            raise BenchError(
                f"run {cell['cell_id']} succeeded without a summary.json; "
                "completed runs must record their primary outcome."
            )
        run_dir = Path(row.get("run_dir", Path(run_root) / cell["cell_id"]))
        _check_run_has_no_skipped_steps(run_dir, cell["cell_id"])
        summary = jsonlio.read_json(run_dir / SUMMARY_FILENAME)
        value = summary.get("validation_nll")
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not np.isfinite(value):
            raise BenchError(
                f"run {cell['cell_id']} has no finite validation_nll in its summary."
            )
        nlls.setdefault((cell["arm_id"], cell["capacity_name"]), {})[
            int(cell["seed"])
        ] = float(value)

    from moe_bench.bench.protocol import CAPACITY_BY_NAME

    primary_capacity = next(
        name
        for name, condition in CAPACITY_BY_NAME.items()
        if condition.factor == 0.75
    )
    primary = paired_effect(
        nlls.get((PRIMARY_ARM, primary_capacity), {}),
        nlls.get((MATCHED_ARM, primary_capacity), {}),
        bootstrap_replicates=bootstrap_replicates,
        seed=bootstrap_seed,
    )

    secondary = []
    secondary_pairs = [
        (PRIMARY_ARM, arm_id)
        for arm_id in protocol["arm_ids"]
        if arm_id not in (PRIMARY_ARM, MATCHED_ARM)
    ]
    pending = []
    for treatment_arm, control_arm in secondary_pairs:
        for capacity_name in protocol["capacity_names"]:
            if capacity_name == "disabled":
                continue
            effect = paired_effect(
                nlls.get((treatment_arm, capacity_name), {}),
                nlls.get((control_arm, capacity_name), {}),
                bootstrap_replicates=bootstrap_replicates,
                seed=bootstrap_seed,
            )
            pending.append((treatment_arm, control_arm, capacity_name, effect))

    # Bootstrap p-values (two-sided) for the secondary family, then Holm.
    for item in pending:
        effect = item[3]
        if effect["status"] == "ok":
            diffs = np.array(list(effect["per_seed_diffs"].values()), dtype=np.float64)
            rng = np.random.default_rng(bootstrap_seed + 1)
            n = diffs.size
            draws = rng.integers(0, n, size=(bootstrap_replicates, n))
            reps = diffs[draws].mean(axis=1)
            observed = effect["mean_effect"]
            two_sided = 2 * min(
                (reps <= observed).mean(), (reps >= observed).mean()
            )
            effect["p_value_bootstrap"] = float(min(1.0, two_sided))
    real_pvalues = [
        item[3].get("p_value_bootstrap", 1.0) for item in pending
    ]
    adjusted = holm_adjust(real_pvalues)
    for item, adjusted_p in zip(pending, adjusted):
        secondary.append(
            {
                "treatment_arm": item[0],
                "control_arm": item[1],
                "capacity": item[2],
                "effect": item[3],
                "p_value_holm": adjusted_p,
            }
        )

    analysis = {
        "plan_protocol_hash": plan["protocol_hash"],
        "plan_complete": plan["complete"],
        "run_inventory": inventory["summary"],
        "primary_contrast": {
            "definition": f"NLL({PRIMARY_ARM}) - NLL({MATCHED_ARM}) at capacity "
            f"{primary_capacity}; negative favors requested feedback",
            "effect": primary,
        },
        "secondary_comparisons": secondary,
        "notes": [
            "seeds/runs are the independent unit; steps and tokens are repeated measures",
            "failed and missing runs are reported in the inventory and excluded from "
            "pairs only by absence, never by outcome",
        ],
    }
    target_dir = Path(out_dir) if out_dir is not None else Path(run_root)
    analysis_path = target_dir / ANALYSIS_FILENAME
    if analysis_path.exists():
        raise BenchError(
            f"analysis already exists at {analysis_path}; analyses are immutable."
        )
    target_dir.mkdir(parents=True, exist_ok=True)
    _write_report(target_dir / REPORT_FILENAME, analysis)
    jsonlio.write_json_atomic(analysis_path, analysis)
    return analysis


def _write_report(path: Path, analysis: dict) -> None:
    lines: list[str] = []
    lines.append("# Track B paired-seed analysis")
    lines.append("")
    inventory = analysis["run_inventory"]
    lines.append(
        f"Runs: {inventory['succeeded_with_summary']} analyzed, "
        f"{inventory['failed']} failed, {inventory['missing']} missing, "
        f"{inventory['running']} still running (all reported; none dropped by outcome)."
    )
    primary = analysis["primary_contrast"]["effect"]
    lines.append("")
    lines.append(f"Primary contrast: {analysis['primary_contrast']['definition']}")
    if primary["status"] == "ok":
        lower, upper = primary["interval_95"]
        lines.append(
            f"- Δ_NLL = {primary['mean_effect']:.6f} over {primary['n']} paired seeds; "
            f"95% bootstrap interval [{lower:.6f}, {upper:.6f}]."
        )
        lines.append(
            "- Interpretation: statistical significance is not practical "
            "importance; compare against the preregistered threshold."
        )
    else:
        lines.append(f"- {primary['detail']}")
    lines.append("")
    lines.append("## Secondary comparisons (Holm-adjusted)")
    lines.append("")
    lines.append("| M3 vs | Capacity | Δ_NLL | n | Holm p |")
    lines.append("|---|---|---:|---:|---:|")
    for item in analysis["secondary_comparisons"]:
        effect = item["effect"]
        if effect["status"] == "ok":
            lines.append(
                f"| {item['control_arm']} | {item['capacity']} | "
                f"{effect['mean_effect']:.6f} | {effect['n']} | "
                f"{item['p_value_holm']:.4f} |"
            )
        else:
            lines.append(
                f"| {item['control_arm']} | {item['capacity']} | — | 0 | — |"
            )
    lines.append("")
    lines.append(
        "> Boundary: a training-outcome comparison on the pinned stack. It is "
        "not the formal replay result and not a theorem."
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
