"""Paired-seed analysis over completed runs (benchmark protocol section 8).

The experimental unit is the independent training seed/run — never steps,
tokens, layers, or experts. The analyzer therefore works on a run
inventory validated against the plan (every plan cell must appear as
SUCCEEDED-with-summary, FAILED, or MISSING; missing runs are reported, not
silently dropped), and every effect is a paired seed-level difference with
a seed-level bootstrap interval.

Primary estimand (Step 1 freeze, 24 Dec 2026):

    d_s = requested_tv(M2, s) - requested_tv(M3, s) at cf 0.75,

window-averaged over the protocol evaluation window; positive values
favor requested feedback. Validation NLL is the secondary
non-inferiority/preservation check. Secondary method comparisons get
Holm-corrected family-wise treatment.
"""

from __future__ import annotations

import functools
import logging
import math
import re
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path

import numpy as np

from moe_bench.bench.launcher import (
    STATE_SUCCEEDED,
    iter_run_dirs,
    summarize_run_dir,
)
from moe_bench.bench.metrics import (
    bias_divergence,
    holm_bonferroni,
    primary_contrast_inference,
    summarize_run_metrics,
)
from moe_bench.bench.pairing import (
    PAIRING_FILENAME_PREFIX,
    PAIRING_SCOPE,
    check_pairing_parity,
)
from moe_bench.bench.protocol import (
    MATCHED_ARM,
    PLAN_KIND_DEV,
    PRIMARY_ARM,
    RunCell,
    load_plan,
)
from moe_bench.bench.telemetry import (
    TELEMETRY_DIR_NAME,
    iter_telemetry,
    validate_record,
)
from moe_bench.bench.sweep import registry_run_dirs
from moe_bench.data import jsonlio
from moe_bench.data.errors import BenchError, ManifestError

logger = logging.getLogger(__name__)

SUMMARY_FILENAME = "summary.json"
ADAPTER_RUNTIME_FILENAME = "adapter_runtime.json"
ANALYSIS_FILENAME = "analysis.json"
REPORT_FILENAME = "report.md"
SKIPPED_ITERATIONS_RE = re.compile(r"skipped iterations?\s*[:=]?\s*(\d+)", re.IGNORECASE)
# Rank filenames are canonical zero-padded; content rank must match the
# filename rank (a renamed/copied file must not impersonate another rank).
TELEMETRY_RANK_RE = re.compile(r"^rank(\d{5})\.jsonl$")
PAIRING_RANK_RE = re.compile(rf"^{PAIRING_FILENAME_PREFIX}(\d{{5}})\.json$")
# Telemetry rows carry the adapter signal name; plan cells carry the arm
# id. A row binds to its cell when arm is either spelling of the same arm.
ARM_TELEMETRY_NAMES = {
    "M0": "none",
    "M1": "aux_loss",
    "M2": "admitted",
    "M3": "requested",
    "M4": "qb",
    "M6": "id_requested",
}
# The controller_input each arm's rows must declare (adapter _build_record:
# qb -> score_margin, id_requested -> integral_derivative, else the arm
# signal name). A row whose declared input differs from its cell's arm
# was produced by a different controller than the plan authorized.
ARM_CONTROLLER_INPUTS = {
    "M0": "none",
    "M1": "aux_loss",
    "M2": "admitted",
    "M3": "requested",
    "M4": "score_margin",
    "M5": "score_margin",
    "M6": "integral_derivative",
}


# Confirmatory runs train exactly through the frozen evaluation
# window end: telemetry coverage is the full grid steps
# 1..EXPECTED_TRAIN_STEPS x layers 0..moe_layers-1, not only the
# 51..100 evaluation window. A succeeded run missing early steps (or
# carrying extra steps) did not execute the frozen protocol.
EXPECTED_TRAIN_STEPS = 100


@functools.cache
def _expected_capacity(
    capacity_factor: float,
    *,
    capacity_rows: tuple,
    top_k: int,
    experts: int,
) -> int:
    """Exact accumulated per-expert capacity for one telemetry row.

    The adapter calls pinned ``get_capacity(num_tokens=rows*top_k,
    num_experts, capacity_factor)`` = ``ceil((num_tokens/num_experts)
    * capacity_factor)`` (moe_utils.py at the pinned revision; ceil,
    not floor) once per router call and accumulates the uniform
    vector over the step. ``rows`` there is every token row presented
    to the router INCLUDING padding, and the ceil is per call, so the
    exact identity needs the per-call basis recorded in schema v3
    ``capacity_rows``::

        capacity = sum_i ceil(factor * top_k * capacity_rows[i] / experts)

    Deriving it from ``batch_tokens`` (valid tokens only, summed over
    calls) is wrong whenever padding exists or a step is split into
    microbatches whose per-call ceils do not collapse. Fraction
    arithmetic keeps 0.75/1.25 exact.
    """
    factor = Fraction(str(capacity_factor))
    return sum(
        math.ceil(factor * top_k * rows / experts) for rows in capacity_rows
    )


def _bind_telemetry_rows(
    rows,
    cell,
    *,
    experts: int,
    top_k: int,
    expected_layers: int,
    plan_kind: str,
    expected_train_steps: int = EXPECTED_TRAIN_STEPS,
) -> dict:
    """Every telemetry row must belong to this plan cell, semantically.

    Beyond run/seed/arm identity, each row is schema-validated
    (:func:`validate_record` against the plan model geometry, which
    enforces the batch_tokens mass balance ``sum(R) = K*batch_tokens``
    and ``dropped = K*batch_tokens - sum(A)``) and bound to the cell's
    capacity condition (null capacity only for the disabled cell; the
    exact accumulated capacity from the ``capacity_rows`` basis
    otherwise), the frozen global scope, and the arm's
    controller_input. M0/M1 are measurement-only: their expert bias
    must be exactly zero in every row, or routing was modified and
    the arm is mislabeled.

    Coverage is exact: steps ``1..expected_train_steps`` at every
    layer ``0..expected_layers-1``, each exactly once (duplicates at
    ANY step, in or out of the evaluation window, are rejected).
    Every row must carry ``controller_metrics`` with
    ``optimizer_update_applied is True`` — a missing/None/False
    outcome means the optimizer step is unverified or skipped.

    Legacy rows (schema < 3, no ``capacity_rows`` basis) fail closed
    for confirmatory plans: their capacity identity cannot be
    verified exactly. Dev plans may still bind them under the old
    single-call/no-padding assumption, explicitly as a dev-only
    legacy path.

    Returns ``{(step, layer_id): (batch_tokens, capacity_rows|None)}``
    for the cross-cell paired-equality check.
    """
    allowed_arms = {cell["arm_id"], ARM_TELEMETRY_NAMES.get(cell["arm_id"])}
    expected_input = ARM_CONTROLLER_INPUTS.get(cell["arm_id"])
    if expected_input is None:
        raise BenchError(
            f"arm {cell['arm_id']} has no wired controller_input; its "
            "telemetry cannot be bound to the cell."
        )
    capacity_factor = cell["capacity_factor"]
    confirmatory = plan_kind != PLAN_KIND_DEV
    seen: dict[tuple[int, int], tuple[int, tuple | None]] = {}
    for row in rows:
        if row.get("run_id") != cell["cell_id"]:
            raise BenchError(
                f"telemetry row run_id {row.get('run_id')!r} does not "
                f"belong to run {cell['cell_id']}."
            )
        if type(row.get("seed")) is not int or row["seed"] != int(cell["seed"]):
            raise BenchError(
                f"telemetry row seed {row.get('seed')!r} does not belong "
                f"to run {cell['cell_id']} seed {cell['seed']}."
            )
        if row.get("arm") not in allowed_arms:
            raise BenchError(
                f"telemetry row arm {row.get('arm')!r} does not belong "
                f"to run {cell['cell_id']} arm {cell['arm_id']}."
            )
        # Schema + mass balance against the PLAN geometry (experts/
        # top_k from the protocol model, not the row's own claim).
        validate_record(row, experts=experts, top_k=top_k)
        if confirmatory and (
            row["schema_version"] < 3 or "capacity_rows" not in row
        ):
            raise BenchError(
                f"legacy telemetry row (schema_version="
                f"{row['schema_version']}) in run {cell['cell_id']} has "
                "no capacity_rows basis; the exact accumulated capacity "
                "identity is unverifiable and legacy rows fail closed "
                "for confirmatory analysis. Re-run with schema v3 "
                "telemetry."
            )
        metrics = row.get("controller_metrics")
        if (
            not isinstance(metrics, Mapping)
            or metrics.get("optimizer_update_applied") is not True
        ):
            raise BenchError(
                f"telemetry row in run {cell['cell_id']} (step="
                f"{row['step']}, layer={row['layer_id']}) does not carry "
                "controller_metrics with optimizer_update_applied=True; "
                "the optimizer outcome is unverified or the step was "
                "skipped, and the run cannot enter paired analysis."
            )
        if row["scope"] != "global":
            raise BenchError(
                f"telemetry row scope {row['scope']!r} in run "
                f"{cell['cell_id']} is not the protocol-frozen 'global' "
                "scope."
            )
        if row["controller_input"] != expected_input:
            raise BenchError(
                f"telemetry row controller_input "
                f"{row['controller_input']!r} does not match arm "
                f"{cell['arm_id']} (expected {expected_input!r}) in run "
                f"{cell['cell_id']}."
            )
        if row["batch_tokens"] < 1:
            raise BenchError(
                f"telemetry row in run {cell['cell_id']} has "
                "batch_tokens < 1; mass balance is vacuous."
            )
        if row["requested_counts"] is None:
            raise BenchError(
                f"telemetry row in run {cell['cell_id']} has no "
                "requested_counts; requested counts are captured for "
                "measurement on every arm and the primary outcome is "
                "unmeasurable without them."
            )
        if row["step"] < 1 or not (0 <= row["layer_id"] < expected_layers):
            raise BenchError(
                f"telemetry row step/layer ({row['step']}, "
                f"{row['layer_id']}) in run {cell['cell_id']} is outside "
                f"steps >= 1, layers 0..{expected_layers - 1}."
            )
        identity = (row["step"], row["layer_id"])
        if identity in seen:
            raise BenchError(
                f"duplicate telemetry row at step {identity[0]} layer "
                f"{identity[1]} in run {cell['cell_id']}; each "
                "(step, layer) must appear exactly once."
            )
        basis = (
            tuple(row["capacity_rows"]) if "capacity_rows" in row else None
        )
        seen[identity] = (row["batch_tokens"], basis)
        if capacity_factor is None:
            if row["capacity_counts"] is not None:
                raise BenchError(
                    f"run {cell['cell_id']} is the disabled (no-drop) "
                    "capacity cell but a telemetry row carries "
                    f"capacity_counts {row['capacity_counts']!r}; null "
                    "capacity is required."
                )
        else:
            if row["capacity_counts"] is None:
                raise BenchError(
                    f"run {cell['cell_id']} is capacity "
                    f"{cell['capacity_name']} (factor {capacity_factor}) "
                    "but a telemetry row has null capacity_counts; null "
                    "is only valid for the disabled cell."
                )
            # Exact basis when recorded; dev-only legacy fallback
            # assumes one padding-free call (batch_tokens rows).
            effective_basis = (
                basis if basis is not None else (row["batch_tokens"],)
            )
            expected = _expected_capacity(
                capacity_factor,
                capacity_rows=effective_basis,
                top_k=top_k,
                experts=experts,
            )
            if list(row["capacity_counts"]) != [expected] * experts:
                raise BenchError(
                    f"telemetry row capacity_counts "
                    f"{row['capacity_counts']!r} in run {cell['cell_id']} "
                    f"does not match capacity factor {capacity_factor} "
                    f"(expected [{expected}] * {experts} = sum over "
                    f"capacity_rows {list(effective_basis)} of "
                    f"ceil({capacity_factor} * {top_k} * rows / "
                    f"{experts}) per expert)."
                )
        if cell["arm_id"] in ("M0", "M1"):
            for field in ("bias_before", "bias_after"):
                values = row.get(field) or []
                if any(float(v) != 0.0 for v in values):
                    raise BenchError(
                        f"measurement-only arm {cell['arm_id']} run "
                        f"{cell['cell_id']} has nonzero {field}; routing "
                        "was modified and the arm is invalid."
                    )
    expected_grid = {
        (step, layer)
        for step in range(1, expected_train_steps + 1)
        for layer in range(expected_layers)
    }
    if set(seen) != expected_grid:
        missing = sorted(expected_grid - set(seen))
        extra = sorted(set(seen) - expected_grid)
        raise BenchError(
            f"telemetry coverage in run {cell['cell_id']} is not the "
            f"exact grid steps 1..{expected_train_steps} x layers "
            f"0..{expected_layers - 1}: {len(missing)} missing "
            f"(first: {missing[:5]}), {len(extra)} extra "
            f"(first: {extra[:5]}). A succeeded run must record every "
            "training step at every layer, not only the evaluation "
            "window."
        )
    return seen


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
    # Telemetry-recorded skips are checked in analyze_plan on the
    # already-loaded rows (optimizer_update_applied is False), so the
    # rank file is not parsed twice.


def _validated_run_entry(run_dir: Path, label: str) -> dict:
    """Summarize a run dir with state semantics bound, not trusted.

    SUCCEEDED is only the launcher's terminal success (exit_code exactly
    0, no recorded failure). A hand-edited state.json claiming SUCCEEDED
    with a nonzero exit/failure must not enter pairs. Applies equally to
    legacy one-dir-per-cell runs and sweep-registry attempt dirs.
    """
    entry = summarize_run_dir(run_dir)
    if entry["state"] not in (STATE_SUCCEEDED, "FAILED", "RUNNING"):
        raise BenchError(
            f"run {label} has unknown state {entry['state']!r}; "
            "expected SUCCEEDED/FAILED/RUNNING."
        )
    if entry["state"] == STATE_SUCCEEDED and (
        type(entry["exit_code"]) is not int
        or entry["exit_code"] != 0
        or entry["failure"] is not None
    ):
        raise BenchError(
            f"run {label} claims SUCCEEDED but exit_code="
            f"{entry['exit_code']!r} failure={entry['failure']!r}; "
            "SUCCEEDED requires exit_code 0 and no failure."
        )
    return entry


def load_run_inventory(plan: Mapping, run_root: Path) -> dict:
    """Map every plan cell to its run status; missing runs are explicit."""
    cells = [RunCell.from_dict(cell) for cell in plan["cells"]]
    resolved = registry_run_dirs(plan, run_root)
    inventory: dict[str, dict] = {}
    # Every directory under the run root is counted, including ones
    # without a state.json: a stray/partial run directory must show
    # up as extra (and block any full-matrix label), never vanish
    # because iter_run_dirs only yields stateful dirs.
    root = Path(run_root)
    all_dirs = (
        sorted(entry.name for entry in root.iterdir() if entry.is_dir())
        if root.is_dir()
        else []
    )
    seen_dirs: set[str] = set(all_dirs)
    directories_without_state = sorted(
        name
        for name in all_dirs
        if not (root / name / "state.json").is_file()
    )
    for run_dir in iter_run_dirs(root):
        seen_dirs.add(run_dir.name)
        inventory[run_dir.name] = _validated_run_entry(run_dir, run_dir.name)
    for cell_id, run_dir in resolved.items():
        if run_dir.is_dir() and (run_dir / "state.json").is_file():
            inventory[cell_id] = _validated_run_entry(run_dir, cell_id)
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
                    "run_dir": str(resolved.get(cell.cell_id, root / cell.cell_id)),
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
        extra = sorted(seen_dirs - known_dirs - {"_runner"})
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
        "directories_without_state": directories_without_state,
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


def bootstrap_p_value(diffs: Sequence[float], *, replicates: int, seed: int) -> float:
    """Two-sided bootstrap p-value for H0: mean paired difference = 0.

    Resampling is CENTERED at the null (diffs minus their observed mean);
    comparing uncentered bootstrap means against the observed mean would
    return ~0.5 regardless of effect size.

    Not computable (raises BenchError, callers must surface it as an
    explicit not-computable status) when n < 2 or the differences have
    zero variance: centered resampling then degenerates to a point
    mass at 0 and would fabricate p = 0 for any nonzero constant
    effect. The (count + 1) / (replicates + 1) correction likewise
    guarantees a computable p is never exactly 0.
    """
    try:
        values = np.asarray(list(diffs), dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise BenchError(
            "bootstrap p-value requires finite paired differences."
        ) from exc
    if values.ndim != 1 or not np.isfinite(values).all():
        raise BenchError("bootstrap p-value requires finite paired differences.")
    if values.size < 2:
        raise BenchError(
            "bootstrap p-value not computable: fewer than 2 paired "
            f"differences (n={values.size})."
        )
    if float(values.std(ddof=1)) == 0.0:
        raise BenchError(
            "bootstrap p-value not computable: paired differences have "
            "zero variance."
        )
    if type(replicates) is not int or replicates < 1:
        raise BenchError("bootstrap replicates must be a positive integer.")
    if type(seed) is not int or seed < 0:
        raise BenchError("bootstrap seed must be a nonnegative integer.")
    observed = float(values.mean())
    centered = values - observed
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, values.size, size=(replicates, values.size))
    reps = centered[draws].mean(axis=1)
    exceedances = int((np.abs(reps) >= abs(observed)).sum())
    return float((exceedances + 1) / (replicates + 1))


def holm_adjust(pvalues: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values (family-wise, section 6)."""
    return holm_bonferroni(pvalues)


def analyze_plan(plan_path: Path, run_root: Path, *, out_dir: Path | None = None) -> dict:
    """Full paired analysis of a completed plan; writes analysis.json +
    report.md into the run root (refuses to overwrite)."""
    plan = load_plan(plan_path)
    protocol = plan["protocol"]
    inventory = load_run_inventory(plan, run_root)
    bootstrap_replicates = int(protocol["bootstrap_replicates"])
    bootstrap_seed = int(protocol["bootstrap_seed"])

    plan_kind = protocol.get("plan_kind", "confirmatory")
    nlls: dict[tuple[str, str], dict[int, float]] = {}
    run_metrics: dict[tuple[str, str], dict[int, dict]] = {}
    telemetry_rows: dict[tuple[str, str, int], list] = {}
    # Paired-cell batch identity (D8): within a seed, every succeeded
    # cell must present identical batch_tokens (and identical
    # capacity_rows call structure) at each (step, layer).
    paired_batch: dict[int, dict] = {}
    pairing_records: list[dict] = []
    pairing_missing: list[str] = []
    # Adapter-runtime (world_size) verification per succeeded run:
    # confirmatory runs fail closed without it; dev runs are explicitly
    # labelled when it is absent/unverified, never a silent pass.
    runtime_succeeded_runs = 0
    runtime_verified_runs = 0
    runtime_unverified_dev_runs: list[str] = []
    runtime_unverified_reasons: dict[str, str] = {}
    window = protocol.get("evaluation_window", [51, 100])
    expected_layers = int(protocol["model"]["moe_layers"])
    model_experts = int(protocol["model"]["experts"])
    model_top_k = int(protocol["model"]["top_k"])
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
        telemetry_dir = run_dir / TELEMETRY_DIR_NAME
        rank_files = (
            sorted(telemetry_dir.glob("rank*.jsonl")) if telemetry_dir.is_dir() else []
        )
        if len(rank_files) > 1:
            raise BenchError(
                f"run {cell['cell_id']} has {len(rank_files)} rank telemetry files; "
                "multi-rank aggregation must happen before analysis."
            )
        if not rank_files:
            raise BenchError(
                f"run {cell['cell_id']} succeeded without telemetry; "
                "requested-count metrics are required for every arm "
                "(Step 1 primary outcome is unmeasurable without them)."
            )
        rank_match = TELEMETRY_RANK_RE.match(rank_files[0].name)
        if rank_match is None:
            raise BenchError(
                f"telemetry file {rank_files[0].name} is not a canonical "
                "rankNNNNN.jsonl filename."
            )
        telemetry_rank = int(rank_match.group(1))
        if plan_kind != PLAN_KIND_DEV and telemetry_rank != 0:
            # Single-rank confirmatory analysis: the one telemetry
            # stream must be rank 0. A lone rank-3 file is a partial
            # stream dressed as a complete run.
            raise BenchError(
                f"run {cell['cell_id']} telemetry rank is "
                f"{telemetry_rank}; single-rank confirmatory "
                "analysis requires rank 0."
            )
        # Adapter runtime record: REQUIRED for every confirmatory
        # succeeded run, with world_size present as strict int 1.
        # Missing file, empty object, absent world_size, or a
        # bool/float/str/non-1 world_size all fail closed: rank 0 of
        # an unrecorded (possibly multi-rank) world whose other ranks
        # are absent is a partial stream, and absence of the record
        # must not be read as world_size 1. The adapter writes this
        # record on rank 0 at install, so a genuine succeeded run
        # always carries it. Dev plans may proceed without usable
        # runtime evidence, but only under an explicit
        # not-captured/partial label in the analysis and report
        # (mirroring the dev pairing label); a present-but-unparseable
        # record is a corrupt artifact and fails closed in both kinds.
        runtime_succeeded_runs += 1
        runtime_path = telemetry_dir / ADAPTER_RUNTIME_FILENAME
        if not runtime_path.is_file():
            if plan_kind != PLAN_KIND_DEV:
                raise BenchError(
                    f"run {cell['cell_id']} succeeded without "
                    f"telemetry/{ADAPTER_RUNTIME_FILENAME}; the adapter "
                    "runtime record with world_size exactly 1 (strict "
                    "int) is required for confirmatory analysis."
                )
            runtime_unverified_dev_runs.append(cell["cell_id"])
            runtime_unverified_reasons[cell["cell_id"]] = (
                "adapter_runtime.json missing"
            )
        else:
            try:
                runtime = jsonlio.read_json(runtime_path)
            except ManifestError as exc:
                raise BenchError(
                    f"run {cell['cell_id']} telemetry/"
                    f"{ADAPTER_RUNTIME_FILENAME} is empty or invalid "
                    f"JSON and fails closed: {exc}"
                ) from exc
            world_size = (
                runtime.get("world_size")
                if isinstance(runtime, Mapping)
                else None
            )
            if type(world_size) is not int or world_size != 1:
                if plan_kind != PLAN_KIND_DEV:
                    raise BenchError(
                        f"run {cell['cell_id']} adapter runtime "
                        f"world_size={world_size!r}; single-rank "
                        "confirmatory analysis requires world_size "
                        "present as strict int exactly 1 (missing/"
                        "empty/no world_size fails closed; multi-rank "
                        "runs must be aggregated before analysis)."
                    )
                runtime_unverified_dev_runs.append(cell["cell_id"])
                runtime_unverified_reasons[cell["cell_id"]] = (
                    f"world_size={world_size!r} is not strict int 1"
                )
            else:
                runtime_verified_runs += 1
        rows = list(iter_telemetry(rank_files[0]))
        if not rows:
            raise BenchError(
                f"run {cell['cell_id']} telemetry file {rank_files[0].name} "
                "is empty."
            )
        for row in rows:
            metrics = row.get("controller_metrics")
            if (
                isinstance(metrics, Mapping)
                and metrics.get("optimizer_update_applied") is False
            ):
                raise BenchError(
                    f"run {cell['cell_id']} recorded a skipped optimizer "
                    f"update in {rank_files[0].name} "
                    f"(step={row.get('step')}); skipped steps invalidate "
                    "paired comparison."
                )
        batch_identity = _bind_telemetry_rows(
            rows,
            cell,
            experts=model_experts,
            top_k=model_top_k,
            expected_layers=expected_layers,
            plan_kind=plan_kind,
            expected_train_steps=int(window[1]),
        )
        seed_batch = paired_batch.setdefault(int(cell["seed"]), {})
        for identity, (batch_tokens, basis) in batch_identity.items():
            previous = seed_batch.get(identity)
            if previous is None:
                seed_batch[identity] = (batch_tokens, basis, cell["cell_id"])
                continue
            prev_tokens, prev_basis, prev_cell = previous
            if batch_tokens != prev_tokens:
                raise BenchError(
                    f"paired batch_tokens mismatch at seed "
                    f"{cell['seed']} step {identity[0]} layer "
                    f"{identity[1]}: run {cell['cell_id']} has "
                    f"{batch_tokens}, paired run {prev_cell} has "
                    f"{prev_tokens}; D8-paired cells must present "
                    "identical batches."
                )
            if (
                basis is not None
                and prev_basis is not None
                and basis != prev_basis
            ):
                raise BenchError(
                    f"paired capacity_rows mismatch at seed "
                    f"{cell['seed']} step {identity[0]} layer "
                    f"{identity[1]}: run {cell['cell_id']} has "
                    f"{list(basis)}, paired run {prev_cell} has "
                    f"{list(prev_basis)}; D8-paired cells must "
                    "present identical router-call row structure "
                    "(padding/microbatch partitioning)."
                )
        telemetry_rows[(cell["arm_id"], cell["capacity_name"], int(cell["seed"]))] = rows
        # D8 pairing parity: every succeeded confirmatory run must carry
        # the adapter's pairing record; dev runs are checked when the
        # record exists and explicitly marked when it does not (never a
        # silent pass).
        pairing_files = sorted(
            telemetry_dir.glob(f"{PAIRING_FILENAME_PREFIX}*.json")
        )
        if not pairing_files:
            if plan_kind != PLAN_KIND_DEV:
                raise BenchError(
                    f"run {cell['cell_id']} succeeded without a D8 pairing "
                    "record (telemetry/pairing_rank*.json); init/data-order "
                    "pairing within the seed is unverifiable."
                )
            pairing_missing.append(cell["cell_id"])
        for pairing_path in pairing_files:
            pairing_match = PAIRING_RANK_RE.match(pairing_path.name)
            if pairing_match is None:
                raise BenchError(
                    f"pairing file {pairing_path.name} is not a canonical "
                    f"{PAIRING_FILENAME_PREFIX}NNNNN.json filename."
                )
            record = jsonlio.read_json(pairing_path)
            if (
                not isinstance(record, Mapping)
                or record.get("run_id") != cell["cell_id"]
                or type(record.get("seed")) is not int
                or record.get("seed") != int(cell["seed"])
            ):
                raise BenchError(
                    f"pairing record {pairing_path} does not belong to run "
                    f"{cell['cell_id']} seed {cell['seed']}."
                )
            if type(record.get("rank")) is not int or record.get(
                "rank"
            ) != int(pairing_match.group(1)):
                raise BenchError(
                    f"pairing record {pairing_path} content rank "
                    f"{record.get('rank')!r} disagrees with its filename "
                    f"rank {int(pairing_match.group(1))}."
                )
            if record["rank"] != telemetry_rank:
                raise BenchError(
                    f"pairing record {pairing_path} rank {record['rank']} "
                    f"does not match the telemetry rank {telemetry_rank} "
                    f"for run {cell['cell_id']}; the pairing record and "
                    "telemetry must come from the same rank."
                )
            pairing_records.append(
                {
                    **record,
                    "arm_id": cell["arm_id"],
                    "capacity_name": cell["capacity_name"],
                }
            )
        run_metrics.setdefault((cell["arm_id"], cell["capacity_name"]), {})[
            int(cell["seed"])
        ] = summarize_run_metrics(
            rows,
            window_start=int(window[0]),
            window_end=int(window[1]),
            expected_layers=expected_layers,
            require_full_window=True,
        )

    from moe_bench.bench.protocol import CAPACITY_BY_NAME

    primary_capacity = next(
        name
        for name, condition in CAPACITY_BY_NAME.items()
        if condition.factor == 0.75
    )
    tv_m2 = {
        seed: m["requested_tv"]
        for seed, m in run_metrics.get((MATCHED_ARM, primary_capacity), {}).items()
    }
    tv_m3 = {
        seed: m["requested_tv"]
        for seed, m in run_metrics.get((PRIMARY_ARM, primary_capacity), {}).items()
    }
    # d_s = TV(M2) - TV(M3); paired_effect computes treatment - control.
    primary = paired_effect(
        tv_m2, tv_m3,
        bootstrap_replicates=bootstrap_replicates,
        seed=bootstrap_seed,
    )
    # Primary inference always carries an explicit status: computable
    # tests under status="ok", otherwise status="not_computable" with
    # the reason (never a silently absent inference block, which a
    # reader could mistake for an unrun-but-valid test).
    if primary["status"] != "ok":
        primary["inference"] = {
            "status": "not_computable",
            "detail": primary.get(
                "detail", "no paired seeds; primary inference undefined"
            ),
        }
    else:
        diffs = [primary["per_seed_diffs"][str(s)] for s in primary["seeds"]]
        try:
            primary["inference"] = primary_contrast_inference(
                diffs,
                bootstrap_replicates=bootstrap_replicates,
                bootstrap_seed=bootstrap_seed,
            )
        except BenchError as exc:
            primary["inference"] = {
                "status": "not_computable",
                "detail": str(exc),
            }
    secondary_nll = paired_effect(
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
    # n < 2 or zero-variance differences are explicit not-computable
    # (p_value_bootstrap/p_value_holm = None, never a fabricated 0);
    # they still occupy their Holm family slot at p = 1 internally so
    # the remaining adjusted values stay family-wise conservative.
    for item in pending:
        effect = item[3]
        if effect["status"] == "ok":
            diffs = list(effect["per_seed_diffs"].values())
            try:
                effect["p_value_bootstrap"] = bootstrap_p_value(
                    diffs,
                    replicates=bootstrap_replicates,
                    seed=bootstrap_seed + 1,
                )
                effect["p_value_status"] = "ok"
            except BenchError as exc:
                effect["p_value_bootstrap"] = None
                effect["p_value_status"] = f"not_computable: {exc}"
        else:
            effect["p_value_bootstrap"] = None
            effect["p_value_status"] = "not_computable: no paired seeds"
    real_pvalues = [
        item[3]["p_value_bootstrap"]
        if item[3]["p_value_bootstrap"] is not None
        else 1.0
        for item in pending
    ]
    adjusted = holm_adjust(real_pvalues)
    for item, adjusted_p in zip(pending, adjusted):
        secondary.append(
            {
                "treatment_arm": item[0],
                "control_arm": item[1],
                "capacity": item[2],
                # Step 5: never an unadjusted leaderboard entry.
                "multiplicity": "holm_bonferroni_family",
                "confirmatory": False,
                "effect": item[3],
                "p_value_holm": (
                    adjusted_p
                    if item[3]["p_value_bootstrap"] is not None
                    else None
                ),
            }
        )

    divergence: dict[str, dict[str, float]] = {}
    for capacity_name in protocol["capacity_names"]:
        per_seed: dict[str, float] = {}
        for seed in protocol["seeds"]:
            rows_m2 = telemetry_rows.get((MATCHED_ARM, capacity_name, int(seed)))
            rows_m3 = telemetry_rows.get((PRIMARY_ARM, capacity_name, int(seed)))
            if rows_m2 is None or rows_m3 is None:
                continue
            per_seed[str(seed)] = bias_divergence(
                rows_m2, rows_m3,
                window_start=int(window[0]),
                window_end=int(window[1]),
                expected_layers=expected_layers,
            )
        if per_seed:
            divergence[capacity_name] = per_seed

    # Parity coverage is judged against ALL plan cells: verified only
    # when the full expected paired set is present; anything less is an
    # explicit partial status (missing/failed cells included).
    expected_cells = [row["cell"] for row in inventory["rows"]]
    if pairing_records:
        pairing_parity = check_pairing_parity(
            pairing_records, expected_cells=expected_cells
        )
        if pairing_missing:
            pairing_parity["missing_dev_runs"] = pairing_missing
            if pairing_parity["status"] == "parity_verified":
                pairing_parity["status"] = "parity_partial"
    elif pairing_missing:
        pairing_parity = {
            "status": "not_captured_dev_plan",
            "scope": PAIRING_SCOPE,
            "missing_dev_runs": pairing_missing,
            "expected_cells": len(expected_cells),
            "observed_cells": 0,
        }
    else:
        pairing_parity = {
            "status": "no_succeeded_runs",
            "scope": PAIRING_SCOPE,
            "expected_cells": len(expected_cells),
            "observed_cells": 0,
        }
    # Adapter-runtime status is explicit in every analysis: verified
    # only when every succeeded run carried world_size strict int 1;
    # dev runs without usable runtime evidence are named, not passed
    # silently (confirmatory runs never reach here unverified).
    if runtime_succeeded_runs == 0:
        runtime_status = "no_succeeded_runs"
    elif runtime_unverified_dev_runs:
        runtime_status = (
            "not_captured_dev_plan"
            if runtime_verified_runs == 0
            else "partial_dev_plan"
        )
    else:
        runtime_status = "world_size_1_verified"
    adapter_runtime = {
        "status": runtime_status,
        "succeeded_runs": runtime_succeeded_runs,
        "verified_runs": runtime_verified_runs,
        "unverified_dev_runs": runtime_unverified_dev_runs,
        "unverified_reasons": runtime_unverified_reasons,
    }
    # Label the primary contrast honestly: dev and incomplete/subset
    # plans never produce a confirmatory-complete primary estimate.
    # confirmatory_complete requires ALL of: a complete plan, full
    # matrix coverage (every plan cell succeeded with summary, no
    # failed/running/missing/extra runs, full primary seed pairing),
    # and D8 pairing parity_verified. Anything less is a partial
    # label naming what is missing.
    summary_counts = inventory["summary"]
    full_matrix = (
        summary_counts["succeeded_with_summary"] == summary_counts["cells_total"]
        and summary_counts["failed"] == 0
        and summary_counts["running"] == 0
        and summary_counts["missing"] == 0
        and summary_counts["succeeded_without_summary"] == 0
        and not summary_counts["extra_directories"]
        and not summary_counts.get("directories_without_state")
        and primary.get("n", 0) == len(protocol["seeds"])
    )
    if plan_kind == PLAN_KIND_DEV:
        primary_label = "dev_plan_not_confirmatory"
    elif not plan["complete"]:
        primary_label = "incomplete_plan_not_confirmatory_complete"
    elif not full_matrix:
        primary_label = "partial_coverage"
    elif pairing_parity["status"] != "parity_verified":
        primary_label = "partial_pairing_parity_not_verified"
    else:
        primary_label = "confirmatory_complete"
    analysis = {
        "plan_protocol_hash": plan["protocol_hash"],
        "plan_complete": plan["complete"],
        "plan_kind": plan_kind,
        "pairing_parity": pairing_parity,
        "adapter_runtime": adapter_runtime,
        "run_inventory": inventory["summary"],
        "primary_contrast": {
            "definition": f"requested_tv({MATCHED_ARM}) - requested_tv({PRIMARY_ARM}) "
            f"at capacity {primary_capacity}, window {list(window)}; "
            "positive favors requested feedback",
            "status_label": primary_label,
            "alpha": 0.05,
            "hypothesis": "mean_d_greater_than_zero",
            "directional": True,
            "multiplicity": "single_confirmatory_unadjusted",
            "effect": primary,
        },
        "secondary_nll_contrast": {
            "multiplicity": "exploratory_non_inferiority_check",
            "confirmatory": False,
            "definition": f"NLL({PRIMARY_ARM}) - NLL({MATCHED_ARM}) at capacity "
            f"{primary_capacity}; non-inferiority/preservation check",
            "effect": secondary_nll,
        },
        "run_metrics": {
            f"{arm}|{capacity}": {str(seed): m for seed, m in sorted(by_seed.items())}
            for (arm, capacity), by_seed in sorted(run_metrics.items())
        },
        "bias_divergence_m2_vs_m3": divergence,
        "secondary_comparisons": secondary,
        "notes": [
            "seeds/runs are the independent unit; steps and tokens are repeated measures",
            *(
                [
                    "DEV PLAN: seed-999 development outcomes; never enter "
                    "confirmatory estimates"
                ]
                if plan_kind == PLAN_KIND_DEV
                else []
            ),
            *(
                [
                    "INCOMPLETE PLAN: subset/unfrozen plan; the primary "
                    "contrast is not confirmatory-complete"
                ]
                if plan_kind != PLAN_KIND_DEV and not plan["complete"]
                else []
            ),
            *(
                [
                    "DEV PLAN: adapter_runtime.json missing/unverified "
                    f"for {len(runtime_unverified_dev_runs)} succeeded "
                    f"run(s) {runtime_unverified_dev_runs}; single-rank "
                    "world_size=1 is NOT verified for those runs "
                    f"(adapter_runtime status: {runtime_status})"
                ]
                if runtime_unverified_dev_runs
                else []
            ),
            f"pairing scope: {PAIRING_SCOPE}",
            "failed and missing runs are reported in the inventory and excluded from "
            "pairs only by absence, never by outcome",
            "multiplicity: only M2-minus-M3 requested TV at cf 0.75 is "
            "confirmatory (directional, alpha 0.05, unadjusted); secondary "
            "arm comparisons are Holm-Bonferroni adjusted and the NLL "
            "contrast is an exploratory non-inferiority check",
            "anti-peeking: all 5 confirmatory seeds run once Wave 1 "
            "technical gates pass; early-seed results never stop the sweep",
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
    lines.append(f"Plan kind: {analysis.get('plan_kind', 'confirmatory')}")
    pairing = analysis.get("pairing_parity", {})
    lines.append(
        f"D8 pairing parity: {pairing.get('status', 'unknown')} "
        f"({pairing.get('observed_cells', '?')}/"
        f"{pairing.get('expected_cells', '?')} plan cells; "
        f"scope: {pairing.get('scope', PAIRING_SCOPE)})"
    )
    if pairing.get("status") == "parity_partial":
        lines.append(
            "- WARNING: pairing parity is PARTIAL — the full expected "
            "paired set is not present; do not read this as verified."
        )
    runtime = analysis.get("adapter_runtime", {})
    lines.append(
        f"Adapter runtime: {runtime.get('status', 'unknown')} "
        f"({runtime.get('verified_runs', '?')}/"
        f"{runtime.get('succeeded_runs', '?')} succeeded runs with "
        "adapter_runtime.json world_size=1)"
    )
    if runtime.get("unverified_dev_runs"):
        lines.append(
            "- WARNING: adapter_runtime.json is missing/unverified for "
            f"dev run(s) {runtime['unverified_dev_runs']}; single-rank "
            "world_size=1 is NOT verified for those runs."
        )
    lines.append(
        f"Runs: {inventory['succeeded_with_summary']} analyzed, "
        f"{inventory['failed']} failed, {inventory['missing']} missing, "
        f"{inventory['running']} still running (all reported; none dropped by outcome)."
    )
    primary = analysis["primary_contrast"]["effect"]
    lines.append("")
    lines.append(f"Primary contrast: {analysis['primary_contrast']['definition']}")
    primary_label = analysis["primary_contrast"].get("status_label", "unknown")
    lines.append(f"Primary contrast status: {primary_label}")
    lines.append(
        "Primary test: directional H1 mean(d_s) > 0, alpha 0.05, "
        "single confirmatory test, unadjusted. Secondary comparisons "
        "below are Holm-Bonferroni adjusted (exploratory family); the "
        "NLL contrast is an exploratory non-inferiority check."
    )
    if primary_label != "confirmatory_complete":
        lines.append(
            "- WARNING: this primary contrast is NOT confirmatory-complete "
            f"({primary_label}); do not report it as the confirmatory result."
        )
    if primary["status"] == "ok":
        lower, upper = primary["interval_95"]
        lines.append(
            f"- Δ_TV = {primary['mean_effect']:.6f} over {primary['n']} paired seeds; "
            f"95% bootstrap interval [{lower:.6f}, {upper:.6f}]."
        )
        lines.append(
            "- Interpretation: statistical significance is not practical "
            "importance; compare against the preregistered threshold."
        )
        inference = primary.get("inference", {})
        if inference.get("status") == "not_computable":
            lines.append(
                "- Primary inference: not computable "
                f"({inference.get('detail', 'undefined')})."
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
            holm = item.get("p_value_holm")
            holm_text = (
                f"{holm:.4f}" if holm is not None else "not computable"
            )
            lines.append(
                f"| {item['control_arm']} | {item['capacity']} | "
                f"{effect['mean_effect']:.6f} | {effect['n']} | "
                f"{holm_text} |"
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
