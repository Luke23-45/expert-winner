"""Timing-only mini-runs for scheduling the frozen benchmark sweep.

This module deliberately sits outside the scientific protocol.  It derives
each command from the ordinary dev-plan launch builder, then applies a small,
recorded set of timing overrides: fewer optimizer steps, per-step logging,
evaluation disabled, and a non-confirmatory timing seed where required.
Everything else -- model, batch geometry, data, tokenizer, arm wiring,
capacity, deterministic settings, SDPA environment, and adapter hooks -- is
asserted unchanged.

Timing artifacts are labelled ``non_evidence_timing_only`` at every level.
They are for session packing and re-timing decisions only: they do not pass
method gates, do not enter confirmatory analysis, and must not be used to
tune the scientific design.
"""

from __future__ import annotations

import csv
import io
import math
import os
import platform
import re
import statistics
import subprocess
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from moe_bench import __version__
from moe_bench.bench.launch_builder import (
    FLAG_EVAL_INTERVAL,
    FLAG_EVAL_ITERS,
    FLAG_LOG_INTERVAL,
    FLAG_SEED,
    FLAG_TEST_DATA_PATH,
    FLAG_TRAIN_ITERS,
    LaunchConfig,
    build_run_command,
)
from moe_bench.bench.launcher import (
    STATE_FAILED,
    STATE_RUNNING,
    STATE_SUCCEEDED,
    _terminate_process_tree,
)
from moe_bench.bench.protocol import (
    CAPACITY_BY_NAME,
    CONFIRMATORY_SEEDS,
    DEV_SEED,
    EVAL_INTERVAL,
    EVAL_ITERS,
    LOG_INTERVAL,
    PLAN_KIND_DEV,
    TRAIN_ITERS,
    load_plan,
)
from moe_bench.bench.sweep import (
    _acquire_lock,
    _environment_fingerprint,
    _git_head,
    _release_lock,
    _safe_run_path,
    _source_fingerprint,
    _write_artifact_manifest,
)
from moe_bench.data import hashing, jsonlio
from moe_bench.data.errors import BenchError
from moe_bench.data.manifest import utc_now_iso

TIMING_PLAN_KIND = "timing"
TIMING_SEEDS = (DEV_SEED - 1, DEV_SEED, DEV_SEED + 1)
TIMING_ARMS = ("M0", "M1", "M2", "M3", "M4", "M6")
TIMING_CAPACITIES = ("disabled", "slack_125", "nominal_100", "stress_075")
TIMING_PHASES = ("pilot", "matrix", "sentinel")
DEFAULT_PHASE_STEPS = {"pilot": 15, "matrix": 10, "sentinel": 10}
EVIDENCE_STATUS = "non_evidence_timing_only"

TIMING_MANIFEST = "timing_manifest.json"
TIMING_REGISTRY = "_timing/state.json"
TIMING_LOCK = "_timing/timing.lock"
TIMING_SUMMARY = "timing_summary.json"
REGISTRY_VERSION = 1

_ITERATION_RE = re.compile(
    r"\biteration\s+(\d+)\s*/\s*(\d+)\b.*?"
    r"elapsed time per iteration \(ms\):\s*([0-9.eE+-]+)",
    re.IGNORECASE,
)
_SKIPPED_RE = re.compile(
    r"number of skipped iterations:\s*(\d+)", re.IGNORECASE
)
_NAN_RE = re.compile(r"number of nan iterations:\s*(\d+)", re.IGNORECASE)
_VALIDATION_RE = re.compile(r"\bvalidation loss at iteration\s+\d+", re.IGNORECASE)


@dataclass(frozen=True)
class TimingSpec:
    """One ordered timing run in a phase."""

    index: int
    phase: str
    role: str
    arm_id: str
    capacity_name: str
    seed: int
    steps: int

    @property
    def run_id(self) -> str:
        return (
            f"timing-{self.phase}-{self.index:02d}-{self.arm_id}-"
            f"{self.capacity_name}-seed{self.seed}-steps{self.steps}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "phase": self.phase,
            "role": self.role,
            "arm_id": self.arm_id,
            "capacity_name": self.capacity_name,
            "capacity_factor": CAPACITY_BY_NAME[self.capacity_name].factor,
            "seed": self.seed,
            "steps": self.steps,
            "run_id": self.run_id,
        }


def timing_specs(phase: str, steps: int) -> tuple[TimingSpec, ...]:
    """Return the deterministic, balanced order for one timing phase.

    Pilot runs the two expected extremes.  Matrix runs every arm/capacity
    cell once on the dev seed, rotating capacity order by arm so session
    drift is not assigned to one capacity, with the M3 stress reference at
    both ends.  Sentinel runs three representative cells on the two
    non-confirmatory neighbour seeds in an interleaved order.
    """

    if phase not in TIMING_PHASES:
        raise BenchError(f"timing phase must be one of {TIMING_PHASES}, got {phase!r}.")
    if type(steps) is not int or steps < 5 or steps > 30:
        raise BenchError("timing steps must be an integer between 5 and 30.")

    raw: list[tuple[str, str, str, int]] = []
    if phase == "pilot":
        raw = [
            ("pilot_extreme", "M0", "disabled", DEV_SEED),
            ("pilot_extreme", "M4", "stress_075", DEV_SEED),
        ]
    elif phase == "matrix":
        raw.append(("drift_reference_start", "M3", "stress_075", DEV_SEED))
        for arm_index, arm_id in enumerate(TIMING_ARMS):
            rotation = arm_index % len(TIMING_CAPACITIES)
            capacities = (
                TIMING_CAPACITIES[rotation:] + TIMING_CAPACITIES[:rotation]
            )
            for capacity_name in capacities:
                role = (
                    "drift_reference_matrix"
                    if (arm_id, capacity_name) == ("M3", "stress_075")
                    else "matrix"
                )
                raw.append((role, arm_id, capacity_name, DEV_SEED))
        raw.append(("drift_reference_end", "M3", "stress_075", DEV_SEED))
    else:
        raw = [
            ("seed_sentinel", "M0", "disabled", DEV_SEED - 1),
            ("seed_sentinel", "M3", "stress_075", DEV_SEED + 1),
            ("seed_sentinel", "M4", "stress_075", DEV_SEED - 1),
            ("seed_sentinel", "M0", "disabled", DEV_SEED + 1),
            ("seed_sentinel", "M3", "stress_075", DEV_SEED - 1),
            ("seed_sentinel", "M4", "stress_075", DEV_SEED + 1),
        ]
    return tuple(
        TimingSpec(
            index=index,
            phase=phase,
            role=role,
            arm_id=arm_id,
            capacity_name=capacity_name,
            seed=seed,
            steps=steps,
        )
        for index, (role, arm_id, capacity_name, seed) in enumerate(raw, start=1)
    )


def _flag_value(argv: Sequence[str], flag: str) -> str:
    positions = [index for index, item in enumerate(argv) if item == flag]
    if len(positions) != 1:
        raise BenchError(
            f"timing transform requires exactly one {flag} in the builder argv; "
            f"found {len(positions)}."
        )
    position = positions[0]
    if position + 1 >= len(argv):
        raise BenchError(f"builder argv ends after {flag} with no value.")
    return argv[position + 1]


def _replace_flag(argv: list[str], flag: str, value: str) -> str:
    old = _flag_value(argv, flag)
    argv[argv.index(flag) + 1] = value
    return old


def transform_command_for_timing(
    command: Mapping[str, Any], spec: TimingSpec
) -> dict[str, Any]:
    """Apply only the recorded timing overrides to a builder command."""

    if spec.seed not in TIMING_SEEDS or spec.seed in CONFIRMATORY_SEEDS:
        raise BenchError(f"timing seed {spec.seed} is not a permitted timing seed.")
    if command.get("arm_id") != spec.arm_id:
        raise BenchError(
            f"builder command arm {command.get('arm_id')!r} does not match "
            f"timing spec arm {spec.arm_id!r}."
        )
    if command.get("plan_kind") != PLAN_KIND_DEV:
        raise BenchError("timing commands must derive from the seed-999 dev plan.")
    if command.get("scope") != "global":
        raise BenchError("timing commands must use the frozen global scope.")

    original_argv = list(command["argv"])
    original_env = dict(command["env"])
    if FLAG_TEST_DATA_PATH in original_argv:
        raise BenchError("timing commands must never carry --test-data-path.")
    expected_original = {
        FLAG_TRAIN_ITERS: str(TRAIN_ITERS),
        FLAG_EVAL_INTERVAL: str(EVAL_INTERVAL),
        FLAG_EVAL_ITERS: str(EVAL_ITERS),
        FLAG_LOG_INTERVAL: str(LOG_INTERVAL),
        FLAG_SEED: str(DEV_SEED),
    }
    for flag, expected in expected_original.items():
        actual = _flag_value(original_argv, flag)
        if actual != expected:
            raise BenchError(
                f"builder argv {flag}={actual!r}; timing transform expected "
                f"the frozen dev value {expected!r}."
            )
    expected_env = {
        "MOE_BENCH_EXPERIMENT": "1",
        "MOE_BENCH_SCOPE": "global",
        "MOE_BENCH_SEED": str(DEV_SEED),
        "MOE_BENCH_PLAN_KIND": PLAN_KIND_DEV,
        "MOE_SDPA": "1",
    }
    for key, expected in expected_env.items():
        if original_env.get(key) != expected:
            raise BenchError(
                f"builder env {key}={original_env.get(key)!r}; timing "
                f"transform expected {expected!r}."
            )
    if original_env.get("MOE_BENCH_RUN_ID") != command.get("cell_id"):
        raise BenchError("builder env run id does not match its dev-plan cell id.")

    argv = list(original_argv)
    env = dict(original_env)
    diff: list[dict[str, Any]] = []

    argv_overrides = (
        (FLAG_TRAIN_ITERS, str(spec.steps), "short timing horizon"),
        (
            FLAG_EVAL_INTERVAL,
            str(spec.steps + 1),
            "no in-loop evaluation during timing",
        ),
        (FLAG_EVAL_ITERS, "0", "disable validation and post-loop evaluation"),
        (FLAG_LOG_INTERVAL, "1", "record every optimizer step"),
        (FLAG_SEED, str(spec.seed), "timing seed"),
    )
    for flag, value, reason in argv_overrides:
        old = _replace_flag(argv, flag, value)
        if old != value:
            diff.append(
                {
                    "kind": "argv",
                    "name": flag,
                    "from": old,
                    "to": value,
                    "reason": reason,
                }
            )

    env_overrides = {
        "MOE_BENCH_SEED": str(spec.seed),
        "MOE_BENCH_PLAN_KIND": TIMING_PLAN_KIND,
        "MOE_BENCH_RUN_ID": spec.run_id,
        "MOE_BENCH_TIMING_ONLY": "1",
        # The optional expert-padding hook is inherited-environment state in
        # ordinary sweeps.  Timing must measure the builder's frozen path,
        # so pin it off explicitly rather than silently inheriting 8/16.
        "MOE_BENCH_PAD_EXPERTS_TO": "0",
    }
    for key, value in env_overrides.items():
        old = env.get(key)
        env[key] = value
        if old != value:
            diff.append(
                {
                    "kind": "env",
                    "name": key,
                    "from": old,
                    "to": value,
                    "reason": "timing-only identity and frozen-path pinning",
                }
            )

    # Triple-check the transform: restoring the recorded argv/env values
    # must reproduce the builder command exactly.  This catches accidental
    # edits outside the allowlisted overrides if this code changes later.
    restored_argv = list(argv)
    for flag, expected in expected_original.items():
        _replace_flag(restored_argv, flag, expected)
    if restored_argv != original_argv:
        raise BenchError("timing argv transform changed a non-allowlisted argument.")
    restored_env = dict(env)
    for key in env_overrides:
        if key in original_env:
            restored_env[key] = original_env[key]
        else:
            restored_env.pop(key, None)
    if restored_env != original_env:
        raise BenchError("timing env transform changed a non-allowlisted variable.")

    return {
        "spec": spec.to_dict(),
        "source_cell_id": command["cell_id"],
        "arm_id": command["arm_id"],
        "signal": command["signal"],
        "original_argv": original_argv,
        "original_env": original_env,
        "argv": argv,
        "env": env,
        "diff": diff,
        "evidence_status": EVIDENCE_STATUS,
    }


def parse_megatron_timing_log(text: str, *, expected_steps: int) -> list[dict[str, Any]]:
    """Parse and strictly validate per-step Megatron timing lines."""

    if _VALIDATION_RE.search(text):
        raise BenchError(
            "timing log contains a validation evaluation; eval was not disabled."
        )
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        match = _ITERATION_RE.search(line)
        if not match:
            continue
        iteration = int(match.group(1))
        denominator = int(match.group(2))
        elapsed_s = float(match.group(3)) / 1000.0
        skipped_match = _SKIPPED_RE.search(line)
        nan_match = _NAN_RE.search(line)
        if skipped_match is None or nan_match is None:
            raise BenchError(
                f"iteration {iteration} timing line lacks skipped/nan counts."
            )
        if denominator != expected_steps:
            raise BenchError(
                f"iteration {iteration} denominator is {denominator}; "
                f"expected timing steps {expected_steps}."
            )
        if not math.isfinite(elapsed_s) or elapsed_s <= 0:
            raise BenchError(f"iteration {iteration} elapsed time is not positive.")
        rows.append(
            {
                "iteration": iteration,
                "elapsed_s": elapsed_s,
                "skipped_iterations": int(skipped_match.group(1)),
                "nan_iterations": int(nan_match.group(1)),
            }
        )
    iterations = [row["iteration"] for row in rows]
    if iterations != list(range(1, expected_steps + 1)):
        raise BenchError(
            f"timing log iterations are {iterations}; expected exactly "
            f"1..{expected_steps} once each."
        )
    bad = [
        row
        for row in rows
        if row["skipped_iterations"] != 0 or row["nan_iterations"] != 0
    ]
    if bad:
        raise BenchError(f"timing log has skipped/nan iterations: {bad}.")
    return rows


def _quantile(values: Sequence[float], probability: float) -> float:
    if not values:
        raise BenchError("cannot compute a quantile of no timing values.")
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def timing_stats(values: Sequence[float]) -> dict[str, Any]:
    """Distribution summary used for scheduling, never a single mean alone."""

    numeric = [float(value) for value in values]
    if not numeric or any(not math.isfinite(value) or value <= 0 for value in numeric):
        raise BenchError("timing values must be positive finite numbers.")
    median = statistics.median(numeric)
    return {
        "count": len(numeric),
        "min_s": min(numeric),
        "median_s": median,
        "mean_s": statistics.fmean(numeric),
        "p90_s": _quantile(numeric, 0.90),
        "p95_s": _quantile(numeric, 0.95),
        "max_s": max(numeric),
        "stdev_s": statistics.pstdev(numeric) if len(numeric) > 1 else 0.0,
        "coefficient_of_variation": (
            statistics.pstdev(numeric) / statistics.fmean(numeric)
            if len(numeric) > 1
            else 0.0
        ),
    }


def _linear_trend_s_per_step(rows: Sequence[Mapping[str, Any]]) -> float | None:
    if len(rows) < 3:
        return None
    xs = [float(row["iteration"]) for row in rows]
    ys = [float(row["elapsed_s"]) for row in rows]
    x_mean = statistics.fmean(xs)
    y_mean = statistics.fmean(ys)
    denominator = sum((x - x_mean) ** 2 for x in xs)
    if denominator == 0:
        return None
    return sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / denominator


_GPU_QUERY_FIELDS = (
    "index",
    "name",
    "memory.total",
    "memory.used",
    "utilization.gpu",
    "temperature.gpu",
    "power.draw",
    "clocks.sm",
    "clocks.mem",
)


def parse_nvidia_smi_csv(text: str) -> list[dict[str, Any]]:
    """Parse the fixed nvidia-smi CSV query used by the timing harness."""

    rows: list[dict[str, Any]] = []
    reader = csv.reader(io.StringIO(text.strip()))
    for fields in reader:
        if not fields or all(not field.strip() for field in fields):
            continue
        if len(fields) != len(_GPU_QUERY_FIELDS):
            raise BenchError(
                f"nvidia-smi returned {len(fields)} fields; expected "
                f"{len(_GPU_QUERY_FIELDS)}: {fields!r}."
            )
        row: dict[str, Any] = {}
        for name, raw in zip(_GPU_QUERY_FIELDS, fields):
            value = raw.strip()
            if name == "name":
                row[name] = value
                continue
            try:
                row[name] = float(value)
            except ValueError:
                row[name] = value
        rows.append(row)
    if not rows:
        raise BenchError("nvidia-smi returned no GPU rows.")
    return rows


def query_gpu_state() -> dict[str, Any]:
    """Read one GPU telemetry sample; errors are explicit, never hidden."""

    command = [
        "nvidia-smi",
        f"--query-gpu={','.join(_GPU_QUERY_FIELDS)}",
        "--format=csv,noheader,nounits",
    ]
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, check=False, timeout=5
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "gpus": []}
    if completed.returncode != 0:
        return {
            "ok": False,
            "error": completed.stderr.strip() or f"exit {completed.returncode}",
            "gpus": [],
        }
    try:
        gpus = parse_nvidia_smi_csv(completed.stdout)
    except BenchError as exc:
        return {"ok": False, "error": str(exc), "gpus": []}
    return {"ok": True, "error": None, "gpus": gpus}


def _gpu_sample_summary(samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    ok_samples = [sample for sample in samples if sample.get("ok")]
    gpus = [gpu for sample in ok_samples for gpu in sample.get("gpus", [])]
    if not gpus:
        return {"ok": False, "sample_count": len(samples), "ok_sample_count": 0}
    names = sorted({str(gpu.get("name")) for gpu in gpus})
    summary: dict[str, Any] = {
        "ok": True,
        "sample_count": len(samples),
        "ok_sample_count": len(ok_samples),
        "gpu_names": names,
        "gpu_count_max": max(len(sample.get("gpus", [])) for sample in ok_samples),
    }
    for field in (
        "memory.total",
        "memory.used",
        "utilization.gpu",
        "temperature.gpu",
        "power.draw",
        "clocks.sm",
        "clocks.mem",
    ):
        values = [
            float(gpu[field])
            for gpu in gpus
            if isinstance(gpu.get(field), (int, float))
            and not isinstance(gpu.get(field), bool)
        ]
        if values:
            summary[field] = {
                "min": min(values),
                "median": statistics.median(values),
                "max": max(values),
            }
    return summary


def _validate_timing_config(config: LaunchConfig) -> None:
    if config.nproc_per_node != 1:
        raise BenchError("timing runs are single-GPU only: nproc_per_node must be 1.")
    if config.device_ids not in (None, "0"):
        raise BenchError("timing runs must use the default GPU or device 0 only.")
    if config.data_test_prefix is not None:
        raise BenchError("timing runs must not carry a test data prefix.")
    if config.extra_args:
        raise BenchError("timing runs do not accept extra Megatron arguments.")
    if config.scope != "global":
        raise BenchError("timing runs must use the frozen global scope.")
    if not config.allow_incomplete_plan:
        raise BenchError(
            "timing runs derive from the incomplete dev plan; set the explicit "
            "dev allowance in LaunchConfig."
        )
    for label, prefix in (
        ("train", config.data_train_prefix),
        ("valid", config.data_valid_prefix),
    ):
        if "test" in Path(prefix).name.lower().split("_"):
            raise BenchError(f"timing {label} prefix names a test split: {prefix}.")


def _validate_dev_plan(plan: Mapping[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    if plan.get("plan_kind") != PLAN_KIND_DEV:
        raise BenchError("timing requires the seed-999 dev plan.")
    cells = plan.get("cells")
    if not isinstance(cells, list) or len(cells) != 24:
        raise BenchError(
            "timing requires a dev plan with exactly 24 cells "
            "(6 arms x 4 capacities x seed 999)."
        )
    by_arm_capacity: dict[tuple[str, str], dict[str, Any]] = {}
    for cell in cells:
        if not isinstance(cell, Mapping):
            raise BenchError("dev plan contains a malformed cell.")
        key = (str(cell.get("arm_id")), str(cell.get("capacity_name")))
        if key in by_arm_capacity:
            raise BenchError(f"dev plan duplicates timing cell {key}.")
        if cell.get("seed") != DEV_SEED:
            raise BenchError(f"dev plan cell {key} seed is not {DEV_SEED}.")
        by_arm_capacity[key] = dict(cell)
    expected = {
        (arm_id, capacity_name)
        for arm_id in TIMING_ARMS
        for capacity_name in TIMING_CAPACITIES
    }
    if set(by_arm_capacity) != expected:
        raise BenchError(
            "dev plan timing cells differ from the frozen 6x4 matrix: "
            f"missing={sorted(expected - set(by_arm_capacity))}, "
            f"extra={sorted(set(by_arm_capacity) - expected)}."
        )
    return by_arm_capacity


def build_timing_manifest(
    plan_path: Path,
    out_root: Path,
    config: LaunchConfig,
    *,
    phase: str,
    steps: int | None = None,
    warmup_steps: int = 2,
    timeout_s: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Build and validate a complete timing phase without creating outputs."""

    if phase not in TIMING_PHASES:
        raise BenchError(f"timing phase must be one of {TIMING_PHASES}, got {phase!r}.")
    resolved_steps = DEFAULT_PHASE_STEPS[phase] if steps is None else steps
    if type(warmup_steps) is not int or warmup_steps < 0:
        raise BenchError("warmup_steps must be a nonnegative integer.")
    if resolved_steps - warmup_steps < 3:
        raise BenchError("timing design needs at least 3 measured steps after warmup.")
    if timeout_s is None:
        timeout_s = float(max(900, resolved_steps * 75 + 300))
    if timeout_s <= 0 or not math.isfinite(timeout_s):
        raise BenchError("timeout_s must be positive and finite.")
    _validate_timing_config(config)

    plan_path = Path(plan_path).resolve()
    plan = load_plan(plan_path)
    cells = _validate_dev_plan(plan)
    specs = timing_specs(phase, resolved_steps)
    commands: list[dict[str, Any]] = []
    for spec in specs:
        cell = cells[(spec.arm_id, spec.capacity_name)]
        command = build_run_command(plan, cell["cell_id"], config)
        commands.append(transform_command_for_timing(command, spec))

    package_root = Path(__file__).resolve().parents[1]
    project_root = package_root.parents[1]
    manifest = {
        "schema_version": 1,
        "kind": "timing_only",
        "evidence_status": EVIDENCE_STATUS,
        "created_at_utc": utc_now_iso(),
        "phase": phase,
        "steps_per_run": resolved_steps,
        "warmup_steps_discarded_for_primary_stats": warmup_steps,
        "timeout_s_per_run": timeout_s,
        "plan_path": str(plan_path),
        "plan_sha256": hashing.sha256_file(plan_path),
        "protocol_hash": plan["protocol_hash"],
        "moe_bench_version": __version__,
        "python": sys.executable,
        "python_version": platform.python_version(),
        "source_sha256": _source_fingerprint(),
        "inherited_environment_sha256": _environment_fingerprint(),
        "project_git_head": _git_head(project_root),
        "megatron_git_head": _git_head(config.megatron_root),
        "working_directory": str(Path.cwd()),
        "run_root": str(Path(out_root).resolve()),
        "launch": {
            "megatron_root": str(config.megatron_root),
            "megatron_script": (
                str(config.megatron_script) if config.megatron_script else None
            ),
            "nproc_per_node": config.nproc_per_node,
            "device_ids": config.device_ids,
            "data_train_prefix": str(config.data_train_prefix),
            "data_valid_prefix": str(config.data_valid_prefix),
            "tokenizer_dir": str(config.tokenizer_dir),
            "sitecustomize_dir": str(config.sitecustomize_dir),
            "scope": config.scope,
        },
        "design": {
            "arms": list(TIMING_ARMS),
            "capacities": list(TIMING_CAPACITIES),
            "timing_seeds": list(TIMING_SEEDS),
            "confirmatory_seeds_excluded": list(CONFIRMATORY_SEEDS),
            "eval": "disabled (--eval-iters 0; interval beyond horizon)",
            "log_interval": 1,
            "expert_padding": "off (MOE_BENCH_PAD_EXPERTS_TO=0)",
            "purpose": "scheduling and re-timing decisions only",
        },
        "expected_runs": len(commands),
        "commands": commands,
    }
    return manifest, plan, commands


def _run_timing_preflight(
    plan: Mapping[str, Any], config: LaunchConfig
) -> list[dict[str, str]]:
    """Fail closed on GPU/patch/data state before allocating timing outputs."""

    from moe_bench.bench.adapters.patch import (
        COMBINED_PATCH_SHA256,
        PATCHED_RELATIVE_PATHS,
    )
    from moe_bench.bench.preflight import FAIL, PASS, SKIPPED, run_preflight

    results = run_preflight(
        plan=plan,
        megatron_root=config.megatron_root,
        allowed_patch_paths=list(PATCHED_RELATIVE_PATHS),
        patch_sha256=COMBINED_PATCH_SHA256,
        required_gpus=1,
        export_prefixes=[config.data_train_prefix, config.data_valid_prefix],
        require_complete_plan=False,
    )
    failures: list[str] = []
    for result in results:
        if result.status == FAIL:
            failures.append(f"{result.name}: {result.detail}")
        elif result.status == SKIPPED and result.name != "plan_ready":
            failures.append(f"{result.name}: SKIPPED {result.detail}")
        elif result.status not in (PASS, SKIPPED):
            failures.append(f"{result.name}: unknown status {result.status!r}")
    if failures:
        raise BenchError("timing preflight failed:\n" + "\n".join(failures))
    return [
        {"name": result.name, "status": result.status, "detail": result.detail}
        for result in results
    ]


def _assert_timing_runtime_unchanged(
    manifest: Mapping[str, Any], config: LaunchConfig
) -> None:
    if _source_fingerprint() != manifest["source_sha256"]:
        raise BenchError("moe-bench source changed during timing; stopping.")
    if _environment_fingerprint() != manifest["inherited_environment_sha256"]:
        raise BenchError("inherited environment changed during timing; stopping.")
    if _git_head(config.megatron_root) != manifest["megatron_git_head"]:
        raise BenchError("Megatron HEAD changed during timing; stopping.")


def _timing_environment(
    command: Mapping[str, Any], run_dir: Path, config: LaunchConfig
) -> dict[str, str]:
    """Sanitize inherited adapter state, then bind the timing command env."""

    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("MOE_BENCH_")
        and key not in {"MOE_SDPA", "RANK", "LOCAL_RANK", "WORLD_SIZE"}
    }
    env.update(dict(command["env"]))
    env["MOE_BENCH_TELEMETRY_DIR"] = str(Path(run_dir) / "telemetry")
    parts = [str(config.sitecustomize_dir), str(config.megatron_root)]
    existing_pythonpath = os.environ.get("PYTHONPATH", "")
    if existing_pythonpath:
        parts.append(existing_pythonpath)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


def _validate_timing_artifacts(
    run_dir: Path,
    command: Mapping[str, Any],
    *,
    stdout_text: str,
    duration_s: float,
    log_events: Sequence[Mapping[str, Any]],
    warmup_steps: int,
) -> dict[str, Any]:
    spec = command["spec"]
    steps = int(spec["steps"])
    rows = parse_megatron_timing_log(stdout_text, expected_steps=steps)

    arrival_by_iteration: dict[int, float] = {}
    for event in log_events:
        if event.get("stream") != "stdout":
            continue
        match = _ITERATION_RE.search(str(event.get("line", "")))
        if match:
            arrival_by_iteration[int(match.group(1))] = float(
                event["elapsed_s"]
            )
    if sorted(arrival_by_iteration) != list(range(1, steps + 1)):
        raise BenchError(
            "timestamped stdout events do not contain every timing iteration."
        )
    for row in rows:
        row["log_arrival_s"] = arrival_by_iteration[row["iteration"]]

    runtime_path = run_dir / "telemetry" / "adapter_runtime.json"
    if not runtime_path.is_file():
        raise BenchError("timing run produced no telemetry/adapter_runtime.json.")
    runtime = jsonlio.read_json(runtime_path)
    expected_runtime = {
        "arm": command["signal"],
        "scope": "global",
        "run_id": spec["run_id"],
        "seed": spec["seed"],
        "plan_kind": TIMING_PLAN_KIND,
        "timing_only": True,
        "evidence_status": EVIDENCE_STATUS,
        "world_size": 1,
        "pad_experts_multiple": 0,
    }
    for key, expected in expected_runtime.items():
        if runtime.get(key) != expected:
            raise BenchError(
                f"adapter runtime {key}={runtime.get(key)!r}; expected {expected!r}."
            )
    if runtime.get("cuda_available") is not True:
        raise BenchError("adapter runtime does not confirm CUDA availability.")
    if runtime.get("sdpa_mask_cache") is not True:
        raise BenchError("adapter runtime does not confirm the SDPA mask cache.")
    if runtime.get("megatron_sha") != "62c063f2b731b57b1c2031b2b4f4c6a769271ccb":
        raise BenchError("adapter runtime Megatron SHA is not the pinned commit.")

    telemetry_dir = run_dir / "telemetry"
    rank_files = sorted(telemetry_dir.glob("rank*.jsonl"))
    if [path.name for path in rank_files] != ["rank00000.jsonl"]:
        raise BenchError(
            f"timing telemetry rank files are {[p.name for p in rank_files]}; "
            "expected exactly rank00000.jsonl."
        )
    telemetry_rows = jsonlio.read_jsonl(rank_files[0])
    expected_rows = steps * 12
    if len(telemetry_rows) != expected_rows:
        raise BenchError(
            f"timing telemetry has {len(telemetry_rows)} rows; expected "
            f"{expected_rows} ({steps} steps x 12 layers)."
        )
    step_layers = {
        (row.get("step"), row.get("layer_id")) for row in telemetry_rows
    }
    expected_step_layers = {
        (step, layer) for step in range(1, steps + 1) for layer in range(12)
    }
    if step_layers != expected_step_layers:
        raise BenchError("timing telemetry step/layer grid is incomplete or duplicated.")
    for row in telemetry_rows:
        if (
            row.get("run_id") != spec["run_id"]
            or row.get("seed") != spec["seed"]
            or row.get("arm") != command["signal"]
        ):
            raise BenchError(
                "timing telemetry row identity does not match the timing spec."
            )
    pairing_files = sorted(telemetry_dir.glob("pairing_rank*.json"))
    if not pairing_files:
        raise BenchError("timing run produced no pairing record.")

    measured = rows[warmup_steps:]
    if len(measured) < 3:
        raise BenchError("timing run has fewer than 3 measured steps after warmup.")
    sensitivity: dict[str, Any] = {}
    for discard in range(0, min(3, steps - 3) + 1):
        sensitivity[str(discard)] = timing_stats(
            [row["elapsed_s"] for row in rows[discard:]]
        )
    step_sum_s = sum(row["elapsed_s"] for row in rows)
    first_arrival_s = arrival_by_iteration[1]
    last_arrival_s = arrival_by_iteration[steps]
    return {
        "schema_version": 1,
        "evidence_status": EVIDENCE_STATUS,
        "spec": spec,
        "source_cell_id": command["source_cell_id"],
        "duration_s": duration_s,
        "step_rows": rows,
        "warmup_steps_discarded_for_primary_stats": warmup_steps,
        "primary_step_stats": timing_stats(
            [row["elapsed_s"] for row in measured]
        ),
        "warmup_sensitivity": sensitivity,
        "trend_s_per_step_after_warmup": _linear_trend_s_per_step(measured),
        "overhead": {
            "first_iteration_log_arrival_s": first_arrival_s,
            "startup_before_first_step_approx_s": first_arrival_s
            - rows[0]["elapsed_s"],
            "last_iteration_log_arrival_s": last_arrival_s,
            "finalize_after_last_log_s": duration_s - last_arrival_s,
            "sum_megatron_step_elapsed_s": step_sum_s,
            "non_step_process_overhead_s": duration_s - step_sum_s,
            "note": (
                "Megatron interval timer starts after model/data setup and "
                "excludes evaluation; log arrival can include stdout "
                "buffering. Overhead is therefore an operational bound, "
                "not a pure startup measurement."
            ),
        },
        "adapter_runtime": runtime,
        "telemetry_rows": len(telemetry_rows),
        "pairing_files": [path.name for path in pairing_files],
    }


def _execute_timing_run(
    command: Mapping[str, Any],
    run_dir: Path,
    config: LaunchConfig,
    *,
    timeout_s: float,
    warmup_steps: int,
    require_gpu_telemetry: bool = True,
) -> dict[str, Any]:
    """Execute one timing command with timestamped logs and GPU sampling."""

    run_dir = Path(run_dir)
    logs_dir = run_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    env = _timing_environment(command, run_dir, config)
    jsonlio.write_json_atomic(
        run_dir / "invocation.json",
        {
            "evidence_status": EVIDENCE_STATUS,
            "spec": command["spec"],
            "source_cell_id": command["source_cell_id"],
            "original_argv": command["original_argv"],
            "original_env": command["original_env"],
            "argv": command["argv"],
            "environment_overrides": env,
            "diff": command["diff"],
            "timeout_s": timeout_s,
            "working_directory": str(Path.cwd()),
            "created_at_utc": utc_now_iso(),
        },
    )

    gpu_before = query_gpu_state()
    if require_gpu_telemetry and not gpu_before["ok"]:
        raise BenchError(
            f"GPU telemetry unavailable before timing run: {gpu_before['error']}"
        )
    if require_gpu_telemetry and len(gpu_before["gpus"]) != 1:
        raise BenchError(
            f"timing requires exactly one visible GPU; nvidia-smi reports "
            f"{len(gpu_before['gpus'])}."
        )

    started_monotonic = time.monotonic()
    started_at = utc_now_iso()
    jsonlio.write_json_atomic(
        run_dir / "state.json",
        {
            "state": STATE_RUNNING,
            "evidence_status": EVIDENCE_STATUS,
            "argv": list(command["argv"]),
            "started_at": started_at,
            "pid": os.getpid(),
            "timeout_s": timeout_s,
        },
    )

    log_events: list[dict[str, Any]] = []
    gpu_samples: list[dict[str, Any]] = [
        {"elapsed_s": 0.0, "phase": "before", **gpu_before}
    ]
    stop_sampling = threading.Event()

    def sample_gpu() -> None:
        while not stop_sampling.wait(10.0):
            sample = query_gpu_state()
            gpu_samples.append(
                {
                    "elapsed_s": time.monotonic() - started_monotonic,
                    "phase": "during",
                    **sample,
                }
            )

    sampler = threading.Thread(target=sample_gpu, daemon=True)
    sampler.start()

    exit_code: int | None = None
    failure: str | None = None
    interrupted = False
    stdout_path = logs_dir / "stdout.log"
    stderr_path = logs_dir / "stderr.log"
    events_path = logs_dir / "timestamped_events.jsonl"

    try:
        process = subprocess.Popen(  # noqa: S603 - argv-only by contract
            list(command["argv"]),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            cwd=str(Path.cwd()),
            start_new_session=os.name != "nt",
            creationflags=(
                subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
            ),
        )

        def pump(stream: Any, stream_name: str, raw_path: Path) -> None:
            with open(raw_path, "wb") as raw_handle:
                while True:
                    line = stream.readline()
                    if not line:
                        break
                    raw_handle.write(line)
                    raw_handle.flush()
                    log_events.append(
                        {
                            "elapsed_s": time.monotonic() - started_monotonic,
                            "utc": utc_now_iso(),
                            "stream": stream_name,
                            "line": line.decode("utf-8", errors="replace").rstrip("\n"),
                        }
                    )

        threads = [
            threading.Thread(
                target=pump, args=(process.stdout, "stdout", stdout_path), daemon=True
            ),
            threading.Thread(
                target=pump, args=(process.stderr, "stderr", stderr_path), daemon=True
            ),
        ]
        for thread in threads:
            thread.start()
        try:
            exit_code = int(process.wait(timeout=timeout_s))
        except subprocess.TimeoutExpired:
            failure = f"timeout after {timeout_s}s"
            _terminate_process_tree(process)
            exit_code = process.returncode
        except KeyboardInterrupt:
            failure = "interrupted by operator"
            interrupted = True
            _terminate_process_tree(process)
            exit_code = process.returncode
        for thread in threads:
            thread.join(timeout=10)
    except OSError as exc:
        failure = f"spawn failure: {exc}"
    finally:
        stop_sampling.set()
        sampler.join(timeout=6)

    duration_s = time.monotonic() - started_monotonic
    gpu_after = query_gpu_state()
    gpu_samples.append(
        {"elapsed_s": duration_s, "phase": "after", **gpu_after}
    )
    log_events.sort(key=lambda event: event["elapsed_s"])
    jsonlio.write_jsonl_atomic(events_path, log_events)
    jsonlio.write_jsonl_atomic(run_dir / "gpu_samples.jsonl", gpu_samples)

    result: dict[str, Any] | None = None
    if failure is None and exit_code == 0:
        try:
            stdout_text = stdout_path.read_text(encoding="utf-8", errors="replace")
            result = _validate_timing_artifacts(
                run_dir,
                command,
                stdout_text=stdout_text,
                duration_s=duration_s,
                log_events=log_events,
                warmup_steps=warmup_steps,
            )
            result["gpu"] = _gpu_sample_summary(gpu_samples)
            if require_gpu_telemetry and not result["gpu"]["ok"]:
                raise BenchError("no successful GPU telemetry sample was recorded.")
            jsonlio.write_json_atomic(run_dir / "timing_result.json", result)
        except Exception as exc:  # validation failure is a failed timing run
            failure = f"timing validation failed: {exc}"
    elif failure is None:
        failure = f"process exited with code {exit_code}"

    succeeded = failure is None and exit_code == 0 and result is not None
    state = {
        "state": STATE_SUCCEEDED if succeeded else STATE_FAILED,
        "evidence_status": EVIDENCE_STATUS,
        "argv": list(command["argv"]),
        "started_at": started_at,
        "ended_at": utc_now_iso(),
        "duration_s": round(duration_s, 3),
        "exit_code": exit_code,
        "failure": failure,
        "pid": os.getpid(),
    }
    jsonlio.write_json_atomic(run_dir / "state.json", state)
    _write_artifact_manifest(run_dir)
    if interrupted:
        raise KeyboardInterrupt
    return {"state": state, "result": result}


def _read_timing_registry(path: Path, manifest: Mapping[str, Any]) -> dict[str, Any]:
    if not path.exists():
        return {
            "registry_version": REGISTRY_VERSION,
            "evidence_status": EVIDENCE_STATUS,
            "phase": manifest["phase"],
            "plan_sha256": manifest["plan_sha256"],
            "protocol_hash": manifest["protocol_hash"],
            "runs": {},
        }
    registry = jsonlio.read_json(path)
    if registry.get("registry_version") != REGISTRY_VERSION:
        raise BenchError(f"unsupported timing registry at {path}.")
    if registry.get("evidence_status") != EVIDENCE_STATUS:
        raise BenchError("timing registry is not labelled non-evidence.")
    if registry.get("phase") != manifest["phase"]:
        raise BenchError("timing run root belongs to a different phase.")
    if registry.get("plan_sha256") != manifest["plan_sha256"]:
        raise BenchError("timing run root belongs to a different dev plan.")
    if registry.get("protocol_hash") != manifest["protocol_hash"]:
        raise BenchError("timing registry protocol hash does not match the plan.")
    if not isinstance(registry.get("runs"), dict):
        raise BenchError("timing registry has malformed run entries.")
    return registry


def _save_timing_registry(path: Path, registry: Mapping[str, Any]) -> None:
    jsonlio.write_json_atomic(path, dict(registry))


def _reconcile_timing_attempts(
    registry: dict[str, Any], out_root: Path, registry_path: Path
) -> None:
    changed = False
    for run_id, entry in registry["runs"].items():
        if not isinstance(entry, dict) or not isinstance(entry.get("attempts"), list):
            raise BenchError(f"timing registry entry {run_id} is malformed.")
        for attempt in entry["attempts"]:
            if not isinstance(attempt, dict):
                raise BenchError(f"timing registry attempt for {run_id} is malformed.")
            if attempt.get("status") not in ("ALLOCATING", STATE_RUNNING):
                continue
            run_dir = _safe_run_path(out_root, str(attempt["run_dir"]))
            state_path = run_dir / "state.json"
            if state_path.is_file():
                state = jsonlio.read_json(state_path)
                if state.get("state") in (STATE_SUCCEEDED, STATE_FAILED):
                    attempt.update(
                        {
                            "status": state["state"],
                            "ended_at": state.get("ended_at", utc_now_iso()),
                            "exit_code": state.get("exit_code"),
                            "failure": state.get("failure"),
                        }
                    )
                else:
                    failure = "runner stopped before a terminal state was recorded"
                    state.update(
                        {
                            "state": STATE_FAILED,
                            "failure": failure,
                            "ended_at": utc_now_iso(),
                        }
                    )
                    jsonlio.write_json_atomic(state_path, state)
                    attempt.update(
                        {
                            "status": STATE_FAILED,
                            "ended_at": utc_now_iso(),
                            "failure": failure,
                        }
                    )
            else:
                run_dir.mkdir(parents=True, exist_ok=True)
                failure = "runner stopped before the run directory was initialized"
                jsonlio.write_json_atomic(
                    state_path,
                    {
                        "state": STATE_FAILED,
                        "evidence_status": EVIDENCE_STATUS,
                        "failure": failure,
                        "ended_at": utc_now_iso(),
                    },
                )
                attempt.update(
                    {
                        "status": STATE_FAILED,
                        "ended_at": utc_now_iso(),
                        "failure": failure,
                    }
                )
            if not (run_dir / "artifact_manifest.json").is_file():
                _write_artifact_manifest(run_dir)
            changed = True
    if changed:
        _save_timing_registry(registry_path, registry)


def run_timing_phase(
    plan_path: Path,
    out_root: Path,
    config: LaunchConfig,
    *,
    phase: str,
    steps: int | None = None,
    warmup_steps: int = 2,
    timeout_s: float | None = None,
    dry_run: bool = False,
    require_gpu_telemetry: bool = True,
) -> dict[str, Any]:
    """Preview or sequentially execute one resumable timing phase.

    Execution stops at the first failed run.  A failed timing cell is never
    averaged away and later cells are not attempted until the failure is
    understood; rerunning the same command resumes succeeded runs and
    allocates a new attempt directory for the failed run.
    """

    manifest, plan, commands = build_timing_manifest(
        plan_path,
        out_root,
        config,
        phase=phase,
        steps=steps,
        warmup_steps=warmup_steps,
        timeout_s=timeout_s,
    )
    if dry_run:
        return {"dry_run": True, "manifest": manifest, "commands": commands}

    manifest["preflight"] = _run_timing_preflight(plan, config)
    if require_gpu_telemetry:
        gpu = query_gpu_state()
        if not gpu["ok"]:
            raise BenchError(f"GPU telemetry unavailable: {gpu['error']}")
        if len(gpu["gpus"]) != 1:
            raise BenchError(
                f"timing requires exactly one visible GPU; nvidia-smi reports "
                f"{len(gpu['gpus'])}."
            )
        manifest["gpu_before_phase"] = gpu

    out_root = Path(out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_path = out_root / TIMING_MANIFEST
    registry_path = out_root / TIMING_REGISTRY
    lock_path = out_root / TIMING_LOCK
    lock_fd = _acquire_lock(lock_path)
    try:
        compare = dict(manifest)
        compare.pop("created_at_utc", None)
        compare.pop("preflight", None)
        compare.pop("gpu_before_phase", None)
        if manifest_path.exists():
            stored = jsonlio.read_json(manifest_path)
            stored_compare = dict(stored)
            stored_compare.pop("created_at_utc", None)
            stored_compare.pop("preflight", None)
            stored_compare.pop("gpu_before_phase", None)
            if stored_compare != compare:
                raise BenchError(
                    "timing run root already contains a different manifest; "
                    "resume requires the same phase, steps, plan, commands, "
                    "source, environment, paths, and timeout."
                )
        else:
            jsonlio.write_json_atomic(manifest_path, manifest)

        registry = _read_timing_registry(registry_path, manifest)
        _reconcile_timing_attempts(registry, out_root, registry_path)
        results: list[dict[str, Any]] = []
        for command in commands:
            _assert_timing_runtime_unchanged(manifest, config)
            spec = command["spec"]
            run_id = spec["run_id"]
            entry = registry["runs"].setdefault(run_id, {"attempts": []})
            prior_success = next(
                (
                    attempt
                    for attempt in reversed(entry["attempts"])
                    if attempt.get("status") == STATE_SUCCEEDED
                ),
                None,
            )
            if prior_success is not None:
                results.append(
                    {
                        "run_id": run_id,
                        "status": "SKIPPED_SUCCEEDED",
                        "run_dir": prior_success["run_dir"],
                        "spec": spec,
                    }
                )
                continue

            attempt_number = len(entry["attempts"]) + 1
            relative_dir = (
                run_id
                if attempt_number == 1
                else f"{run_id}__attempt_{attempt_number:04d}"
            )
            attempt_record = {
                "attempt": attempt_number,
                "run_dir": relative_dir,
                "status": "ALLOCATING",
                "started_at": utc_now_iso(),
                "argv": command["argv"],
            }
            entry["attempts"].append(attempt_record)
            _save_timing_registry(registry_path, registry)

            run_dir = out_root / relative_dir
            try:
                run_dir.mkdir(parents=False, exist_ok=False)
            except OSError as exc:
                raise BenchError(
                    f"cannot create immutable timing run directory {run_dir}: {exc}"
                ) from exc
            jsonlio.write_json_atomic(
                run_dir / "timing_snapshot.json",
                {
                    "evidence_status": EVIDENCE_STATUS,
                    "manifest": str(manifest_path),
                    "spec": spec,
                    "source_cell_id": command["source_cell_id"],
                    "diff": command["diff"],
                },
            )
            try:
                execution = _execute_timing_run(
                    command,
                    run_dir,
                    config,
                    timeout_s=float(manifest["timeout_s_per_run"]),
                    warmup_steps=int(
                        manifest["warmup_steps_discarded_for_primary_stats"]
                    ),
                    require_gpu_telemetry=require_gpu_telemetry,
                )
            except KeyboardInterrupt:
                state = jsonlio.read_json(run_dir / "state.json")
                attempt_record.update(
                    {
                        "status": STATE_FAILED,
                        "ended_at": state.get("ended_at", utc_now_iso()),
                        "exit_code": state.get("exit_code"),
                        "failure": state.get("failure", "interrupted by operator"),
                    }
                )
                _save_timing_registry(registry_path, registry)
                raise
            state = execution["state"]
            attempt_record.update(
                {
                    "status": state["state"],
                    "ended_at": utc_now_iso(),
                    "exit_code": state.get("exit_code"),
                    "failure": state.get("failure"),
                }
            )
            _save_timing_registry(registry_path, registry)
            result_row = {
                "run_id": run_id,
                "status": state["state"],
                "run_dir": relative_dir,
                "spec": spec,
                "failure": state.get("failure"),
                "exit_code": state.get("exit_code"),
            }
            if execution["result"] is not None:
                result_row["primary_step_stats"] = execution["result"][
                    "primary_step_stats"
                ]
                result_row["overhead"] = execution["result"]["overhead"]
            results.append(result_row)
            if state["state"] != STATE_SUCCEEDED:
                break

        summary = summarize_timing_roots([out_root])
        jsonlio.write_json_atomic(out_root / TIMING_SUMMARY, summary)
        return {
            "dry_run": False,
            "phase": phase,
            "expected_runs": len(commands),
            "results": results,
            "registry": str(registry_path),
            "summary": summary,
            "preflight": manifest["preflight"],
        }
    finally:
        _release_lock(lock_fd, lock_path)


def _load_timing_results(out_root: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    out_root = Path(out_root).resolve()
    manifest_path = out_root / TIMING_MANIFEST
    registry_path = out_root / TIMING_REGISTRY
    if not manifest_path.is_file() or not registry_path.is_file():
        raise BenchError(
            f"timing root {out_root} lacks {TIMING_MANIFEST} or {TIMING_REGISTRY}."
        )
    manifest = jsonlio.read_json(manifest_path)
    if manifest.get("evidence_status") != EVIDENCE_STATUS:
        raise BenchError(f"timing manifest at {manifest_path} is not non-evidence.")
    registry = _read_timing_registry(registry_path, manifest)
    results: list[dict[str, Any]] = []
    for command in manifest["commands"]:
        run_id = command["spec"]["run_id"]
        entry = registry["runs"].get(run_id, {"attempts": []})
        success = next(
            (
                attempt
                for attempt in reversed(entry.get("attempts", []))
                if attempt.get("status") == STATE_SUCCEEDED
            ),
            None,
        )
        if success is None:
            continue
        run_dir = _safe_run_path(out_root, str(success["run_dir"]))
        result_path = run_dir / "timing_result.json"
        if not result_path.is_file():
            raise BenchError(
                f"succeeded timing run {run_id} lacks timing_result.json."
            )
        result = jsonlio.read_json(result_path)
        if result.get("evidence_status") != EVIDENCE_STATUS:
            raise BenchError(f"timing result {run_id} is not labelled non-evidence.")
        result = dict(result)
        result["phase"] = manifest["phase"]
        result["run_root"] = str(out_root)
        result["run_dir"] = str(success["run_dir"])
        results.append(result)
    return manifest, results


def _result_key(result: Mapping[str, Any]) -> tuple[str, str, int]:
    spec = result["spec"]
    return (str(spec["arm_id"]), str(spec["capacity_name"]), int(spec["seed"]))


def _predicted_cell_s(result: Mapping[str, Any], *, statistic: str) -> float:
    overhead = float(result["overhead"]["non_step_process_overhead_s"])
    # Overhead can be slightly negative if Megatron's interval timer and
    # process wall clock disagree through buffering; never let that create
    # an optimistic scheduling bound.
    overhead = max(0.0, overhead)
    return overhead + 100.0 * float(result["primary_step_stats"][statistic])


def _canonical_timing_result(
    grouped: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Pick the matrix occurrence, not a drift-reference repeat."""

    for role in ("matrix", "drift_reference_matrix", "pilot_extreme", "seed_sentinel"):
        for item in grouped:
            if item["spec"]["role"] == role:
                return item
    return grouped[-1]


def summarize_timing_roots(
    out_roots: Sequence[Path],
    *,
    eval_allowance_s_per_cell: float | None = None,
    session_overhead_s: float | None = None,
    session_budget_s: float = 5.0 * 3600.0,
    required_spare_s: float = 30.0 * 60.0,
) -> dict[str, Any]:
    """Aggregate timing roots into scheduling bounds and sensitivity checks."""

    if not out_roots:
        raise BenchError("at least one timing root is required for a summary.")
    for label, value in (
        ("eval_allowance_s_per_cell", eval_allowance_s_per_cell),
        ("session_overhead_s", session_overhead_s),
    ):
        if value is not None and (value < 0 or not math.isfinite(value)):
            raise BenchError(f"{label} must be nonnegative and finite.")
    if session_budget_s <= 0 or required_spare_s < 0:
        raise BenchError("session budget/spare values are invalid.")

    manifests: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []
    for out_root in out_roots:
        manifest, root_results = _load_timing_results(Path(out_root))
        manifests.append(manifest)
        results.extend(root_results)

    by_key: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for result in results:
        by_key.setdefault(_result_key(result), []).append(result)

    cells: list[dict[str, Any]] = []
    for (arm_id, capacity_name, seed), grouped in sorted(by_key.items()):
        # Matrix is the canonical seed-999 cell measurement; pilot and
        # reference repeats remain visible in grouped runs and drift checks.
        canonical = _canonical_timing_result(grouped)
        cells.append(
            {
                "arm_id": arm_id,
                "capacity_name": capacity_name,
                "capacity_factor": CAPACITY_BY_NAME[capacity_name].factor,
                "seed": seed,
                "canonical_role": canonical["spec"]["role"],
                "run_count": len(grouped),
                "primary_step_stats": canonical["primary_step_stats"],
                "overhead": canonical["overhead"],
                "predicted_100_step_process_s_median": _predicted_cell_s(
                    canonical, statistic="median_s"
                ),
                "predicted_100_step_process_s_p90": _predicted_cell_s(
                    canonical, statistic="p90_s"
                ),
                "predicted_100_step_process_s_max": _predicted_cell_s(
                    canonical, statistic="max_s"
                ),
                "excludes": "evaluation, session setup, export, and horizon drift",
            }
        )

    units: list[dict[str, Any]] = []
    for arm_id in TIMING_ARMS:
        arm_cells = [
            cell
            for cell in cells
            if cell["arm_id"] == arm_id and cell["seed"] == DEV_SEED
        ]
        capacities = {cell["capacity_name"] for cell in arm_cells}
        if capacities != set(TIMING_CAPACITIES):
            units.append(
                {
                    "arm_id": arm_id,
                    "complete": False,
                    "capacities_present": sorted(capacities),
                }
            )
            continue
        median_s = sum(
            cell["predicted_100_step_process_s_median"] for cell in arm_cells
        )
        p90_s = sum(cell["predicted_100_step_process_s_p90"] for cell in arm_cells)
        max_s = sum(cell["predicted_100_step_process_s_max"] for cell in arm_cells)
        unit: dict[str, Any] = {
            "arm_id": arm_id,
            "complete": True,
            "predicted_unit_process_s_median": median_s,
            "predicted_unit_process_s_p90": p90_s,
            "predicted_unit_process_s_max": max_s,
            "excludes": "evaluation, session setup, export, and horizon drift",
        }
        if eval_allowance_s_per_cell is not None and session_overhead_s is not None:
            bound_s = (
                p90_s + 4.0 * eval_allowance_s_per_cell + session_overhead_s
            )
            unit["session_bound_s"] = bound_s
            unit["session_budget_s"] = session_budget_s
            unit["spare_s"] = session_budget_s - bound_s
            unit["fits_with_required_spare"] = (
                session_budget_s - bound_s >= required_spare_s
            )
        units.append(unit)

    reference = [
        result
        for result in results
        if result["spec"]["role"].startswith("drift_reference")
    ]
    reference.sort(key=lambda item: item["spec"]["index"])
    drift: dict[str, Any] = {"reference_runs": []}
    for result in reference:
        drift["reference_runs"].append(
            {
                "role": result["spec"]["role"],
                "index": result["spec"]["index"],
                "median_step_s": result["primary_step_stats"]["median_s"],
                "p90_step_s": result["primary_step_stats"]["p90_s"],
            }
        )
    if len(reference) >= 2:
        first = float(reference[0]["primary_step_stats"]["median_s"])
        last = float(reference[-1]["primary_step_stats"]["median_s"])
        drift["first_to_last_median_change_percent"] = 100.0 * (last - first) / first

    seed_sensitivity: list[dict[str, Any]] = []
    for arm_id, capacity_name in (
        ("M0", "disabled"),
        ("M3", "stress_075"),
        ("M4", "stress_075"),
    ):
        baseline_group = by_key.get((arm_id, capacity_name, DEV_SEED), [])
        if not baseline_group:
            continue
        baseline = _canonical_timing_result(baseline_group)
        baseline_median = float(baseline["primary_step_stats"]["median_s"])
        for seed in (DEV_SEED - 1, DEV_SEED + 1):
            grouped = by_key.get((arm_id, capacity_name, seed), [])
            if not grouped:
                continue
            median = float(grouped[-1]["primary_step_stats"]["median_s"])
            seed_sensitivity.append(
                {
                    "arm_id": arm_id,
                    "capacity_name": capacity_name,
                    "seed": seed,
                    "baseline_seed": DEV_SEED,
                    "median_step_s": median,
                    "baseline_median_step_s": baseline_median,
                    "change_percent": 100.0 * (median - baseline_median) / baseline_median,
                    "expand_seed_timing_recommended": (
                        abs(100.0 * (median - baseline_median) / baseline_median) > 2.0
                    ),
                }
            )

    return {
        "schema_version": 1,
        "evidence_status": EVIDENCE_STATUS,
        "created_at_utc": utc_now_iso(),
        "roots": [str(Path(root).resolve()) for root in out_roots],
        "phases": [manifest["phase"] for manifest in manifests],
        "completed_runs": len(results),
        "cells": cells,
        "units": units,
        "drift": drift,
        "seed_sensitivity": seed_sensitivity,
        "limitations": [
            "Early-step timing does not measure steps 51-100 routing evolution.",
            (
                "Evaluation, session setup, and export are excluded unless "
                "explicit allowances are supplied."
            ),
            "Colab hardware, clocks, thermals, and host state can change between sessions.",
            "Timing runs are non-evidence and cannot satisfy gates or enter confirmatory analysis.",
        ],
    }
