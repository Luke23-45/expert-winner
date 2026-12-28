"""Deterministic, resumable orchestration for a frozen benchmark plan.

The sweep layer owns selection, invocation provenance, cell attempts, and
resume decisions. It deliberately runs one cell at a time: the benchmark is a
single-GPU training workload, and concurrent cells would change resource
contention. Each attempt gets a new immutable directory; registry paths, not
directory-name guesses, identify the run used by analysis.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Mapping, TextIO

from moe_bench import __version__
from moe_bench.bench.launch_builder import (
    LaunchConfig,
    bind_run_environment,
    build_run_command,
)
from moe_bench.bench.launcher import (
    STATE_FAILED,
    STATE_RUNNING,
    STATE_SUCCEEDED,
    launch,
    load_run_state,
    prepare_run_dir,
)
from moe_bench.bench.progress import (
    ProgressReporter,
    format_duration,
    tail_lines,
)
from moe_bench.bench.protocol import RunCell, load_plan
from moe_bench.data import hashing, jsonlio
from moe_bench.data.errors import BenchError
from moe_bench.data.manifest import utc_now_iso

SWEEP_MANIFEST = "sweep_manifest.json"
SWEEP_STATE = "_runner/state.json"
SWEEP_LOCK = "_runner/sweep.lock"
REGISTRY_VERSION = 1


def _source_fingerprint() -> str:
    """Hash package implementation files that define commands and adapters."""
    source_root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    files = [
        path
        for path in source_root.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    ]
    for path in sorted(files):
        relative = path.relative_to(source_root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        content = path.read_bytes()
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


def _environment_fingerprint() -> str:
    """Bind resume to inherited environment values without persisting secrets."""
    digest = hashlib.sha256()
    for key, value in sorted(os.environ.items()):
        digest.update(key.encode("utf-8"))
        digest.update(b"\0")
        digest.update(value.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def _git_head(path: Path) -> str | None:
    completed = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        return None
    return completed.stdout.strip()


def _selection_values(raw: str | None, allowed: set[str], label: str) -> set[str] | None:
    if raw is None:
        return None
    values = {item.strip() for item in raw.split(",") if item.strip()}
    unknown = sorted(values - allowed)
    if unknown:
        raise BenchError(f"unknown {label}: {unknown}; available: {sorted(allowed)}")
    if not values:
        raise BenchError(f"{label} selection is empty.")
    return values


def select_cells(
    plan: Mapping,
    *,
    arms: str | None = None,
    capacities: str | None = None,
    seeds: str | None = None,
) -> list[dict]:
    """Resolve optional selectors against the frozen plan, in plan order."""
    cells = [RunCell.from_dict(item).to_dict() for item in plan["cells"]]
    arm_filter = _selection_values(
        arms, {cell["arm_id"] for cell in cells}, "arm ids"
    )
    capacity_filter = _selection_values(
        capacities, {cell["capacity_name"] for cell in cells}, "capacity names"
    )
    seed_filter = _selection_values(
        seeds, {str(cell["seed"]) for cell in cells}, "seeds"
    )
    selected = [
        cell
        for cell in cells
        if (arm_filter is None or cell["arm_id"] in arm_filter)
        and (capacity_filter is None or cell["capacity_name"] in capacity_filter)
        and (seed_filter is None or str(cell["seed"]) in seed_filter)
    ]
    if not selected:
        raise BenchError("the sweep selection contains no cells from this plan.")
    return selected


def _effective_env(
    command: Mapping,
    run_dir: Path,
    sitecustomize_dir: Path,
    megatron_root: Path | None = None,
) -> dict[str, str]:
    env = bind_run_environment(command, run_dir)
    parts = [str(sitecustomize_dir)]
    if megatron_root is not None:
        parts.append(str(megatron_root))
    existing_pythonpath = os.environ.get("PYTHONPATH", "")
    if existing_pythonpath:
        parts.append(existing_pythonpath)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    # Recorded in invocation.json and forced by the launcher: worker
    # output reaches the log file promptly for live progress/tails.
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _attempt_dir_name(cell_id: str, attempt: int) -> str:
    return cell_id if attempt == 1 else f"{cell_id}__attempt_{attempt:04d}"


def _safe_run_path(run_root: Path, relative_path: str) -> Path:
    """Resolve a registry path without allowing traversal outside its run root."""
    relative = Path(relative_path)
    if relative.is_absolute() or ".." in relative.parts:
        raise BenchError(f"unsafe run path in sweep registry: {relative_path!r}.")
    root = Path(run_root).resolve()
    resolved = (root / relative).resolve()
    if not resolved.is_relative_to(root):
        raise BenchError(f"run path escapes the run root: {relative_path!r}.")
    return resolved


def _read_registry(path: Path, plan_sha256: str, protocol_hash: str) -> dict:
    if path.exists():
        registry = jsonlio.read_json(path)
        if registry.get("registry_version") != REGISTRY_VERSION:
            raise BenchError(f"unsupported sweep registry at {path}.")
        if registry.get("plan_sha256") != plan_sha256:
            raise BenchError("run root belongs to a different plan file; use a new run root.")
        if registry.get("protocol_hash") != protocol_hash:
            raise BenchError("sweep registry protocol hash does not match the plan.")
        if not isinstance(registry.get("cells"), dict):
            raise BenchError(f"sweep registry at {path} has malformed cell entries.")
        for cell_id, entry in registry["cells"].items():
            if not isinstance(cell_id, str) or not isinstance(entry, dict):
                raise BenchError(f"sweep registry at {path} has a malformed cell entry.")
            attempts = entry.get("attempts")
            if not isinstance(attempts, list):
                raise BenchError(f"sweep registry entry {cell_id} has no attempts list.")
            for attempt in attempts:
                if not isinstance(attempt, dict) or not isinstance(attempt.get("run_dir"), str):
                    raise BenchError(f"sweep registry entry {cell_id} has a malformed attempt.")
        return registry
    return {
        "registry_version": REGISTRY_VERSION,
        "plan_sha256": plan_sha256,
        "protocol_hash": protocol_hash,
        "created_at": utc_now_iso(),
        "updated_at": utc_now_iso(),
        "cells": {},
    }


def _save_registry(path: Path, registry: dict) -> None:
    registry["updated_at"] = utc_now_iso()
    jsonlio.write_json_atomic(path, registry)


def _acquire_lock(lock_path: Path) -> int:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise BenchError(
            f"sweep lock exists at {lock_path}. Another runner may be active; "
            "inspect the recorded pid before removing a stale lock."
        ) from exc
    payload = f"pid={os.getpid()}\nstarted_at={utc_now_iso()}\n".encode("utf-8")
    os.write(fd, payload)
    os.fsync(fd)
    return fd


def _release_lock(fd: int, lock_path: Path) -> None:
    os.close(fd)
    try:
        lock_path.unlink()
    except FileNotFoundError:
        pass


# -- versioned output roots -------------------------------------------------
#
# A unit folder is an execution identity, not just a path.  ``UNIT`` is
# version 1, ``UNIT-v2``/``UNIT-v3``/... are forks.  Resume happens only
# when the stored sweep manifest is identical (same plan, selection,
# commands, source, environment, preflight); anything else forks the
# next deterministic version and preserves the old folder untouched as
# evidence.  No timestamps in names: version order must be readable
# from the name alone, dates live in the manifest lineage.

_VERSION_RE = re.compile(r"^(?P<unit>.+)-v(?P<version>[2-9]|[1-9]\d+)$")
_MANIFEST_COMPARE_EXCLUDE = frozenset({"created_at_utc", "run_root", "lineage"})
_PLAN_SELECTION_FIELDS = frozenset(
    {
        "plan_path",
        "plan_sha256",
        "protocol_hash",
        "selection",
        "expected_cells",
        "commands",
    }
)


def _parse_unit_version(name: str) -> tuple[str, int]:
    match = _VERSION_RE.match(name)
    if match:
        return match.group("unit"), int(match.group("version"))
    return name, 1


def _version_dir(parent: Path, unit: str, version: int) -> Path:
    return parent / unit if version == 1 else parent / f"{unit}-v{version}"


def _existing_versions(parent: Path, unit: str) -> list[tuple[int, Path]]:
    found: list[tuple[int, Path]] = []
    if parent.is_dir():
        for entry in parent.iterdir():
            base, version = _parse_unit_version(entry.name)
            if base == unit:
                found.append((version, entry))
    return sorted(found)


def _changed_fields(stored: Mapping, new: Mapping) -> list[str]:
    keys = (set(stored) | set(new)) - _MANIFEST_COMPARE_EXCLUDE
    return sorted(key for key in keys if stored.get(key) != new.get(key))


def _read_stored_manifest(path: Path) -> tuple[dict | None, str | None]:
    """Return (manifest, None) or (None, reason) for missing/corrupt."""
    manifest_path = path / SWEEP_MANIFEST
    if not path.is_dir():
        return None, "not a directory"
    if not manifest_path.is_file():
        return None, "missing sweep_manifest.json"
    try:
        stored = jsonlio.read_json(manifest_path)
    except Exception as exc:
        return None, f"corrupt sweep_manifest.json ({exc})"
    if not isinstance(stored, dict):
        return None, "corrupt sweep_manifest.json (not an object)"
    return stored, None


def _claim_version_dir(
    parent: Path, unit: str, start_version: int
) -> tuple[Path, int]:
    """Atomically claim the first free version folder at/after start.

    Exclusive mkdir is the claim: a racing runner that creates the
    folder first wins it, and this runner retries the next version
    instead of sharing or overwriting.
    """
    parent.mkdir(parents=True, exist_ok=True)
    version = start_version
    while True:
        candidate = _version_dir(parent, unit, version)
        try:
            candidate.mkdir(exist_ok=False)
            return candidate, version
        except FileExistsError:
            version += 1


def _is_completed(path: Path, commands: list[dict]) -> bool:
    registry_path = path / SWEEP_STATE
    if not registry_path.is_file():
        return False
    try:
        registry = jsonlio.read_json(registry_path)
        cells = registry["cells"]
        return all(
            _succeeded_attempt(cells.get(item["cell"]["cell_id"])) is not None
            for item in commands
        )
    except Exception:
        return False


def _lineage(
    *,
    unit: str,
    version: int,
    parent_version: int | None,
    parent_path: Path | None,
    fork_reason: str | None,
    changed_fields: list[str],
    stored: Mapping | None,
    manifest: Mapping,
) -> dict:
    return {
        "unit": unit,
        "version": version,
        "parent_version": parent_version,
        "parent_out_root": str(parent_path) if parent_path else None,
        "fork_reason": fork_reason,
        "changed_fields": changed_fields,
        "old_project_git_head": stored.get("project_git_head") if stored else None,
        "new_project_git_head": manifest.get("project_git_head"),
        "old_source_sha256": stored.get("source_sha256") if stored else None,
        "new_source_sha256": manifest.get("source_sha256"),
        "created_at_utc": manifest.get("created_at_utc"),
    }


def _resolve_out_root(
    requested: Path, manifest: dict, commands: list[dict]
) -> dict:
    """Resolve resume-vs-fork and claim the actual output folder.

    Returns the actual path/version/fork info and holds the version
    lock (caller releases it).  A family lock serializes resolution
    itself so two runners cannot both decide to fork the same unit;
    the version lock then excludes concurrent execution in one folder.
    """
    requested = Path(requested).resolve()
    parent = requested.parent
    unit, requested_version = _parse_unit_version(requested.name)
    parent.mkdir(parents=True, exist_ok=True)
    family_lock_path = parent / f".{unit}.sweep.lock"
    family_fd = _acquire_lock(family_lock_path)
    try:
        existing = _existing_versions(parent, unit)
        identical: list[tuple[int, Path, dict]] = []
        stored_by_version: dict[int, tuple[dict | None, str | None]] = {}
        for version, path in existing:
            stored, reason = _read_stored_manifest(path)
            stored_by_version[version] = (stored, reason)
            if stored is not None and not _changed_fields(stored, manifest):
                identical.append((version, path, stored))

        # Resume the highest identical incomplete version.  An
        # identical completed version forks instead: an explicit rerun
        # is intent to rerun, but never silently into the same folder.
        completed_parent: tuple[int, Path, dict] | None = None
        for version, path, stored in sorted(identical, reverse=True):
            lock_path = path / SWEEP_LOCK
            lock_fd = _acquire_lock(lock_path)
            try:
                if _is_completed(path, commands):
                    completed_parent = (version, path, stored)
                    _release_lock(lock_fd, lock_path)
                    break
            except BaseException:
                _release_lock(lock_fd, lock_path)
                raise
            manifest["run_root"] = str(path)
            if isinstance(stored.get("lineage"), dict):
                manifest["lineage"] = stored["lineage"]
            return {
                "out_root": path,
                "unit": unit,
                "version": version,
                "forked": False,
                "parent_version": None,
                "fork_reason": None,
                "changed_fields": [],
                "warnings": [],
                "lock_fd": lock_fd,
                "lock_path": lock_path,
            }

        warnings: list[str] = []
        if completed_parent is not None:
            parent_version, parent_path, stored = completed_parent
            fork_reason = "completed unit rerun"
            changed: list[str] = []
        elif existing:
            parent_version, parent_path = existing[-1]
            if (parent_path / SWEEP_LOCK).exists():
                raise BenchError(
                    f"sweep lock exists at {parent_path / SWEEP_LOCK}. "
                    "Another runner may be active in the existing version; "
                    "inspect the recorded pid before removing a stale lock."
                )
            stored, reason = stored_by_version[parent_version]
            if stored is None:
                fork_reason = f"existing folder unusable: {reason}"
                changed = [SWEEP_MANIFEST]
                warnings.append(
                    f"WARNING: {parent_path} preserved untouched "
                    f"({reason}); forking next version."
                )
            else:
                changed = _changed_fields(stored, manifest)
                fork_reason = "manifest differs: " + ", ".join(changed)
                if _PLAN_SELECTION_FIELDS & set(changed):
                    warnings.append(
                        "WARNING: plan/selection changed "
                        f"({', '.join(sorted(_PLAN_SELECTION_FIELDS & set(changed)))}); "
                        "this fork is a different experiment selection, "
                        "not only a code/environment change."
                    )
        else:
            parent_version, parent_path, stored = None, None, None
            fork_reason = "initial"
            changed = []

        start_version = max(
            [version for version, _ in existing] + [requested_version - 1]
        ) + 1
        actual, version = _claim_version_dir(parent, unit, start_version)
        if completed_parent is not None:
            warnings.append(
                f"WARNING: unit {unit} v{parent_version} already complete; "
                f"forking v{version} and rerunning all cells. "
                f"Completed folder preserved at {parent_path}."
            )
        lock_path = actual / SWEEP_LOCK
        lock_fd = _acquire_lock(lock_path)
        try:
            manifest["run_root"] = str(actual)
            manifest["lineage"] = _lineage(
                unit=unit,
                version=version,
                parent_version=parent_version,
                parent_path=parent_path,
                fork_reason=fork_reason,
                changed_fields=changed,
                stored=stored,
                manifest=manifest,
            )
            jsonlio.write_json_atomic(actual / SWEEP_MANIFEST, manifest)
        except BaseException:
            _release_lock(lock_fd, lock_path)
            raise
        return {
            "out_root": actual,
            "unit": unit,
            "version": version,
            "forked": parent_version is not None,
            "parent_version": parent_version,
            "parent_out_root": str(parent_path) if parent_path else None,
            "fork_reason": fork_reason,
            "changed_fields": changed,
            "warnings": warnings,
            "lock_fd": lock_fd,
            "lock_path": lock_path,
        }
    finally:
        _release_lock(family_fd, family_lock_path)


def _succeeded_attempt(entry: Mapping | None) -> Mapping | None:
    if not entry:
        return None
    attempts = entry.get("attempts")
    if not isinstance(attempts, list):
        raise BenchError("malformed attempts list in sweep registry.")
    for attempt in reversed(attempts):
        if not isinstance(attempt, Mapping):
            raise BenchError("malformed attempt record in sweep registry.")
        if attempt.get("status") == STATE_SUCCEEDED:
            return attempt
    return None


def _reconcile_interrupted_attempts(
    cell_id: str, entry: dict, out_root: Path, registry_path: Path, registry: dict
) -> None:
    """Turn a previously running/allocating attempt into a visible failure."""
    changed = False
    for attempt in entry.get("attempts", []):
        if attempt.get("status") not in ("ALLOCATING", STATE_RUNNING):
            continue
        run_dir = _safe_run_path(out_root, attempt["run_dir"])
        if run_dir.is_dir() and (run_dir / "state.json").is_file():
            state = jsonlio.read_json(run_dir / "state.json")
            status = state.get("state")
            if status in (STATE_SUCCEEDED, STATE_FAILED):
                failure = state.get("failure")
                if status == STATE_SUCCEEDED:
                    failure = _validate_completed_run(run_dir, cell_id)
                    if failure:
                        status = STATE_FAILED
                        state.update({"state": status, "failure": failure})
                        jsonlio.write_json_atomic(run_dir / "state.json", state)
                attempt.update(
                    {
                        "status": status,
                        "ended_at": state.get("ended_at", utc_now_iso()),
                        "exit_code": state.get("exit_code"),
                        "failure": failure,
                    }
                )
                if not (run_dir / "artifact_manifest.json").is_file():
                    _write_artifact_manifest(run_dir)
            else:
                failure = "runner stopped before a terminal state was recorded"
                state.update(
                    {"state": STATE_FAILED, "failure": failure, "ended_at": utc_now_iso()}
                )
                jsonlio.write_json_atomic(run_dir / "state.json", state)
                _write_artifact_manifest(run_dir)
                attempt.update({"status": STATE_FAILED, "ended_at": utc_now_iso(), "failure": failure})
        else:
            state = {
                "state": STATE_FAILED,
                "failure": "runner stopped before the run directory was initialized",
                "ended_at": utc_now_iso(),
            }
            if run_dir.is_dir():
                jsonlio.write_json_atomic(run_dir / "state.json", state)
                _write_artifact_manifest(run_dir)
            attempt.update(
                {
                    "status": STATE_FAILED,
                    "ended_at": utc_now_iso(),
                    "failure": state["failure"],
                }
            )
        changed = True
    if changed:
        _save_registry(registry_path, registry)


def _validate_completed_run(run_dir: Path, cell_id: str) -> str | None:
    try:
        from moe_bench.bench.summary import create_summary_from_stdout

        summary = create_summary_from_stdout(run_dir)
    except Exception as exc:
        return f"run {cell_id}: could not create/read summary.json: {exc}"
    if summary is None:
        return (
            f"run {cell_id}: no explicit validation-set result in logs/stdout.log; "
            "summary.json was not created"
        )
    value = summary.get("validation_nll")
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return f"run {cell_id}: summary.json has no numeric validation_nll"
    if not (float("-inf") < float(value) < float("inf")):
        return f"run {cell_id}: summary.json validation_nll is not finite"
    return None


def _write_artifact_manifest(run_dir: Path) -> None:
    """Record exact files and hashes for both successful and failed attempts."""
    artifacts = []
    manifest_path = run_dir / "artifact_manifest.json"
    for path in sorted(run_dir.rglob("*")):
        if not path.is_file() or path == manifest_path:
            continue
        artifacts.append(
            {
                "path": path.relative_to(run_dir).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": hashing.sha256_file(path),
            }
        )
    jsonlio.write_json_atomic(
        manifest_path,
        {"schema_version": 1, "created_at_utc": utc_now_iso(), "artifacts": artifacts},
    )


def _assert_runtime_unchanged(manifest: Mapping, config: LaunchConfig) -> None:
    """Refuse to mix cells if implementation or inherited environment changes."""
    if _source_fingerprint() != manifest["source_sha256"]:
        raise BenchError("moe-bench source changed during the sweep; stopping before next cell.")
    if _environment_fingerprint() != manifest["inherited_environment_sha256"]:
        raise BenchError("inherited environment changed during the sweep; stopping before next cell.")
    if _git_head(config.megatron_root) != manifest["megatron_git_head"]:
        raise BenchError("Megatron HEAD changed during the sweep; stopping before next cell.")


def build_sweep_manifest(
    plan_path: Path,
    out_root: Path,
    config: LaunchConfig,
    *,
    arms: str | None = None,
    capacities: str | None = None,
    seeds: str | None = None,
    expected_cells: int | None = None,
    timeout_s: float | None = None,
    continue_on_error: bool = False,
) -> tuple[dict, dict, list[dict]]:
    """Build and validate a complete reviewable sweep without creating outputs."""
    plan_path = Path(plan_path).resolve()
    plan = load_plan(plan_path)
    selected = select_cells(plan, arms=arms, capacities=capacities, seeds=seeds)
    if expected_cells is not None and len(selected) != expected_cells:
        raise BenchError(
            f"selected {len(selected)} cells, but --expect-cells is {expected_cells}."
        )
    if expected_cells is not None and expected_cells < 1:
        raise BenchError("--expect-cells must be positive.")
    if timeout_s is not None and timeout_s <= 0:
        raise BenchError("--timeout-s must be positive when provided.")
    commands = []
    for cell in selected:
        command = build_run_command(plan, cell["cell_id"], config)
        commands.append({"cell": cell, "argv": command["argv"], "env": command["env"]})
    plan_sha = hashing.sha256_file(plan_path)
    package_root = Path(__file__).resolve().parents[1]
    project_root = package_root.parents[1]
    manifest = {
        "schema_version": 1,
        "created_at_utc": utc_now_iso(),
        "plan_path": str(plan_path),
        "plan_sha256": plan_sha,
        "protocol_hash": plan["protocol_hash"],
        "moe_bench_version": __version__,
        "python": sys.executable,
        "python_version": platform.python_version(),
        "source_sha256": _source_fingerprint(),
        "inherited_environment_sha256": _environment_fingerprint(),
        "project_git_head": _git_head(project_root),
        "megatron_git_head": _git_head(config.megatron_root),
        "selection": {
            "arms": sorted({cell["arm_id"] for cell in selected}),
            "capacities": sorted({cell["capacity_name"] for cell in selected}),
            "seeds": sorted({cell["seed"] for cell in selected}),
        },
        "expected_cells": len(selected),
        "timeout_s": timeout_s,
        "continue_on_error": continue_on_error,
        "run_root": str(Path(out_root).resolve()),
        "commands": commands,
    }
    return manifest, plan, commands


def _emit(stream: TextIO | None, text: str) -> None:
    """Permanent progress line; display failure never fails the sweep."""
    if stream is None:
        return
    try:
        stream.write(text + "\n")
        stream.flush()
    except Exception:
        pass


def _cell_label(index: int, total: int, cell: Mapping) -> str:
    return (
        f"[{index}/{total}] {cell['arm_id']} {cell['capacity_name']} "
        f"seed{cell['seed']}"
    )


def _print_failure_tail(stream: TextIO | None, run_dir: Path) -> None:
    """Immediate bounded log tail on failure: no silent dead cells."""
    if stream is None:
        return
    for filename, count in (("stderr.log", 40), ("stdout.log", 20)):
        lines = tail_lines(run_dir / "logs" / filename, count)
        _emit(stream, f"--- last {len(lines)} lines of logs/{filename} ---")
        for line in lines:
            _emit(stream, line[:500])
    _emit(stream, f"--- full logs in {run_dir / 'logs'} ---")


def _validation_nll(run_dir: Path) -> float | None:
    try:
        summary = json.loads(
            (run_dir / "summary.json").read_text(encoding="utf-8")
        )
        value = summary.get("validation_nll")
        return float(value) if isinstance(value, (int, float)) else None
    except Exception:
        return None


def run_sweep(
    plan_path: Path,
    out_root: Path,
    config: LaunchConfig,
    *,
    arms: str | None = None,
    capacities: str | None = None,
    seeds: str | None = None,
    expected_cells: int | None = None,
    timeout_s: float | None = None,
    continue_on_error: bool = False,
    dry_run: bool = False,
    progress: bool = True,
    progress_stream: TextIO | None = None,
    heartbeat_s: float = 120.0,
) -> dict:
    """Preview or execute a sequential, resumable sweep of selected plan cells.

    ``progress`` is display-only (live step/loss/ETA lines, heartbeats,
    failure tails); it changes no selection, argv, state, or registry
    semantics.  ``progress_stream``/``heartbeat_s`` exist for tests and
    embedding; the CLI uses stderr and a two-minute heartbeat.
    """
    stream: TextIO | None = None
    if progress and not dry_run:
        stream = progress_stream if progress_stream is not None else sys.stderr
    manifest, plan, commands = build_sweep_manifest(
        plan_path,
        out_root,
        config,
        arms=arms,
        capacities=capacities,
        seeds=seeds,
        expected_cells=expected_cells,
        timeout_s=timeout_s,
        continue_on_error=continue_on_error,
    )
    if dry_run:
        unit, version = _parse_unit_version(Path(out_root).resolve().name)
        return {
            "dry_run": True,
            "manifest": manifest,
            "commands": commands,
            "out_root": str(Path(out_root).resolve()),
            "unit": unit,
            "version": version,
            "forked": False,
            "parent_version": None,
            "fork_reason": None,
            "changed_fields": [],
            "warnings": [],
        }

    from moe_bench.bench.adapters.patch import (
        COMBINED_PATCH_SHA256,
        PATCHED_RELATIVE_PATHS,
    )
    from moe_bench.bench.preflight import gate, run_preflight

    preflight = run_preflight(
        plan=plan,
        megatron_root=config.megatron_root,
        allowed_patch_paths=list(PATCHED_RELATIVE_PATHS),
        patch_sha256=COMBINED_PATCH_SHA256,
        required_gpus=config.nproc_per_node,
        export_prefixes=[
            prefix
            for prefix in (
                config.data_train_prefix,
                config.data_valid_prefix,
                config.data_test_prefix,
            )
            if prefix is not None
        ],
        require_complete_plan=not config.allow_incomplete_plan,
    )
    # Preflight verdicts are visible immediately, not after a 4-hour
    # unit: a FAIL must be readable before the gate raises.
    for result in preflight:
        _emit(
            stream,
            f"[{result.status.upper()}] {result.name}: {result.detail}",
        )
    gate(preflight, allow_skipped=config.allow_incomplete_plan)
    manifest["preflight"] = [
        {"name": result.name, "status": result.status, "detail": result.detail}
        for result in preflight
    ]

    # Resume only an identical manifest; otherwise fork the next
    # deterministic version folder and preserve the old one untouched.
    resolved = _resolve_out_root(Path(out_root), manifest, commands)
    out_root = resolved["out_root"]
    manifest_path = out_root / SWEEP_MANIFEST
    registry_path = out_root / SWEEP_STATE
    lock_path = resolved["lock_path"]
    lock_fd = resolved["lock_fd"]
    _emit(stream, f"OUT_ROOT={out_root}")
    for warning in resolved["warnings"]:
        _emit(stream, warning)
    if resolved["forked"]:
        _emit(
            stream,
            f"forked {resolved['parent_out_root']} -> {out_root} "
            f"reason={resolved['fork_reason']} "
            f"changed_fields={resolved['changed_fields']}",
        )
    _emit(
        stream,
        f"sweep: {len(commands)} cell(s) "
        f"arms={manifest['selection']['arms']} "
        f"capacities={manifest['selection']['capacities']} "
        f"seeds={manifest['selection']['seeds']} "
        f"out_root={out_root} version={resolved['version']}",
    )
    try:
        plan_sha = manifest["plan_sha256"]
        registry = _read_registry(registry_path, plan_sha, plan["protocol_hash"])
        results = []
        total_cells = len(commands)
        for index, item in enumerate(commands, start=1):
            _assert_runtime_unchanged(manifest, config)
            cell = item["cell"]
            cell_id = cell["cell_id"]
            label = _cell_label(index, total_cells, cell)
            entry = registry["cells"].setdefault(cell_id, {"attempts": []})
            _reconcile_interrupted_attempts(
                cell_id, entry, out_root, registry_path, registry
            )
            prior_success = _succeeded_attempt(entry)
            if prior_success is not None:
                _emit(
                    stream,
                    f"{label} cell {cell_id} SKIPPED_SUCCEEDED "
                    f"at {prior_success['run_dir']}",
                )
                results.append({"cell_id": cell_id, "status": "SKIPPED_SUCCEEDED", "run_dir": prior_success["run_dir"]})
                continue

            attempts = entry["attempts"]
            attempt_number = len(attempts) + 1
            relative_dir = _attempt_dir_name(cell_id, attempt_number)
            attempt_record = {
                "attempt": attempt_number,
                "run_dir": relative_dir,
                "status": "ALLOCATING",
                "started_at": utc_now_iso(),
                "argv": item["argv"],
            }
            attempts.append(attempt_record)
            _save_registry(registry_path, registry)

            run_dir = prepare_run_dir(out_root, relative_dir, plan)
            env = _effective_env(
                item, run_dir, config.sitecustomize_dir, config.megatron_root
            )
            jsonlio.write_json_atomic(
                run_dir / "invocation.json",
                {
                    "cell_id": cell_id,
                    "attempt": attempt_number,
                    "argv": item["argv"],
                    "environment_overrides": env,
                    "timeout_s": timeout_s,
                    "inherited_environment_sha256": manifest[
                        "inherited_environment_sha256"
                    ],
                    "working_directory": str(Path.cwd()),
                    "sweep_manifest": str(manifest_path),
                    "source_sha256": manifest["source_sha256"],
                    "created_at_utc": utc_now_iso(),
                },
            )
            _emit(
                stream,
                f"{label} cell {cell_id} attempt {attempt_number} "
                f"log={run_dir / 'logs' / 'stdout.log'}",
            )
            reporter = (
                ProgressReporter(
                    label,
                    total_steps=(
                        plan.get("protocol", {}).get("train_iters")
                        if isinstance(plan.get("protocol"), Mapping)
                        else None
                    ),
                    stream=stream,
                    heartbeat_s=heartbeat_s,
                )
                if stream is not None
                else None
            )
            cell_started = time.monotonic()
            try:
                state = launch(
                    item["argv"],
                    run_dir,
                    env_extra=env,
                    timeout_s=timeout_s,
                    progress=reporter,
                )
            except KeyboardInterrupt:
                state = load_run_state(run_dir)
                _write_artifact_manifest(run_dir)
                attempt_record.update(
                    {
                        "status": STATE_FAILED,
                        "ended_at": state.get("ended_at", utc_now_iso()),
                        "exit_code": state.get("exit_code"),
                        "failure": state.get("failure", "interrupted by operator"),
                    }
                )
                _save_registry(registry_path, registry)
                _emit(
                    stream,
                    f"{label} INTERRUPTED "
                    f"elapsed={format_duration(time.monotonic() - cell_started)}",
                )
                _print_failure_tail(stream, run_dir)
                raise
            failure = state.get("failure")
            if state["state"] == STATE_SUCCEEDED:
                failure = _validate_completed_run(run_dir, cell_id)
            if failure:
                state = dict(state)
                state["state"] = STATE_FAILED
                state["failure"] = failure
                jsonlio.write_json_atomic(run_dir / "state.json", state)
            _write_artifact_manifest(run_dir)
            attempt_record.update(
                {
                    "status": state["state"],
                    "ended_at": utc_now_iso(),
                    "exit_code": state.get("exit_code"),
                    "failure": failure,
                }
            )
            _save_registry(registry_path, registry)
            results.append(
                {
                    "cell_id": cell_id,
                    "status": state["state"],
                    "run_dir": relative_dir,
                    "failure": failure,
                    "exit_code": state.get("exit_code"),
                }
            )
            duration = format_duration(time.monotonic() - cell_started)
            if state["state"] == STATE_SUCCEEDED:
                nll = _validation_nll(run_dir)
                nll_text = (
                    f" validation_nll={nll:.4g}" if nll is not None else ""
                )
                _emit(
                    stream,
                    f"{label} SUCCEEDED duration={duration}{nll_text}",
                )
            else:
                _emit(
                    stream,
                    f"{label} FAILED duration={duration} "
                    f"exit={state.get('exit_code')} failure={failure}",
                )
                _print_failure_tail(stream, run_dir)
            if state["state"] != STATE_SUCCEEDED and not continue_on_error:
                break
        return {
            "dry_run": False,
            "progress": stream is not None,
            "expected_cells": len(commands),
            "results": results,
            "registry": str(registry_path),
            "out_root": str(out_root),
            "unit": resolved["unit"],
            "version": resolved["version"],
            "forked": resolved["forked"],
            "parent_version": resolved["parent_version"],
            "fork_reason": resolved["fork_reason"],
            "changed_fields": resolved["changed_fields"],
            "warnings": resolved["warnings"],
            "preflight": [
                {"name": result.name, "status": result.status, "detail": result.detail}
                for result in preflight
            ],
        }
    finally:
        _release_lock(lock_fd, lock_path)


def registry_run_dirs(plan: Mapping, run_root: Path) -> dict[str, Path]:
    """Resolve each plan cell to its latest successful registered attempt.

    Legacy one-directory-per-cell runs remain supported when no sweep registry
    exists. A registered failed-only cell resolves to its latest attempt so the
    analyzer reports its actual failure rather than silently calling it missing.
    """
    registry_path = Path(run_root) / SWEEP_STATE
    if not registry_path.is_file():
        return {
            cell["cell_id"]: Path(run_root) / cell["cell_id"]
            for cell in plan["cells"]
        }
    registry = jsonlio.read_json(registry_path)
    if registry.get("protocol_hash") != plan.get("protocol_hash"):
        raise BenchError("sweep registry protocol hash does not match analysis plan.")
    if not isinstance(registry.get("cells"), dict):
        raise BenchError("sweep registry has malformed cell entries.")
    resolved = {}
    for cell in plan["cells"]:
        cell_id = cell["cell_id"]
        entry = registry.get("cells", {}).get(cell_id)
        if not entry:
            continue
        if not isinstance(entry, Mapping):
            raise BenchError(f"sweep registry cell {cell_id} is malformed.")
        attempts = entry.get("attempts", [])
        if not isinstance(attempts, list):
            raise BenchError(f"sweep registry cell {cell_id} has a malformed attempts list.")
        successful = _succeeded_attempt(entry)
        chosen = successful or (attempts[-1] if attempts else None)
        if chosen:
            if not isinstance(chosen, Mapping) or not isinstance(chosen.get("run_dir"), str):
                raise BenchError(f"sweep registry cell {cell_id} has a malformed attempt.")
            resolved[cell_id] = _safe_run_path(Path(run_root), chosen["run_dir"])
    return resolved

