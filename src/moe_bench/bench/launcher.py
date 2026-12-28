"""Argv-only run launcher with immutable run directories.

Implements the run-safety rules of benchmark protocol section 13.1:

* commands are structured argv arrays — never shell strings; the launcher
  refuses to run anything that is not a list of strings;
* every run gets a unique immutable directory; the directory is created
  exclusively and never overwritten or silently resumed — a rerun into an
  existing directory fails closed;
* the run lifecycle is first-class: a ``state.json`` records
  ``RUNNING`` (with start time and pid) before the process spawns, and the
  terminal ``SUCCEEDED``/``FAILED`` state (with exit code, duration, and
  the last log offsets) is written on exit. A crashed launcher leaves the
  RUNNING state, which downstream tooling treats as failed-but-present;
* failed runs are retained, never deleted, and never excluded by outcome
  (protocol section 4.3: "Record all run failures and exclude no run based
  on outcome");
* the plan is snapshotted into the run directory before launch, so every
  run carries the exact plan that authorized it.

Interruption semantics: a timeout or KeyboardInterrupt terminates the full
torchrun process group before the run is finalized as FAILED. Logs and partial
artifacts remain available for inspection.
"""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import time
from pathlib import Path
from typing import Mapping, Sequence

from moe_bench.bench.progress import LogTailer, ProgressReporter
from moe_bench.data import jsonlio
from moe_bench.data.errors import BenchError
from moe_bench.data.manifest import utc_now_iso

logger = logging.getLogger(__name__)

STATE_FILENAME = "state.json"
LOGS_DIR_NAME = "logs"
STDOUT_FILENAME = "stdout.log"
STDERR_FILENAME = "stderr.log"
PLAN_SNAPSHOT_FILENAME = "plan_snapshot.json"

STATE_RUNNING = "RUNNING"
STATE_SUCCEEDED = "SUCCEEDED"
STATE_FAILED = "FAILED"
TERMINAL_STATES = (STATE_SUCCEEDED, STATE_FAILED)


def _terminate_process_tree(process: subprocess.Popen) -> None:
    """Stop the full torchrun process group before finalizing an attempt."""
    if os.name == "nt":
        if process.poll() is not None:
            return
        # torchrun can own worker children; terminating only its Python process
        # would leave them writing into a run already marked failed.
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            capture_output=True,
            check=False,
        )
    else:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(process.pid, 0)
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def prepare_run_dir(
    out_root: Path, cell_id: str, plan: Mapping
) -> Path:
    """Create the immutable run directory for one cell (exclusively)."""
    out_root = Path(out_root)
    run_dir = out_root / cell_id
    if run_dir.exists():
        raise BenchError(
            f"run directory {run_dir} already exists; runs are immutable — "
            "never overwrite or silently resume a partial run "
            "(benchmark protocol section 13.1)."
        )
    try:
        run_dir.mkdir(parents=True)
    except OSError as exc:
        raise BenchError(f"cannot create run directory {run_dir}: {exc}") from exc
    jsonlio.write_json_atomic(run_dir / PLAN_SNAPSHOT_FILENAME, dict(plan))
    return run_dir


def _write_state(run_dir: Path, state: Mapping) -> None:
    jsonlio.write_json_atomic(run_dir / STATE_FILENAME, dict(state))


def load_run_state(run_dir: Path) -> Mapping:
    path = Path(run_dir) / STATE_FILENAME
    if not path.exists():
        raise BenchError(f"no state file at {path}; the run never started properly.")
    return jsonlio.read_json(path)


class _LaunchTimeout(Exception):
    """Internal: the cell exceeded its timeout; caller terminates it."""


def _wait_with_progress(
    process: subprocess.Popen,
    *,
    timeout_s: float | None,
    started_monotonic: float,
    progress: ProgressReporter | None,
    logs_dir: Path,
) -> int:
    """Wait for the cell, emitting heartbeats during log silence.

    Semantics match a single ``process.wait(timeout=timeout_s)``:
    returns the exit code, raises :class:`_LaunchTimeout` at the same
    deadline, and lets KeyboardInterrupt propagate immediately.  The
    poll interval only bounds heartbeat latency; it does not busy-wait
    (``wait`` blocks in the kernel between polls).
    """
    deadline = (
        None if timeout_s is None else started_monotonic + timeout_s
    )
    while True:
        wait_s = 0.5
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                if process.poll() is not None:
                    return int(process.returncode)
                raise _LaunchTimeout
            wait_s = min(wait_s, remaining)
        try:
            return int(process.wait(timeout=wait_s))
        except subprocess.TimeoutExpired:
            if progress is not None:
                log_bytes = 0
                for name in (STDOUT_FILENAME, STDERR_FILENAME):
                    try:
                        log_bytes += (logs_dir / name).stat().st_size
                    except OSError:
                        pass
                progress.maybe_heartbeat(
                    elapsed_s=time.monotonic() - started_monotonic,
                    log_bytes=log_bytes,
                    pid=process.pid,
                )


def launch(
    argv: Sequence[str],
    run_dir: Path,
    *,
    env_extra: Mapping[str, str] | None = None,
    timeout_s: float | None = None,
    progress: ProgressReporter | None = None,
) -> Mapping:
    """Run one cell's command and record its lifecycle in the run directory.

    ``argv`` must be a list of strings (argparse-style; no shell). The
    subprocess inherits the current environment plus ``env_extra``. Output
    streams go to ``logs/stdout.log`` and ``logs/stderr.log`` inside the run
    directory. The terminal state is recorded on every exit path; exceptions
    during spawn or wait are failures, not crashes of the protocol.

    ``progress`` is display-only: a tailer reads ``stdout.log`` while the
    subprocess writes it directly, so log bytes are identical with or
    without progress, and a display failure can never fail the run.
    """
    argv_list = list(argv)
    if not argv_list or not all(isinstance(item, str) and item for item in argv_list):
        raise BenchError(
            "argv must be a non-empty list of non-empty strings (argv-only, "
            "never a shell string)."
        )
    if timeout_s is not None and timeout_s <= 0:
        raise BenchError("timeout_s must be positive when provided.")
    # A missing state file means the run never started, so it is not
    # terminal; only an existing terminal state refuses a relaunch.
    # load_run_state stays fail-closed for downstream readers (a run dir
    # without a state file is a never-started run, not a silent missing).
    if (Path(run_dir) / STATE_FILENAME).exists() and load_run_state(run_dir).get(
        "state"
    ) in TERMINAL_STATES:
        raise BenchError(
            f"run at {run_dir} is already terminal; runs are immutable."
        )

    env = dict(os.environ)
    env.update(env_extra or {})
    # Iteration lines are flush=True in Megatron, but other worker prints
    # block-buffer into the log file without this; live progress and
    # post-mortem tails both need prompt bytes.  Display-only: it does
    # not change computation, argv, or recorded protocol.
    env["PYTHONUNBUFFERED"] = "1"

    started_monotonic = time.monotonic()
    started_at = utc_now_iso()
    _write_state(
        run_dir,
        {
            "state": STATE_RUNNING,
            "argv": argv_list,
            "started_at": started_at,
            "pid": os.getpid(),
            "timeout_s": timeout_s,
        },
    )
    logs_dir = Path(run_dir) / LOGS_DIR_NAME
    logs_dir.mkdir(exist_ok=True)

    exit_code: int | None = None
    failure: str | None = None
    interrupted = False
    try:
        with open(logs_dir / STDOUT_FILENAME, "wb") as stdout_handle, open(
            logs_dir / STDERR_FILENAME, "wb"
        ) as stderr_handle:
            process = subprocess.Popen(  # noqa: S603 - argv-only by contract
                argv_list,
                stdout=stdout_handle,
                stderr=stderr_handle,
                env=env,
                start_new_session=os.name != "nt",
                creationflags=(
                    subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
                ),
            )
            tailer: LogTailer | None = None
            if progress is not None:
                tailer = LogTailer(
                    logs_dir / STDOUT_FILENAME, progress.on_line
                )
                tailer.start()
            try:
                exit_code = _wait_with_progress(
                    process,
                    timeout_s=timeout_s,
                    started_monotonic=started_monotonic,
                    progress=progress,
                    logs_dir=logs_dir,
                )
            except _LaunchTimeout:
                failure = f"timeout after {timeout_s}s"
                _terminate_process_tree(process)
                exit_code = process.returncode
            except KeyboardInterrupt:
                failure = "interrupted by operator"
                interrupted = True
                _terminate_process_tree(process)
                exit_code = process.returncode
            finally:
                if tailer is not None:
                    # Child is dead or terminated here; drain delivers
                    # the final iteration/eval lines exactly once.
                    tailer.stop_and_drain()
                if progress is not None:
                    progress.close()
    except subprocess.TimeoutExpired as exc:
        failure = f"timeout after {timeout_s}s"
        logger.warning("run at %s timed out: %s", run_dir, exc)
    except OSError as exc:
        failure = f"spawn failure: {exc}"
        logger.warning("run at %s failed to spawn: %s", run_dir, exc)
        if progress is not None:
            progress.close()

    duration_s = time.monotonic() - started_monotonic
    succeeded = failure is None and exit_code == 0
    state = {
        "state": STATE_SUCCEEDED if succeeded else STATE_FAILED,
        "argv": argv_list,
        "started_at": started_at,
        "ended_at": utc_now_iso(),
        "duration_s": round(duration_s, 3),
        "exit_code": exit_code,
        "failure": failure,
        "pid": os.getpid(),
    }
    _write_state(run_dir, state)
    logger.info(
        "run %s: %s (exit=%s, %.1fs)",
        Path(run_dir).name,
        state["state"],
        exit_code,
        duration_s,
    )
    if interrupted:
        raise KeyboardInterrupt
    return state


def iter_run_dirs(out_root: Path):
    """Yield run directories that carry a state file, sorted by name."""
    out_root = Path(out_root)
    if not out_root.is_dir():
        return
    for entry in sorted(out_root.iterdir()):
        if entry.is_dir() and (entry / STATE_FILENAME).exists():
            yield entry


def summarize_run_dir(run_dir: Path) -> dict:
    """A compact status view used by the analyzer's run inventory."""
    run_dir = Path(run_dir)
    state = load_run_state(run_dir)
    summary_path = run_dir / "summary.json"
    has_summary = summary_path.exists()
    return {
        "cell_id": run_dir.name,
        "state": state.get("state"),
        "exit_code": state.get("exit_code"),
        "failure": state.get("failure"),
        "duration_s": state.get("duration_s"),
        "has_summary": has_summary,
    }
