"""Launcher: immutable run dirs, argv-only subprocess, lifecycle states."""

from __future__ import annotations

import sys

import pytest

from moe_bench.bench.launcher import (
    STATE_FAILED,
    STATE_SUCCEEDED,
    iter_run_dirs,
    launch,
    load_run_state,
    prepare_run_dir,
)
from moe_bench.data.errors import BenchError


def _ok_command() -> list[str]:
    return [sys.executable, "-c", "print('ok')"]


def _fail_command() -> list[str]:
    return [sys.executable, "-c", "raise SystemExit(3)"]


def test_successful_run_records_lifecycle(tmp_path):
    run_dir = prepare_run_dir(tmp_path, "cell-a", {"protocol_hash": "x"})
    state = launch(_ok_command(), run_dir)
    assert state["state"] == STATE_SUCCEEDED
    assert state["exit_code"] == 0
    # duration_s is round(..., 3) and can legitimately be 0.0 for a fast
    # command, so >= 0.0 is tautological; instead pin its type and that
    # the persisted state round-trips exactly.
    assert isinstance(state["duration_s"], float)
    assert state["duration_s"] >= 0.0
    stored = load_run_state(run_dir)
    assert stored["state"] == STATE_SUCCEEDED
    assert stored["duration_s"] == state["duration_s"]
    assert stored["exit_code"] == state["exit_code"]
    assert (run_dir / "logs" / "stdout.log").read_text(encoding="utf-8").strip() == "ok"
    assert (run_dir / "plan_snapshot.json").is_file()


def test_failed_run_is_retained_with_exit_code(tmp_path):
    run_dir = prepare_run_dir(tmp_path, "cell-b", {})
    state = launch(_fail_command(), run_dir)
    assert state["state"] == STATE_FAILED
    assert state["exit_code"] == 3
    # The failed artifact stays on disk; nothing is deleted.
    assert (run_dir / "logs" / "stderr.log").is_file()


def test_run_dirs_are_immutable(tmp_path):
    prepare_run_dir(tmp_path, "cell-c", {})
    with pytest.raises(BenchError, match="immutable"):
        prepare_run_dir(tmp_path, "cell-c", {})


def test_terminal_runs_refuse_relaunch(tmp_path):
    run_dir = prepare_run_dir(tmp_path, "cell-d", {})
    launch(_ok_command(), run_dir)
    with pytest.raises(BenchError, match="terminal"):
        launch(_ok_command(), run_dir)


def test_argv_only_enforcement(tmp_path):
    run_dir = prepare_run_dir(tmp_path, "cell-e", {})
    with pytest.raises(BenchError, match="argv"):
        launch([], run_dir)
    with pytest.raises(BenchError, match="argv"):
        launch(["echo", 42], run_dir)


def test_timeout_marks_failure(tmp_path):
    run_dir = prepare_run_dir(tmp_path, "cell-f", {})
    state = launch(
        [sys.executable, "-c", "import time; time.sleep(5)"],
        run_dir,
        timeout_s=0.5,
    )
    assert state["state"] == STATE_FAILED
    assert "timeout" in (state["failure"] or "")


def test_iter_run_dirs_lists_only_stateful_dirs(tmp_path):
    prepare_run_dir(tmp_path, "cell-1", {})
    launch(_ok_command(), tmp_path / "cell-1")
    (tmp_path / "not-a-run").mkdir()
    names = [dir.name for dir in iter_run_dirs(tmp_path)]
    assert names == ["cell-1"]
