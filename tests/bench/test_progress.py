"""Robust progress: parser, tailer, reporter, launcher, sweep wiring.

Display-only contract under test: logs byte-identical with/without
progress, display failures never fail training, silence produces
heartbeats, failure produces an immediate bounded tail.
"""

from __future__ import annotations

import io
import sys
import threading
import time
from pathlib import Path

import pytest

from moe_bench.bench.launcher import STATE_FAILED, STATE_SUCCEEDED, launch, prepare_run_dir
from moe_bench.bench.progress import (
    IterationEvent,
    LogTailer,
    ProgressReporter,
    ValidationEvent,
    format_duration,
    iteration_postfix,
    parse_progress_line,
    tail_lines,
)

REAL_ITERATION_LINE = (
    " [2026-12-28 15:21:00.000000] iteration       10/     100 | "
    "consumed samples:          640 | "
    "elapsed time per iteration (ms): 27900.0 | "
    "throughput per GPU (TFLOP/s/GPU): 12.345 | "
    "learning rate: 3.000000E-04 | global batch size:    64 | "
    "lm loss: 9.840000E+00 | loss scale: 65536.0 | grad norm: 1.234 | "
    "number of skipped iterations:   0 | "
    "number of nan iterations:   0 |"
)


def _iteration_line(step: int, total: int = 100, **overrides) -> str:
    fields = {
        "loss": "9.840000E+00",
        "lr": "3.000000E-04",
        "grad_norm": "1.234",
        "loss_scale": "65536.0",
        "skipped": 0,
        "nan": 0,
        "ms": "27900.0",
    }
    fields.update(overrides)
    return (
        f" [2026-12-28 15:21:00.000000] iteration {step:8d}/{total:8d} | "
        f"consumed samples: {step * 64:12d} | "
        f"elapsed time per iteration (ms): {fields['ms']} | "
        f"throughput per GPU (TFLOP/s/GPU): 12.345 | "
        f"learning rate: {fields['lr']} | global batch size:    64 | "
        f"lm loss: {fields['loss']} | loss scale: {fields['loss_scale']} | "
        f"grad norm: {fields['grad_norm']} | "
        f"number of skipped iterations: {fields['skipped']:3d} | "
        f"number of nan iterations: {fields['nan']:3d} |"
    )


# -- parser ---------------------------------------------------------------


def test_parse_real_megatron_iteration_line_all_parameters():
    event = parse_progress_line(REAL_ITERATION_LINE)
    assert isinstance(event, IterationEvent)
    assert event.iteration == 10
    assert event.total_iterations == 100
    assert event.lm_loss == pytest.approx(9.84)
    assert event.learning_rate == pytest.approx(3e-4)
    assert event.grad_norm == pytest.approx(1.234)
    assert event.loss_scale == 65536.0
    assert event.skipped_iterations == 0
    assert event.nan_iterations == 0
    assert event.seconds_per_step == pytest.approx(27.9)
    assert event.throughput_tflops == pytest.approx(12.345)
    assert event.consumed_samples == 640
    assert event.global_batch_size == 64
    postfix = iteration_postfix(event)
    assert list(postfix) == [
        "loss", "lr", "grad_norm", "loss_scale", "skipped", "nan",
        "s/step", "TFLOP/s", "samples",
    ]
    assert postfix["loss"] == "9.84"
    assert postfix["s/step"] == "27.9"
    assert postfix["skipped"] == "0"


def test_parse_validation_lines_and_reject_garbage():
    event = parse_progress_line(
        " validation loss at iteration 50 | lm loss value: 8.897256E+00 | "
        "lm loss PPL: 7.31E+03 |"
    )
    assert isinstance(event, ValidationEvent)
    assert event.iteration == 50
    assert event.validation_loss == pytest.approx(8.897256)
    post_loop = parse_progress_line(
        "validation loss at iteration 100 on validation set | "
        "lm loss value: 7.75E+00 |"
    )
    assert isinstance(post_loop, ValidationEvent)
    assert post_loop.split == "validation"
    assert parse_progress_line("some init spam") is None
    assert parse_progress_line("") is None
    # Partial fields degrade to None, never raise, never invent.
    partial = parse_progress_line("iteration 3/100 | lm loss: 1.5 |")
    assert isinstance(partial, IterationEvent)
    assert partial.learning_rate is None
    assert iteration_postfix(partial) == {"loss": "1.5"}


def test_format_duration():
    assert format_duration(0) == "00:00"
    assert format_duration(492) == "08:12"
    assert format_duration(3723) == "1:02:03"
    assert format_duration(None) == "--:--"
    assert format_duration(-1) == "--:--"


# -- reporter -------------------------------------------------------------


def test_plain_reporter_lines_carry_all_parameters_and_eta():
    stream = io.StringIO()
    now = [1000.0]
    reporter = ProgressReporter(
        "[1/4] M2 disabled seed17",
        total_steps=100,
        stream=stream,
        use_tqdm=False,
        clock=lambda: now[0],
    )
    reporter.on_line(_iteration_line(1, ms="180000.0"))  # init overhead
    now[0] += 279
    reporter.on_line(_iteration_line(10))
    reporter.on_line(
        "validation loss at iteration 50 | lm loss value: 8.91E+00 |"
    )
    reporter.close()
    out = stream.getvalue()
    assert "step 10/100" in out
    for token in (
        "loss=9.84", "lr=3.000e-04", "grad_norm=1.234",
        "loss_scale=65536", "skipped=0", "nan=0", "s/step=27.9",
        "TFLOP/s=12.345", "samples=640",
    ):
        assert token in out, token
    # ETA from median s/step excluding iteration 1: 90 * 27.9 = 2511s.
    assert "eta=41:51" in out
    assert "eval step 50 validation_loss=8.91" in out


def test_reporter_warns_once_on_skipped_and_nan():
    stream = io.StringIO()
    reporter = ProgressReporter("cell", stream=stream, use_tqdm=False)
    reporter.on_line(_iteration_line(10, skipped=2, nan=1))
    reporter.on_line(_iteration_line(20, skipped=3, nan=1))
    reporter.close()
    out = stream.getvalue()
    assert out.count("WARNING") == 2
    assert "skipped iterations = 2" in out
    assert "nan iterations = 1" in out


def test_reporter_heartbeat_only_after_silence():
    stream = io.StringIO()
    now = [0.0]
    reporter = ProgressReporter(
        "[1/4] M2 disabled seed17",
        total_steps=100,
        stream=stream,
        heartbeat_s=120,
        use_tqdm=False,
        clock=lambda: now[0],
    )
    reporter.maybe_heartbeat(elapsed_s=60, log_bytes=1024, pid=42)
    assert stream.getvalue() == ""
    now[0] = 121.0
    reporter.maybe_heartbeat(elapsed_s=121, log_bytes=86_016, pid=42)
    out = stream.getvalue()
    assert "still running" in out
    assert "elapsed=02:01" in out
    assert "log=84KiB" in out
    assert "pid=42" in out
    # No repeat until another heartbeat interval of silence.
    now[0] = 180.0
    reporter.maybe_heartbeat(elapsed_s=180)
    assert stream.getvalue().count("still running") == 1
    reporter.close()


def test_reporter_failure_disables_display_never_raises():
    class BrokenStream(io.StringIO):
        def write(self, text):  # noqa: D102
            raise OSError("broken pipe")

    reporter = ProgressReporter("cell", stream=BrokenStream(), use_tqdm=False)
    reporter.on_line(_iteration_line(10))  # must not raise
    reporter.maybe_heartbeat(elapsed_s=999)
    reporter.close()


def test_tqdm_reporter_renders_bar_with_postfix():
    pytest.importorskip("tqdm")
    stream = io.StringIO()
    reporter = ProgressReporter(
        "[1/4] M2 disabled seed17",
        total_steps=100,
        stream=stream,
        use_tqdm=True,
    )
    assert reporter.uses_tqdm
    reporter.on_line(_iteration_line(10))
    reporter.on_line(
        "validation loss at iteration 50 | lm loss value: 8.91E+00 |"
    )
    reporter.close()
    out = stream.getvalue()
    assert "10/100" in out
    assert "loss=9.84" in out
    assert "skipped=0" in out
    assert "eval step 50" in out


def test_non_tty_stream_falls_back_to_plain_lines():
    reporter = ProgressReporter("cell", stream=io.StringIO())
    assert not reporter.uses_tqdm
    reporter.close()


# -- tailer ---------------------------------------------------------------


def test_tailer_partial_lines_missing_file_and_drain(tmp_path):
    path = tmp_path / "stdout.log"
    lines: list[str] = []
    tailer = LogTailer(path, lines.append, poll_s=0.01)
    tailer.start()
    time.sleep(0.05)  # file does not exist yet: no crash
    path.write_text("first\npartial", encoding="utf-8")
    deadline = time.monotonic() + 2
    while "first" not in lines and time.monotonic() < deadline:
        time.sleep(0.01)
    assert lines == ["first"]  # partial line held back
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(" line\nlast-no-newline")
    tailer.stop_and_drain()
    assert lines == ["first", "partial line", "last-no-newline"]


def test_tailer_callback_failure_never_propagates(tmp_path):
    path = tmp_path / "stdout.log"
    path.write_text("boom\n", encoding="utf-8")

    def bad_callback(line: str) -> None:
        raise RuntimeError("display exploded")

    tailer = LogTailer(path, bad_callback, poll_s=0.01)
    tailer.start()
    tailer.stop_and_drain()  # must not raise


def test_tail_lines_bounded_and_missing(tmp_path):
    path = tmp_path / "stderr.log"
    path.write_text("\n".join(f"line {i}" for i in range(100)) + "\n")
    assert tail_lines(path, 3) == ["line 97", "line 98", "line 99"]
    assert tail_lines(tmp_path / "missing.log", 5) == []
    assert tail_lines(path, 0) == []


# -- launcher integration ---------------------------------------------------

_FAKE_TRAIN = (
    "import sys, time\n"
    "print('init spam', flush=True)\n"
    f"print({_iteration_line(10)!r}, flush=True)\n"
    "print('validation loss at iteration 50 | lm loss value: 8.91E+00 |', flush=True)\n"
    "print('a warning', file=sys.stderr, flush=True)\n"
    "time.sleep(0.6)\n"
    f"print({_iteration_line(100)!r}, flush=True)\n"
)


def test_launcher_progress_live_and_logs_byte_identical(tmp_path):
    plain_dir = prepare_run_dir(tmp_path, "cell-plain", {})
    plain_state = launch([sys.executable, "-c", _FAKE_TRAIN], plain_dir)
    assert plain_state["state"] == STATE_SUCCEEDED

    stream = io.StringIO()
    reporter = ProgressReporter(
        "[1/4] M2 disabled seed17",
        total_steps=100,
        stream=stream,
        heartbeat_s=120,
        use_tqdm=False,
    )
    live_dir = prepare_run_dir(tmp_path, "cell-live", {})
    result: dict = {}

    def run() -> None:
        result["state"] = launch(
            [sys.executable, "-c", _FAKE_TRAIN],
            live_dir,
            progress=reporter,
        )

    thread = threading.Thread(target=run)
    thread.start()
    # Live: step line visible while the cell is still sleeping.
    deadline = time.monotonic() + 5
    while "step 10/100" not in stream.getvalue():
        assert time.monotonic() < deadline, stream.getvalue()
        time.sleep(0.01)
    assert thread.is_alive()
    thread.join(timeout=10)
    assert result["state"]["state"] == STATE_SUCCEEDED
    out = stream.getvalue()
    assert "loss=9.84" in out
    assert "eval step 50" in out
    assert "step 100/100" in out
    # Evidence path untouched: identical bytes with and without progress.
    for name in ("stdout.log", "stderr.log"):
        assert (live_dir / "logs" / name).read_bytes() == (
            plain_dir / "logs" / name
        ).read_bytes()


def test_launcher_heartbeat_during_silence_and_timeout_preserved(tmp_path):
    stream = io.StringIO()
    reporter = ProgressReporter(
        "cell", total_steps=100, stream=stream,
        heartbeat_s=0.3, use_tqdm=False,
    )
    run_dir = prepare_run_dir(tmp_path, "cell-silent", {})
    state = launch(
        [sys.executable, "-c", "import time; time.sleep(1.0)"],
        run_dir,
        progress=reporter,
    )
    assert state["state"] == STATE_SUCCEEDED
    assert "still running" in stream.getvalue()

    timeout_dir = prepare_run_dir(tmp_path, "cell-timeout", {})
    state = launch(
        [sys.executable, "-c", "import time; time.sleep(5)"],
        timeout_dir,
        timeout_s=0.5,
        progress=ProgressReporter(
            "cell", stream=io.StringIO(), heartbeat_s=0.2, use_tqdm=False
        ),
    )
    assert state["state"] == STATE_FAILED
    assert "timeout" in (state["failure"] or "")


def test_launcher_sets_pythonunbuffered(tmp_path):
    run_dir = prepare_run_dir(tmp_path, "cell-env", {})
    state = launch(
        [
            sys.executable, "-c",
            "import os; print(os.environ.get('PYTHONUNBUFFERED'))",
        ],
        run_dir,
    )
    assert state["state"] == STATE_SUCCEEDED
    assert (run_dir / "logs" / "stdout.log").read_text().strip() == "1"


# -- sweep wiring -----------------------------------------------------------


def _sweep_config(tmp_path):
    from moe_bench.bench.launch_builder import LaunchConfig

    for name in ("train", "valid"):
        (tmp_path / f"{name}.bin").touch()
        (tmp_path / f"{name}.idx").touch()
    (tmp_path / "pretrain_gpt.py").touch()
    (tmp_path / "sitecustomize.py").write_text("# bootstrap\n")
    return LaunchConfig(
        megatron_root=tmp_path,
        megatron_script=None,
        nproc_per_node=1,
        device_ids="0",
        data_train_prefix=tmp_path / "train",
        data_valid_prefix=tmp_path / "valid",
        tokenizer_dir=tmp_path,
        sitecustomize_dir=tmp_path,
        allow_incomplete_plan=False,
    )


def _patch_preflight(monkeypatch):
    from moe_bench.bench import preflight as preflight_module
    from moe_bench.bench.preflight import PreflightResult

    monkeypatch.setattr(
        preflight_module,
        "run_preflight",
        lambda **kwargs: [PreflightResult("cuda", "pass", "1 GPU")],
    )
    monkeypatch.setattr(
        preflight_module, "gate", lambda results, allow_skipped: None
    )


def test_sweep_progress_headers_success_and_completed_fork(tmp_path, monkeypatch):
    from moe_bench.bench import sweep as sweep_module
    from moe_bench.bench.sweep import run_sweep

    _patch_preflight(monkeypatch)
    plan_path = Path(__file__).resolve().parents[2] / "plan.json"
    calls = []

    def fake_launch(argv, run_dir, *, env_extra=None, timeout_s=None, progress=None):
        calls.append(run_dir)
        assert env_extra["PYTHONUNBUFFERED"] == "1"
        logs = Path(run_dir) / "logs"
        logs.mkdir(exist_ok=True)
        (logs / "stdout.log").write_text(
            _iteration_line(100)
            + "\nvalidation loss at iteration 100 on validation set | "
            "lm loss value: 7.75E+00 |\n",
            encoding="utf-8",
        )
        (logs / "stderr.log").write_text("", encoding="utf-8")
        if progress is not None:
            progress.on_line(_iteration_line(10))
            progress.close()
        return {
            "state": STATE_SUCCEEDED,
            "exit_code": 0,
            "failure": None,
        }

    monkeypatch.setattr(sweep_module, "launch", fake_launch)
    stream = io.StringIO()
    result = run_sweep(
        plan_path,
        tmp_path / "runs",
        _sweep_config(tmp_path),
        arms="M2",
        seeds="17",
        expected_cells=4,
        timeout_s=21600,
        progress_stream=stream,
    )
    assert [r["status"] for r in result["results"]] == [STATE_SUCCEEDED] * 4
    assert result["progress"] is True
    out = stream.getvalue()
    assert "sweep: 4 cell(s)" in out
    assert "[PASS] cuda: 1 GPU" in out  # preflight immediate
    assert "[1/4] M2 disabled seed17 cell" in out
    assert "step 10/100" in out and "loss=9.84" in out
    assert out.count("SUCCEEDED duration=") == 4
    assert "validation_nll=7.75" in out

    # Completed rerun forks v2 with a loud warning and reruns; the
    # completed v1 folder is preserved untouched.
    calls.clear()
    stream2 = io.StringIO()
    result2 = run_sweep(
        plan_path,
        tmp_path / "runs",
        _sweep_config(tmp_path),
        arms="M2",
        seeds="17",
        expected_cells=4,
        timeout_s=21600,
        progress_stream=stream2,
    )
    assert len(calls) == 4
    assert [r["status"] for r in result2["results"]] == [STATE_SUCCEEDED] * 4
    assert result2["version"] == 2 and result2["forked"] is True
    assert result2["out_root"].endswith("runs-v2")
    assert "already complete" in stream2.getvalue()
    assert f"OUT_ROOT={tmp_path / 'runs-v2'}" in stream2.getvalue()


def test_sweep_failure_prints_immediate_tail_and_stops(tmp_path, monkeypatch):
    from moe_bench.bench import sweep as sweep_module
    from moe_bench.bench.sweep import run_sweep

    _patch_preflight(monkeypatch)
    plan_path = Path(__file__).resolve().parents[2] / "plan.json"

    def fake_launch(argv, run_dir, *, env_extra=None, timeout_s=None, progress=None):
        logs = Path(run_dir) / "logs"
        logs.mkdir(exist_ok=True)
        (logs / "stdout.log").write_text(
            "init spam\n" + _iteration_line(10) + "\n", encoding="utf-8"
        )
        (logs / "stderr.log").write_text(
            "Traceback (most recent call last):\n"
            "RuntimeError: CUDA out of memory\n",
            encoding="utf-8",
        )
        if progress is not None:
            progress.close()
        return {
            "state": STATE_FAILED,
            "exit_code": 1,
            "failure": "process exited with code 1",
        }

    monkeypatch.setattr(sweep_module, "launch", fake_launch)
    stream = io.StringIO()
    result = run_sweep(
        plan_path,
        tmp_path / "runs",
        _sweep_config(tmp_path),
        arms="M2",
        seeds="17",
        expected_cells=4,
        timeout_s=21600,
        progress_stream=stream,
    )
    assert len(result["results"]) == 1  # first failure stops sweep
    out = stream.getvalue()
    assert "[1/4] M2 disabled seed17 FAILED" in out
    assert "last 2 lines of logs/stderr.log" in out
    assert "RuntimeError: CUDA out of memory" in out
    assert "full logs in" in out


def test_sweep_no_progress_is_silent(tmp_path, monkeypatch):
    from moe_bench.bench import sweep as sweep_module
    from moe_bench.bench.sweep import run_sweep

    _patch_preflight(monkeypatch)
    plan_path = Path(__file__).resolve().parents[2] / "plan.json"

    def fake_launch(argv, run_dir, *, env_extra=None, timeout_s=None, progress=None):
        assert progress is None
        logs = Path(run_dir) / "logs"
        logs.mkdir(exist_ok=True)
        (logs / "stdout.log").write_text(
            "validation loss at iteration 100 | lm loss value: 7.75E+00 |\n",
            encoding="utf-8",
        )
        (logs / "stderr.log").write_text("", encoding="utf-8")
        return {"state": STATE_SUCCEEDED, "exit_code": 0, "failure": None}

    monkeypatch.setattr(sweep_module, "launch", fake_launch)
    stream = io.StringIO()
    result = run_sweep(
        plan_path,
        tmp_path / "runs",
        _sweep_config(tmp_path),
        arms="M2",
        seeds="17",
        expected_cells=4,
        progress=False,
        progress_stream=stream,
    )
    assert result["progress"] is False
    assert stream.getvalue() == ""
