"""Live, display-only progress for long Megatron training cells.

Design contract (principal rules):

* Evidence first.  The training subprocess keeps writing ``logs/stdout.log``
  and ``logs/stderr.log`` directly, exactly as before this module existed.
  Progress is a *reader* of those files; it never sits in the write path,
  so log bytes, state, registry, telemetry, argv, and the locked plan are
  all untouched by display code.
* Progress can never kill training.  Every rendering and tailing path is
  guarded: a parser surprise, a broken pipe on the console, a missing
  tqdm, or a tailer thread failure disables display and lets the run
  continue.  The only fatal errors remain the launcher's own.
* Permanent lines for permanent facts.  Cell start/end, evaluation
  results, skipped/nan warnings, heartbeats, and failure tails are plain
  flushed lines that survive in saved notebook output.  The tqdm bar is
  a transient view on top of the same parsed events; when tqdm is
  unavailable or the stream is not a TTY (Colab ``!command`` capture),
  the same events render as plain step lines with identical parameters.
* No invented numbers.  Every postfix value is parsed from the Megatron
  iteration line itself; absent fields are omitted, never defaulted.
  ETA is derived from the median reported seconds/step (iteration 1 is
  excluded: it carries model/data initialisation overhead).
"""

from __future__ import annotations

import logging
import math
import re
import statistics
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, TextIO

logger = logging.getLogger(__name__)

# Megatron (pinned 62c063f) iteration line, fields separated by " | ":
# [2026-12-28 15:21:00.000000] iteration       10/     100 | consumed
# samples:          640 | elapsed time per iteration (ms): 27900.0 |
# throughput per GPU (TFLOP/s/GPU): 12.3 | learning rate: 3.000E-04 |
# global batch size:    64 | lm loss: 9.840000E+00 | loss scale: 65536.0 |
# grad norm: 1.234 | number of skipped iterations:   0 | number of nan
# iterations:   0 |
_ITERATION_RE = re.compile(r"\biteration\s+(\d+)\s*/\s*(\d+)\b", re.IGNORECASE)
_VALIDATION_RE = re.compile(
    r"\bvalidation\s+loss\s+at\s+iteration\s+(\d+)"
    r"(?:\s+on\s+([a-z_-]+)\s+set)?[^\n]*?"
    r"lm loss value:\s*([0-9.eE+-]+)",
    re.IGNORECASE,
)

_FLOAT = r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
_FIELD_RES = {
    "consumed_samples": re.compile(
        r"consumed samples:\s*(\d+)", re.IGNORECASE
    ),
    "elapsed_ms_per_iter": re.compile(
        r"elapsed time per iteration \(ms\):\s*" + _FLOAT, re.IGNORECASE
    ),
    "throughput_tflops": re.compile(
        r"throughput[^:|]*:\s*" + _FLOAT, re.IGNORECASE
    ),
    "learning_rate": re.compile(r"learning rate:\s*" + _FLOAT, re.IGNORECASE),
    "global_batch_size": re.compile(
        r"global batch size:\s*(\d+)", re.IGNORECASE
    ),
    "lm_loss": re.compile(r"\blm loss:\s*" + _FLOAT, re.IGNORECASE),
    "loss_scale": re.compile(r"loss scale:\s*" + _FLOAT, re.IGNORECASE),
    "grad_norm": re.compile(r"grad norm:\s*" + _FLOAT, re.IGNORECASE),
    "skipped_iterations": re.compile(
        r"number of skipped iterations:\s*(\d+)", re.IGNORECASE
    ),
    "nan_iterations": re.compile(
        r"number of nan iterations:\s*(\d+)", re.IGNORECASE
    ),
}
_INT_FIELDS = {
    "consumed_samples",
    "global_batch_size",
    "skipped_iterations",
    "nan_iterations",
}


@dataclass(frozen=True)
class IterationEvent:
    """One parsed Megatron training-iteration log line."""

    iteration: int
    total_iterations: int
    lm_loss: float | None = None
    learning_rate: float | None = None
    grad_norm: float | None = None
    loss_scale: float | None = None
    skipped_iterations: int | None = None
    nan_iterations: int | None = None
    elapsed_ms_per_iter: float | None = None
    throughput_tflops: float | None = None
    consumed_samples: int | None = None
    global_batch_size: int | None = None

    @property
    def seconds_per_step(self) -> float | None:
        if self.elapsed_ms_per_iter is None:
            return None
        return self.elapsed_ms_per_iter / 1000.0


@dataclass(frozen=True)
class ValidationEvent:
    """One parsed Megatron validation-loss log line."""

    iteration: int
    validation_loss: float
    split: str | None = None


ProgressEvent = IterationEvent | ValidationEvent


def parse_progress_line(line: str) -> ProgressEvent | None:
    """Parse one log line; return ``None`` for anything unrecognised.

    Validation lines are checked first: they contain the word
    "iteration" but are not training-step progress.  Malformed numeric
    fields degrade to ``None`` for that field instead of raising --
    display parsing must never become a failure mode for training.
    """
    if not line:
        return None
    validation = _VALIDATION_RE.search(line)
    if validation:
        try:
            loss = float(validation.group(3))
        except ValueError:
            return None
        if not math.isfinite(loss):
            return None
        split = validation.group(2)
        return ValidationEvent(
            iteration=int(validation.group(1)),
            validation_loss=loss,
            split=split.lower() if split else None,
        )
    iteration = _ITERATION_RE.search(line)
    if not iteration:
        return None
    values: dict[str, float | int | None] = {}
    for name, pattern in _FIELD_RES.items():
        match = pattern.search(line)
        if match is None:
            values[name] = None
            continue
        try:
            if name in _INT_FIELDS:
                values[name] = int(match.group(1))
            else:
                number = float(match.group(1))
                values[name] = number if math.isfinite(number) else None
        except ValueError:
            values[name] = None
    return IterationEvent(
        iteration=int(iteration.group(1)),
        total_iterations=int(iteration.group(2)),
        **values,  # type: ignore[arg-type]
    )


def format_duration(seconds: float | None) -> str:
    """``MM:SS`` under an hour, ``H:MM:SS`` above; ``--:--`` if unknown."""
    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        return "--:--"
    total = int(round(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _format_float(value: float) -> str:
    if value != 0 and (abs(value) < 1e-3 or abs(value) >= 1e7):
        return f"{value:.3e}"
    return f"{value:.6g}"


def iteration_postfix(event: IterationEvent) -> dict[str, str]:
    """Ordered tqdm postfix / plain-line parameters beside the loss.

    Only fields Megatron actually reported appear, in a stable order:
    loss first, then optimiser health (lr, grad norm, loss scale),
    correctness counters (skipped, nan), then speed and consumption.
    """
    postfix: dict[str, str] = {}
    if event.lm_loss is not None:
        postfix["loss"] = _format_float(event.lm_loss)
    if event.learning_rate is not None:
        postfix["lr"] = _format_float(event.learning_rate)
    if event.grad_norm is not None:
        postfix["grad_norm"] = _format_float(event.grad_norm)
    if event.loss_scale is not None:
        postfix["loss_scale"] = _format_float(event.loss_scale)
    if event.skipped_iterations is not None:
        postfix["skipped"] = str(event.skipped_iterations)
    if event.nan_iterations is not None:
        postfix["nan"] = str(event.nan_iterations)
    # Iteration 1 elapsed carries initialisation overhead; showing it
    # as s/step would mislead.  It is also excluded from the ETA median.
    if event.seconds_per_step is not None and event.iteration > 1:
        postfix["s/step"] = f"{event.seconds_per_step:.1f}"
    if event.throughput_tflops is not None:
        postfix["TFLOP/s"] = _format_float(event.throughput_tflops)
    if event.consumed_samples is not None:
        postfix["samples"] = str(event.consumed_samples)
    return postfix


class ProgressReporter:
    """Render parsed progress events as a tqdm bar or plain lines.

    Thread-safe: the tailer thread feeds :meth:`on_line` while the
    launcher thread calls :meth:`maybe_heartbeat` and :meth:`close`.
    Every public method is failure-isolated; the first rendering error
    disables the reporter (logged once) and training continues silently,
    which is exactly the pre-progress behaviour.
    """

    def __init__(
        self,
        label: str,
        *,
        total_steps: int | None = None,
        stream: TextIO | None = None,
        heartbeat_s: float = 120.0,
        use_tqdm: bool | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.label = label
        self.total_steps = total_steps
        self.stream = stream if stream is not None else sys.stderr
        self.heartbeat_s = heartbeat_s
        self._clock = clock
        self._lock = threading.Lock()
        self._started = clock()
        self._last_event_at = self._started
        self._last_heartbeat_at = self._started
        self._last_iteration: int | None = None
        self._seconds_per_step: list[float] = []
        self._warned_skipped = False
        self._warned_nan = False
        self._disabled = False
        self._closed = False
        self._bar = None
        self._tqdm_cls = self._resolve_tqdm(use_tqdm)

    def _resolve_tqdm(self, use_tqdm: bool | None):
        if use_tqdm is False:
            return None
        try:
            is_tty = bool(self.stream.isatty())
        except Exception:
            is_tty = False
        if use_tqdm is None and not is_tty:
            # Colab "!command" capture and log redirection are not TTYs:
            # carriage-return bar redraws pollute saved output there.
            # Plain lines carry identical parameters.
            return None
        try:
            from tqdm import tqdm
        except Exception:
            return None
        return tqdm

    @property
    def uses_tqdm(self) -> bool:
        return self._tqdm_cls is not None

    # -- internal rendering helpers; callers hold the lock -------------

    def _write_line(self, text: str) -> None:
        if self._bar is not None:
            self._bar.write(text, file=self.stream)
        else:
            self.stream.write(text + "\n")
            self.stream.flush()

    def _eta_s(self, event: IterationEvent) -> float | None:
        remaining = event.total_iterations - event.iteration
        if remaining <= 0:
            return 0.0
        if not self._seconds_per_step:
            return None
        return remaining * statistics.median(self._seconds_per_step)

    def _ensure_bar(self, total: int) -> None:
        if self._tqdm_cls is None or self._bar is not None:
            return
        self._bar = self._tqdm_cls(
            total=total,
            desc=self.label,
            file=self.stream,
            dynamic_ncols=True,
            leave=True,
            bar_format=(
                "{desc}: {percentage:3.0f}%|{bar}| "
                "{n_fmt}/{total_fmt} [{elapsed}, {postfix}]"
            ),
        )

    def _on_iteration(self, event: IterationEvent) -> None:
        self._last_iteration = event.iteration
        # Iteration 1 elapsed includes model/data initialisation; it
        # would poison the ETA median for the whole cell.
        if event.iteration > 1 and event.seconds_per_step:
            self._seconds_per_step.append(event.seconds_per_step)
            del self._seconds_per_step[:-20]
        postfix = iteration_postfix(event)
        eta = self._eta_s(event)
        if eta is not None:
            postfix["eta"] = format_duration(eta)
        self._ensure_bar(event.total_iterations)
        if self._bar is not None:
            self._bar.total = event.total_iterations
            self._bar.n = min(event.iteration, event.total_iterations)
            self._bar.set_postfix(postfix, refresh=True)
        else:
            params = " ".join(f"{k}={v}" for k, v in postfix.items())
            elapsed = format_duration(self._clock() - self._started)
            self._write_line(
                f"{self.label} step {event.iteration}/"
                f"{event.total_iterations} {params} elapsed={elapsed}"
            )
        if event.skipped_iterations and not self._warned_skipped:
            self._warned_skipped = True
            self._write_line(
                f"WARNING {self.label}: skipped iterations = "
                f"{event.skipped_iterations} at step {event.iteration} "
                "(hard-abort condition; see protocol)"
            )
        if event.nan_iterations and not self._warned_nan:
            self._warned_nan = True
            self._write_line(
                f"WARNING {self.label}: nan iterations = "
                f"{event.nan_iterations} at step {event.iteration} "
                "(hard-abort condition; see protocol)"
            )

    def _on_validation(self, event: ValidationEvent) -> None:
        split = f" split={event.split}" if event.split else ""
        self._write_line(
            f"{self.label} eval step {event.iteration} "
            f"validation_loss={_format_float(event.validation_loss)}{split} "
            f"elapsed={format_duration(self._clock() - self._started)}"
        )

    def _guarded(self, action: Callable[[], None]) -> None:
        if self._disabled or self._closed:
            return
        with self._lock:
            if self._disabled or self._closed:
                return
            try:
                action()
            except Exception as exc:  # display must never kill training
                self._disabled = True
                logger.warning(
                    "progress display disabled for %s: %s", self.label, exc
                )
                try:
                    if self._bar is not None:
                        self._bar.close()
                except Exception:
                    pass
                self._bar = None

    # -- public API -----------------------------------------------------

    def on_line(self, line: str) -> None:
        """Feed one raw log line; unrecognised lines are ignored."""
        event = parse_progress_line(line)
        if event is None:
            return

        def render() -> None:
            self._last_event_at = self._clock()
            if isinstance(event, IterationEvent):
                self._on_iteration(event)
            else:
                self._on_validation(event)

        self._guarded(render)

    def maybe_heartbeat(
        self,
        *,
        elapsed_s: float,
        log_bytes: int | None = None,
        pid: int | None = None,
    ) -> None:
        """Emit a still-running line after ``heartbeat_s`` of silence.

        Covers model/data initialisation and evaluation phases, where
        Megatron writes no iteration lines for minutes.  Silence must
        never be indistinguishable from a hang again.
        """
        if self.heartbeat_s <= 0:
            return
        now = self._clock()
        if now - self._last_event_at < self.heartbeat_s:
            return
        if now - self._last_heartbeat_at < self.heartbeat_s:
            return

        def render() -> None:
            self._last_heartbeat_at = self._clock()
            step = (
                f" last_step={self._last_iteration}/{self.total_steps}"
                if self._last_iteration is not None and self.total_steps
                else ""
            )
            size = (
                f" log={log_bytes / 1024:.0f}KiB"
                if log_bytes is not None
                else ""
            )
            process = f" pid={pid}" if pid is not None else ""
            self._write_line(
                f"{self.label} still running "
                f"elapsed={format_duration(elapsed_s)}{step}{size}{process}"
            )

        self._guarded(render)

    def close(self) -> None:
        """Finish the bar at its true position; never raises."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                if self._bar is not None:
                    self._bar.refresh()
                    self._bar.close()
            except Exception:
                pass
            self._bar = None


class LogTailer:
    """Follow a growing log file and deliver complete lines to a callback.

    Reads only appended bytes, buffers a partial final line until its
    newline arrives, tolerates the file not existing yet and truncation
    (size shrinking resets the offset), and drains to EOF -- including a
    final line without newline -- when stopped after process exit.
    Callback and I/O failures are reported once via ``on_error`` and
    never propagate into the training path.
    """

    def __init__(
        self,
        path: Path,
        on_line: Callable[[str], None],
        *,
        poll_s: float = 0.25,
        on_error: Callable[[Exception], None] | None = None,
    ) -> None:
        self.path = Path(path)
        self._on_line = on_line
        self._poll_s = poll_s
        self._on_error = on_error
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._offset = 0
        self._partial = b""
        self._error_reported = False

    def start(self) -> None:
        self._thread = threading.Thread(
            target=self._run, name=f"log-tailer-{self.path.name}", daemon=True
        )
        self._thread.start()

    def _report_error(self, exc: Exception) -> None:
        if self._error_reported:
            return
        self._error_reported = True
        logger.warning("progress tailer for %s failed: %s", self.path, exc)
        if self._on_error is not None:
            try:
                self._on_error(exc)
            except Exception:
                pass

    def _deliver(self, raw: bytes) -> None:
        try:
            self._on_line(raw.decode("utf-8", errors="replace"))
        except Exception as exc:
            self._report_error(exc)

    def _read_appended(self, *, final: bool) -> None:
        try:
            size = self.path.stat().st_size
        except FileNotFoundError:
            return
        except OSError as exc:
            self._report_error(exc)
            return
        if size < self._offset:  # truncated/rotated: start over
            self._offset = 0
            self._partial = b""
        if size == self._offset and not final:
            return
        try:
            with open(self.path, "rb") as handle:
                handle.seek(self._offset)
                chunk = handle.read()
                self._offset = handle.tell()
        except OSError as exc:
            self._report_error(exc)
            return
        data = self._partial + chunk
        lines = data.split(b"\n")
        if final:
            self._partial = b""
            complete = lines
        else:
            self._partial = lines.pop()
            complete = lines
        for raw in complete:
            if raw.strip():
                self._deliver(raw.rstrip(b"\r"))

    def _run(self) -> None:
        while not self._stop.wait(self._poll_s):
            try:
                self._read_appended(final=False)
            except Exception as exc:  # tailer must never kill training
                self._report_error(exc)
                return

    def stop_and_drain(self, timeout_s: float = 5.0) -> None:
        """Stop polling, then deliver every remaining line exactly once."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)
        try:
            self._read_appended(final=True)
        except Exception as exc:
            self._report_error(exc)


def tail_lines(path: Path, count: int, *, max_bytes: int = 262_144) -> list[str]:
    """Last ``count`` lines of a log file, bounded read, never raises."""
    if count <= 0:
        return []
    try:
        size = Path(path).stat().st_size
        with open(path, "rb") as handle:
            handle.seek(max(0, size - max_bytes))
            data = handle.read()
    except OSError:
        return []
    text = data.decode("utf-8", errors="replace")
    lines = text.splitlines()
    if size > max_bytes and lines:
        lines = lines[1:]  # first line may be cut mid-way
    return lines[-count:]
