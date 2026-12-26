"""Create the benchmark's primary-outcome JSON from captured Megatron logs."""

from __future__ import annotations

import math
import re
from pathlib import Path

from moe_bench.data import hashing, jsonlio

VALIDATION_RE = re.compile(
    r"\bvalidation\s+loss\s+at\s+iteration\s+(\d+)"
    r"(?:\s+on\s+([a-z_-]+)\s+set)?[^\n]*?"
    r"lm loss value:\s*([0-9.eE+-]+)",
    re.IGNORECASE,
)
SUMMARY_FILENAME = "summary.json"
STDOUT_PATH = Path("logs") / "stdout.log"


def create_summary_from_stdout(run_dir: Path) -> dict | None:
    """Write a summary from the last validation-split evaluation result.

    Accepts both Megatron 62c063f2 validation log forms:
    - in-loop: ``validation loss at iteration N | lm loss value: ...``
    - post-loop: ``validation loss at iteration N on validation set | lm loss value: ...``

    Explicitly non-validation splits (e.g. ``on test set``) are rejected, and
    training-step loss lines do not match ``VALIDATION_RE``.
    An existing summary is left untouched for immutable legacy workflows.
    """
    run_dir = Path(run_dir)
    summary_path = run_dir / SUMMARY_FILENAME
    if summary_path.is_file():
        return jsonlio.read_json(summary_path)

    log_path = run_dir / STDOUT_PATH
    if not log_path.is_file():
        return None
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    validations = []
    for iteration_text, split_text, loss_text in VALIDATION_RE.findall(log_text):
        split_label = (split_text or "").lower()
        if split_label not in ("", "validation"):
            continue
        loss = float(loss_text)
        if not math.isfinite(loss):
            continue
        validations.append(
            {"iteration": int(iteration_text), "validation_nll": loss}
        )
    if not validations:
        return None

    final = validations[-1]
    summary = {
        "schema_version": 1,
        "metric": "validation_nll",
        "metric_split": "validation",
        "validation_nll": final["validation_nll"],
        "validation_iteration": final["iteration"],
        "validation_evaluation_count": len(validations),
        "source_log": STDOUT_PATH.as_posix(),
        "source_log_sha256": hashing.sha256_file(log_path),
    }
    jsonlio.write_json_atomic(summary_path, summary)
    return summary
