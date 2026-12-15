"""Real tests for experiments/megatron_feedback/analyze.py (P0 gap).

Every test builds synthetic run directories by hand and calls the REAL
analyze.py code paths (load_run, parse_training_log, load_shape_metrics,
main). No fakes of the analyzer itself.

Conventions from analyze.py (read from source):
- run dir contains cell.json (seed, capacity_factor, scope, feedback, top_k)
  and telemetry/rank*_layers.jsonl rows with keys step, layer,
  requested_local, admitted_local, capacity_local, bias_before, bias_after.
- validation log lines match: "validation loss at iteration N ... lm loss
  value: X" (case-insensitive).
- main() returns 1 when summary["violations"] is non-empty, else 0, and
  always writes telemetry_checks.json.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments" / "megatron_feedback"))

from analyze import load_run, load_shape_metrics, main as analyze_main, parse_training_log


def _write_run(root: Path, name: str, *, seed=17, capacity_factor="disabled",
               scope="global", feedback="requested", top_k=2, rows=None,
               validation_loss=None):
    run = root / name
    (run / "telemetry").mkdir(parents=True)
    cell = {"seed": seed, "capacity_factor": capacity_factor, "scope": scope,
            "feedback": feedback, "top_k": top_k}
    (run / "cell.json").write_text(json.dumps(cell), encoding="utf-8")
    if rows is not None:
        with (run / "telemetry" / "rank0_layers.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
    log_lines = []
    if validation_loss is not None:
        # The "on validation set" marker is what makes parse_training_log
        # report split == "validation" (EVALUATION_RE); without it the row
        # parses as split "unspecified" and main() reports no explicit
        # validation-set loss.
        log_lines.append(
            f"validation loss at iteration 20 on validation set: "
            f"lm loss value: {validation_loss}"
        )
    (run / "stdout.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    return run


def _row(step, *, requested, admitted, capacity=None, bias=None, layer=1):
    bias = bias if bias is not None else [0.0] * len(admitted)
    return {"step": step, "layer": layer, "requested_local": requested,
            "admitted_local": admitted, "capacity_local": capacity,
            "bias_before": bias, "bias_after": bias}


def test_clean_paired_no_drop_run_has_no_violations(tmp_path, capsys):
    # Paired requested/admitted arms, capacity disabled, same seed, identical
    # telemetry: the no-drop control must pass (no_drop_pairs == 1) and the
    # analyzer must exit 0.
    rows = [_row(0, requested=[4, 2, 0, 2], admitted=[4, 2, 0, 2])]
    _write_run(tmp_path, "seed17_off_requested_global", feedback="requested",
               rows=rows, validation_loss=2.5)
    _write_run(tmp_path, "seed17_off_admitted_global", feedback="admitted",
               rows=rows, validation_loss=2.5)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sys, "argv", ["analyze.py", str(tmp_path)])
        rc = analyze_main()
    assert rc == 0
    summary = json.loads((tmp_path / "telemetry_checks.json").read_text(encoding="utf-8"))
    assert summary["violations"] == []
    assert summary["no_drop_pairs"] == 1
    assert summary["runs"] == 2
    assert summary["rows"] == 2


def test_admitted_exceeds_requested_is_a_violation(tmp_path, capsys):
    # Expert 0: admitted 5 > requested 4. Must be flagged and exit 1.
    bad = [_row(0, requested=[4, 2, 0, 2], admitted=[5, 2, 0, 2])]
    good = [_row(0, requested=[4, 2, 0, 2], admitted=[4, 2, 0, 2])]
    _write_run(tmp_path, "seed17_off_requested_global", feedback="requested",
               rows=good, validation_loss=2.5)
    _write_run(tmp_path, "seed17_off_admitted_global", feedback="admitted",
               rows=bad, validation_loss=2.5)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sys, "argv", ["analyze.py", str(tmp_path)])
        rc = analyze_main()
    assert rc == 1
    summary = json.loads((tmp_path / "telemetry_checks.json").read_text(encoding="utf-8"))
    messages = [v["error"] for v in summary["violations"]]
    assert "admitted count exceeds requested count" in messages


def test_admitted_exceeds_capacity_is_a_violation(tmp_path, capsys):
    # Capacity enabled (1.0): capacity [3, 3, 3, 3], admitted [4, 2, 0, 2]
    # exceeds capacity on expert 0. Requested must still conserve: sum 8.
    rows = [_row(0, requested=[4, 2, 0, 2], admitted=[4, 2, 0, 2],
                 capacity=[3, 3, 3, 3])]
    _write_run(tmp_path, "seed17_cf_requested_global", feedback="requested",
               capacity_factor=1.0, rows=rows, validation_loss=2.5)
    _write_run(tmp_path, "seed17_cf_admitted_global", feedback="admitted",
               capacity_factor=1.0, rows=rows, validation_loss=2.5)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sys, "argv", ["analyze.py", str(tmp_path)])
        rc = analyze_main()
    assert rc == 1
    summary = json.loads((tmp_path / "telemetry_checks.json").read_text(encoding="utf-8"))
    messages = [v["error"] for v in summary["violations"]]
    assert "admitted count exceeds accumulated capacity" in messages


def test_empty_runs_dir_reports_both_violations_and_exits_1(tmp_path, capsys):
    # The exact failure mode from the Colab session: no run cells at all.
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sys, "argv", ["analyze.py", str(tmp_path)])
        rc = analyze_main()
    assert rc == 1
    summary = json.loads((tmp_path / "telemetry_checks.json").read_text(encoding="utf-8"))
    messages = [v["error"] for v in summary["violations"]]
    assert "no run cell metadata found" in messages
    assert "no paired requested/admitted drop-off control found" in messages


def test_parse_training_log_extracts_validation_and_training():
    import tempfile

    log = (
        "iteration 10 / 20 | elapsed time per iteration (ms): 123.5 | lm loss: 3.25\n"
        "validation loss at iteration 10: lm loss value: 2.75\n"
        "iteration 20 / 20 | elapsed time per iteration (ms): 120.0 | lm loss: 3.10\n"
        "validation loss at iteration 20 on validation set: lm loss value: 2.50\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as handle:
        handle.write(log)
        path = Path(handle.name)
    try:
        evaluations, training = parse_training_log(path)
    finally:
        path.unlink()
    # Rows carry (iteration, split, nll); split is "validation" only when
    # the line names the set ("on validation set"), else "unspecified".
    assert evaluations == [
        {"iteration": 10, "split": "unspecified", "nll": 2.75},
        {"iteration": 20, "split": "validation", "nll": 2.5},
    ]
    assert training[0]["iteration"] == 10
    assert training[0]["step_time_ms"] == pytest.approx(123.5)
    assert training[0]["training_nll"] == pytest.approx(3.25)


def test_parse_training_log_missing_file_is_empty():
    validation, training = parse_training_log(Path("/nonexistent/stdout.log"))
    assert validation == [] and training == []


def test_load_shape_metrics():
    # Uniform counts [4, 4]: entropy ln(2), CV 0 (hand-computed).
    entropy, cv = load_shape_metrics([4, 4])
    assert entropy == pytest.approx(math.log(2))
    assert cv == pytest.approx(0.0)
    # Skewed [6, 2]: mean 4, variance 4, std 2, CV 0.5.
    _, cv = load_shape_metrics([6, 2])
    assert cv == pytest.approx(0.5)
    assert load_shape_metrics(None) == (None, None)
    assert load_shape_metrics([]) == (None, None)
    assert load_shape_metrics([0, 0]) == (None, None)


def test_load_run_aggregates_rank_rows(tmp_path):
    run = _write_run(tmp_path, "r", rows=[
        _row(0, requested=[4, 2], admitted=[4, 2]),
        _row(1, requested=[3, 3], admitted=[3, 3]),
    ])
    cell, grouped = load_run(run)
    assert cell["feedback"] == "requested"
    assert grouped[(0, 1)]["requested"] == [4, 2]
    assert grouped[(1, 1)]["admitted"] == [3, 3]
    assert grouped[(0, 1)]["rank_rows"] == 1


def test_skipped_iterations_are_a_violation(tmp_path, capsys):
    rows = [_row(0, requested=[4, 2, 0, 2], admitted=[4, 2, 0, 2])]
    run = _write_run(tmp_path, "seed17_off_requested_global",
                     feedback="requested", rows=rows, validation_loss=2.5)
    _write_run(tmp_path, "seed17_off_admitted_global", feedback="admitted",
               rows=rows, validation_loss=2.5)
    with (run / "stdout.log").open("a", encoding="utf-8") as handle:
        handle.write("skipped iterations: 10\n")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sys, "argv", ["analyze.py", str(tmp_path)])
        rc = analyze_main()
    assert rc == 1
    summary = json.loads((tmp_path / "telemetry_checks.json").read_text(encoding="utf-8"))
    assert any("skipped optimizer iterations" in v.get("error", "")
               for v in summary["violations"])


def test_parse_skipped_iterations(tmp_path):
    from analyze import parse_skipped_iterations

    log = tmp_path / "stdout.log"
    log.write_text("skipped iterations: 3\nlater skipped iterations: 10\n",
                   encoding="utf-8")
    assert parse_skipped_iterations(log) == 10
    assert parse_skipped_iterations(tmp_path / "missing.log") == 0
