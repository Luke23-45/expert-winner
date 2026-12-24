"""validate_record shape validation, make_record edges, iter_telemetry
error path (P1 gaps, Phase 1 audit).

Valid rows are built with make_record (which self-validates), then mutated
for the negative cases, so the expected violations come from the documented
schema, not from copied output.
"""

from __future__ import annotations

import pytest

from moe_bench.bench.telemetry import (
    RoutingTelemetryWriter,
    iter_telemetry,
    make_record,
    validate_record,
)
from moe_bench.data.errors import BenchError, ManifestError


def _valid_row(**overrides):
    row = make_record(
        run_id="r1", seed=17, arm="requested", step=0, layer_id=0,
        scope="global", controller_input="requested",
        batch_tokens=4, capacity_rows=[4], top_k=2,
        requested=[4, 2, 0, 2], admitted=[4, 2, 0, 2],
        capacity=[4, 4, 4, 4], bias_before=[0.0] * 4, bias_after=[0.0] * 4,
    )
    row.update(overrides)
    return row


def test_validate_rejects_wrong_requested_length():
    row = _valid_row(requested_counts=[4, 2, 0])
    with pytest.raises(BenchError, match="must have 4 entries"):
        validate_record(row, experts=4, top_k=2)


def test_validate_rejects_wrong_admitted_length():
    row = _valid_row(admitted_counts=[4, 2])
    with pytest.raises(BenchError, match="must have 4 entries"):
        validate_record(row, experts=4, top_k=2)


def test_validate_rejects_wrong_bias_length():
    row = _valid_row(bias_before=[0.0, 0.0])
    with pytest.raises(BenchError, match="must have 4 entries"):
        validate_record(row, experts=4, top_k=2)


def test_validate_rejects_negative_counts():
    row = _valid_row(admitted_counts=[4, -1, 0, 2])
    with pytest.raises(BenchError, match="nonnegative"):
        validate_record(row, experts=4, top_k=2)


def test_validate_rejects_top_k_mismatch():
    row = _valid_row()
    with pytest.raises(BenchError, match="geometry disagrees"):
        validate_record(row, experts=4, top_k=1)


def test_validate_rejects_unknown_controller_input():
    row = _valid_row(controller_input="mystery")
    with pytest.raises(BenchError, match="unknown controller_input"):
        validate_record(row, experts=4, top_k=2)


def test_validate_rejects_missing_field():
    row = _valid_row()
    del row["seed"]
    with pytest.raises(BenchError, match="missing 'seed'"):
        validate_record(row, experts=4, top_k=2)


def test_make_record_zero_batch_tokens():
    # K*batch = 0 and all counts zero: dropped_total must be 0 and the row
    # must validate (degenerate but schema-consistent).
    row = make_record(
        run_id="r0", seed=17, arm="requested", step=0, layer_id=0,
        scope="global", controller_input="requested",
        batch_tokens=0, capacity_rows=[0], top_k=2,
        requested=[0, 0], admitted=[0, 0], capacity=[0, 0],
        bias_before=[0.0, 0.0], bias_after=[0.0, 0.0],
    )
    assert row["dropped_total"] == 0
    validate_record(row, experts=2, top_k=2)


def test_make_record_single_expert():
    row = make_record(
        run_id="r1", seed=17, arm="requested", step=0, layer_id=0,
        scope="global", controller_input="requested",
        batch_tokens=4, capacity_rows=[4], top_k=1,
        requested=[4], admitted=[4], capacity=[4],
        bias_before=[0.0], bias_after=[0.0],
    )
    assert row["experts"] == 1
    assert row["dropped_total"] == 0


def test_make_record_top_k_zero():
    # top_k=0 is invalid run geometry, not a trivially-conserving row.
    with pytest.raises(BenchError, match="positive integers"):
        make_record(
            run_id="r0", seed=17, arm="requested", step=0, layer_id=0,
            scope="global", controller_input="requested",
            batch_tokens=4, capacity_rows=[4], top_k=0,
            requested=[0, 0], admitted=[0, 0], capacity=[5, 5],
            bias_before=[0.0, 0.0], bias_after=[0.0, 0.0],
        )


def test_make_record_rejects_bias_length_mismatch():
    with pytest.raises(BenchError, match="one entry per expert"):
        make_record(
            run_id="r1", seed=17, arm="requested", step=0, layer_id=0,
            scope="global", controller_input="requested",
            batch_tokens=4, capacity_rows=[4], top_k=2,
            requested=[4, 2, 0, 2], admitted=[4, 2, 0, 2],
            capacity=[4, 4, 4, 4], bias_before=[0.0, 0.0],
            bias_after=[0.0] * 4,
        )


def test_iter_telemetry_missing_file_raises(tmp_path):
    with pytest.raises(ManifestError, match="cannot read JSONL"):
        list(iter_telemetry(tmp_path / "nope.jsonl"))


def test_writer_flush_cadence_counts_rows(tmp_path):
    writer = RoutingTelemetryWriter(
        tmp_path / "rank0.jsonl", experts=4, top_k=2, flush_every_rows=2
    )
    for step in range(3):
        writer.write(_valid_row(step=step))
    assert writer.rows_written == 3
    writer.finish()
    rows = list(iter_telemetry(tmp_path / "rank0.jsonl"))
    assert len(rows) == 3
    assert [r["step"] for r in rows] == [0, 1, 2]
