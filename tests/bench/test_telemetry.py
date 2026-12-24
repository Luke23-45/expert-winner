"""Telemetry schema: mass-balance invariants, writer, rank aggregation."""

from __future__ import annotations

import pytest

from moe_bench.bench.telemetry import (
    RoutingTelemetryWriter,
    aggregate_rank_rows,
    iter_telemetry,
    make_record,
    validate_record,
)
from moe_bench.data.errors import BenchError


def _valid_row(**overrides) -> dict:
    # 8 experts, top_k 2, batch_tokens 8 -> sum(R) must be 16.
    row = make_record(
        run_id="cell",
        seed=17,
        arm="M3",
        step=0,
        layer_id=3,
        scope="global",
        controller_input="requested",
        batch_tokens=8, capacity_rows=[8],
        top_k=2,
        requested=[2, 2, 2, 2, 2, 2, 2, 2],
        admitted=[1, 1, 1, 1, 1, 1, 1, 1],
        capacity=[1, 1, 1, 1, 1, 1, 1, 1],
        bias_before=[0.0] * 8,
        bias_after=[0.1, -0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    )
    row.update(overrides)
    return row


def test_record_mass_balance_holds():
    row = _valid_row()
    validate_record(row, experts=8, top_k=2)
    assert row["dropped_total"] == 8
    assert row["clipped_experts"] == 8


def test_record_rejects_conservation_violation():
    row = _valid_row(requested_counts=[3, 2, 2, 2, 2, 2, 2, 2])  # sums to 17, not 16
    with pytest.raises(BenchError, match="conservation"):
        validate_record(row, experts=8, top_k=2)


def test_record_rejects_admitted_above_requested_or_capacity():
    # Isolate "exceed requested": admitted must exceed requested somewhere
    # while staying within capacity everywhere, otherwise the capacity
    # check fires first (the fixture capacity is [1]*8, below requested).
    row = _valid_row(
        capacity_counts=[4] * 8, admitted_counts=[3, 1, 1, 1, 1, 1, 1, 1]
    )
    with pytest.raises(BenchError, match="exceed requested"):
        validate_record(row, experts=8, top_k=2)
    row = _valid_row(capacity_counts=[0, 1, 1, 1, 1, 1, 1, 1])
    with pytest.raises(BenchError, match="exceed capacity"):
        validate_record(row, experts=8, top_k=2)


def test_record_rejects_rejected_vector_mismatch():
    row = _valid_row(rejected_counts=[0] * 8)
    with pytest.raises(BenchError, match="R - A"):
        validate_record(row, experts=8, top_k=2)


def test_record_rejects_flag_disagreement():
    row = _valid_row(all_experts_saturated=False)
    with pytest.raises(BenchError, match="all_experts_saturated"):
        validate_record(row, experts=8, top_k=2)
    row = _valid_row(dropped_total=0)
    with pytest.raises(BenchError, match="dropped_total"):
        validate_record(row, experts=8, top_k=2)


def test_writer_roundtrip_and_enforcement(tmp_path):
    path = tmp_path / "telemetry" / "rank_0.jsonl"
    # The writer opens its .tmp sibling immediately and does not create
    # parent dirs; production creates the telemetry dir first (adapter
    # mkdirs before constructing the writer), so the test does the same.
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = RoutingTelemetryWriter(path, experts=8, top_k=2, flush_every_rows=2)
    for step in range(5):
        writer.write(_valid_row(step=step))
    writer.finish()
    rows = list(iter_telemetry(path))
    assert [row["step"] for row in rows] == list(range(5))
    assert writer.rows_written == 5

    bad_writer = RoutingTelemetryWriter(tmp_path / "bad.jsonl", experts=8, top_k=2)
    with pytest.raises(BenchError):
        bad_writer.write(_valid_row(dropped_total=0))


def test_aggregate_rank_rows_sums_counts(tmp_path):
    rows_for = lambda rank: [
        _valid_row(step=0, layer_id=3),
        _valid_row(step=1, layer_id=3),
    ]
    global_rows = list(
        aggregate_rank_rows({0: rows_for(0), 1: rows_for(1)}, experts=8)
    )
    assert len(global_rows) == 2
    assert global_rows[0]["requested_counts_global"] == [4] * 8
    assert global_rows[0]["admitted_counts_global"] == [2] * 8
    assert [row["step"] for row in global_rows] == [0, 1]


def test_aggregate_rejects_inconsistent_rank_sets():
    rows0 = [_valid_row(step=0), _valid_row(step=1)]
    rows1 = [_valid_row(step=0)]  # rank 1 never reports step 1
    with pytest.raises(BenchError, match="rank sets differ"):
        list(aggregate_rank_rows({0: rows0, 1: rows1}, experts=8))


def test_aggregate_rejects_non_global_scope():
    rows = [_valid_row(scope="local")]
    with pytest.raises(BenchError, match="global-scope"):
        list(aggregate_rank_rows({0: rows, 1: [_valid_row(step=0)]}, experts=8))


def test_admitted_arm_row_carries_no_requested_vector():
    # K*T = 16, sum(A) = 8 -> dropped = 8 (exact via conservation).
    row = make_record(
        run_id="cell",
        seed=17,
        arm="M2",
        step=0,
        layer_id=3,
        scope="global",
        controller_input="admitted",
        batch_tokens=8, capacity_rows=[8],
        top_k=2,
        requested=None,
        admitted=[1, 1, 1, 1, 1, 1, 1, 1],
        capacity=[1, 1, 1, 1, 1, 1, 1, 1],
        bias_before=[0.0] * 8,
        bias_after=[0.0] * 8,
    )
    validate_record(row, experts=8, top_k=2)
    assert row["requested_counts"] is None
    assert row["rejected_counts"] is None
    assert row["dropped_total"] == 8
    assert row["clipped_experts"] == 8  # at-capacity proxy


def test_no_drop_row_enforces_the_h4_identity():
    requested = [2, 2, 2, 2, 2, 2, 2, 2]
    admitted = [2, 2, 2, 2, 2, 2, 2, 2]
    row = make_record(
        run_id="cell",
        seed=17,
        arm="M3",
        step=0,
        layer_id=0,
        scope="global",
        controller_input="requested",
        batch_tokens=8, capacity_rows=[8],
        top_k=2,
        requested=requested,
        admitted=admitted,
        capacity=None,
        bias_before=[0.0] * 8,
        bias_after=[0.0] * 8,
    )
    validate_record(row, experts=8, top_k=2)
    assert row["capacity_counts"] is None
    assert row["dropped_total"] == 0

    # Any divergence between requested and admitted under null capacity is a
    # schema violation (the H4 negative control enforced at write time).
    # The divergent row must violate ONLY the identity: same admitted mass
    # (16) so conservation still holds and the identity check is the one
    # that fires.
    broken = dict(row)
    broken["admitted_counts"] = [3, 2, 2, 2, 2, 2, 2, 1]
    with pytest.raises(BenchError, match="no-drop identity"):
        validate_record(broken, experts=8, top_k=2)

    # And a no-drop row can never claim drops or saturation.
    dropping = dict(row)
    dropping["dropped_total"] = 4
    with pytest.raises(BenchError, match="dropped_total == 0"):
        validate_record(dropping, experts=8, top_k=2)


def test_aggregate_handles_null_requested_and_capacity():
    def rank_rows(rank: int):
        return [_valid_row(step=0, layer_id=1)]

    admitted_only = [
        make_record(
            run_id="cell",
            seed=17,
            arm="M2",
            step=0,
            layer_id=1,
            scope="global",
            controller_input="admitted",
            batch_tokens=8, capacity_rows=[8],
            top_k=2,
            requested=None,
            admitted=[1, 1, 1, 1, 1, 1, 1, 1],
            capacity=[1, 1, 1, 1, 1, 1, 1, 1],
            bias_before=[0.0] * 8,
            bias_after=[0.0] * 8,
        )
    ]
    global_rows = list(
        aggregate_rank_rows({0: admitted_only, 1: admitted_only}, experts=8)
    )
    assert global_rows[0]["requested_counts_global"] is None
    assert global_rows[0]["admitted_counts_global"] == [2] * 8
    assert global_rows[0]["capacity_counts_global"] == [2] * 8


def test_no_drop_row_enforces_conservation_even_with_matching_counts():
    # R == A and dropped_total == 0, but the offered mass does not equal
    # K*batch_tokens: the conservation law must still reject this row.
    forged = make_record(
        run_id="cell",
        seed=17,
        arm="M3",
        step=0,
        layer_id=0,
        scope="global",
        controller_input="requested",
        batch_tokens=8, capacity_rows=[8],
        top_k=2,
        requested=[2, 2, 2, 2, 2, 2, 2, 2],
        admitted=[2, 2, 2, 2, 2, 2, 2, 2],
        capacity=None,
        bias_before=[0.0] * 8,
        bias_after=[0.0] * 8,
    )
    validate_record(forged, experts=8, top_k=2)  # well-formed: 16 == 16

    undercounted_kwargs = dict(
        run_id="cell",
        seed=17,
        arm="M3",
        step=0,
        layer_id=0,
        scope="global",
        controller_input="requested",
        batch_tokens=8, capacity_rows=[8],
        top_k=2,
        requested=[1, 1, 1, 1, 1, 1, 1, 1],
        admitted=[1, 1, 1, 1, 1, 1, 1, 1],
        capacity=None,
        bias_before=[0.0] * 8,
        bias_after=[0.0] * 8,
    )
    # sum(R) == 8 but K*batch_tokens == 16: the identity R == A holds while
    # conservation is violated. The writer path (make_record) refuses it at
    # construction time through its internal validation.
    with pytest.raises(BenchError, match="no-drop rows"):
        make_record(**undercounted_kwargs)


def test_schema_v3_capacity_rows_and_legacy_backward_compatibility(tmp_path):
    row_v3 = make_record(
        run_id="cell",
        seed=17,
        arm="M4",
        step=0,
        layer_id=0,
        scope="global",
        controller_input="score_margin",
        batch_tokens=8, capacity_rows=[8],
        top_k=2,
        requested=[2] * 8,
        admitted=[2] * 8,
        capacity=None,
        bias_before=[0.0] * 8,
        bias_after=[0.0] * 8,
        controller_metrics={"controller": "kimi_qb", "optimizer_update_applied": True},
    )
    assert row_v3["schema_version"] == 3
    assert row_v3["capacity_rows"] == [8]
    validate_record(row_v3, experts=8, top_k=2)

    missing_basis = dict(row_v3)
    del missing_basis["capacity_rows"]
    with pytest.raises(BenchError, match="requires capacity_rows"):
        validate_record(missing_basis, experts=8, top_k=2)

    missing_metrics = dict(row_v3)
    del missing_metrics["controller_metrics"]
    with pytest.raises(BenchError, match="requires controller_metrics"):
        validate_record(missing_metrics, experts=8, top_k=2)

    bool_sv = dict(row_v3, schema_version=True)
    with pytest.raises(BenchError, match="schema version"):
        validate_record(bool_sv, experts=8, top_k=2)

    # Legacy schema v1/v2 rows without capacity_rows must still be
    # readable at the schema layer (analysis fail-closes them for
    # confirmatory plans; see test_final_rereview_fixes).
    row_v1 = dict(row_v3)
    row_v1["schema_version"] = 1
    del row_v1["controller_metrics"]
    del row_v1["capacity_rows"]
    validate_record(row_v1, experts=8, top_k=2)
    row_v2 = dict(row_v3, schema_version=2)
    del row_v2["capacity_rows"]
    validate_record(row_v2, experts=8, top_k=2)

    import json

    v1_path = tmp_path / "v1.jsonl"
    v1_path.write_text(json.dumps(row_v1) + "\n", encoding="utf-8")
    assert len(list(iter_telemetry(v1_path))) == 1

    bad_bool_path = tmp_path / "bad_bool.jsonl"
    bad_bool_path.write_text(json.dumps(bool_sv) + "\n", encoding="utf-8")
    with pytest.raises(BenchError, match="schema version"):
        list(iter_telemetry(bad_bool_path))
