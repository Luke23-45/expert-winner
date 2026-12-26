"""D8 pairing hashes and analysis-side parity gate."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from moe_bench.bench.pairing import (
    check_pairing_parity,
    hash_first_batch,
    hash_initial_weights,
    pairing_record,
)
from moe_bench.data.errors import BenchError


def test_first_batch_hash_deterministic_across_containers_and_order():
    logits = torch.tensor([[0.5, -1.0], [2.0, 0.0]], dtype=torch.float32)
    mask = torch.tensor([False, True])
    first = hash_first_batch({"router_logits": logits, "padding_mask": mask})
    # Dict order, numpy vs torch, and sequence vs tensor must not matter.
    second = hash_first_batch(
        {
            "padding_mask": [False, True],
            "router_logits": logits.numpy(),
        }
    )
    assert first == second
    assert len(first) == 64


def test_first_batch_hash_sensitive_to_values_shape_dtype_and_mask():
    base = {"router_logits": torch.zeros(2, 4), "padding_mask": [False, False]}
    digest = hash_first_batch(base)
    changed_value = {
        "router_logits": torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0] * 4]),
        "padding_mask": [False, False],
    }
    changed_shape = {
        "router_logits": torch.zeros(4, 2),
        "padding_mask": [False, False],
    }
    changed_dtype = {
        "router_logits": torch.zeros(2, 4, dtype=torch.float64),
        "padding_mask": [False, False],
    }
    changed_mask = {"router_logits": torch.zeros(2, 4), "padding_mask": [True, False]}
    for variant in (changed_value, changed_shape, changed_dtype, changed_mask):
        assert hash_first_batch(variant) != digest


def test_hash_framing_prevents_entry_boundary_forgery():
    # Without length framing these could concatenate to the same bytes.
    left = hash_initial_weights({"ab": b"c", "d": b"e"})
    right = hash_initial_weights({"a": b"bc", "d": b"e"})
    assert left != right
    with pytest.raises(BenchError, match="at least one"):
        hash_initial_weights({})
    with pytest.raises(BenchError, match="rectangular"):
        hash_first_batch({"x": [[1, 2], [3]]})


def test_initial_weight_checksum_order_independent_but_name_sensitive():
    weights = {"layer.weight": torch.ones(2, 2), "layer.bias": torch.zeros(2)}
    reordered = {"layer.bias": torch.zeros(2), "layer.weight": torch.ones(2, 2)}
    assert hash_initial_weights(weights) == hash_initial_weights(reordered)
    renamed = {"other.weight": torch.ones(2, 2), "layer.bias": torch.zeros(2)}
    assert hash_initial_weights(weights) != hash_initial_weights(renamed)
    # Non-contiguous views hash by logical content.
    wide = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    assert hash_initial_weights({"w": wide[:, ::2]}) == hash_initial_weights(
        {"w": wide[:, ::2].contiguous()}
    )
    assert hash_initial_weights({"w": np.ones((2,), dtype=np.float32)}) == (
        hash_initial_weights({"w": torch.ones(2)})
    )
    # Contiguous views into a shared flat buffer hash only their slice.
    flat = torch.arange(1000, dtype=torch.float32)
    assert hash_initial_weights({"w": flat[100:200]}) == hash_initial_weights(
        {"w": flat[100:200].clone()}
    )
    # bf16 has no NumPy dtype; it hashes through a uint8 view.
    bf16 = torch.ones(4, dtype=torch.bfloat16)
    assert hash_initial_weights({"w": bf16}) == hash_initial_weights(
        {"w": bf16.clone()}
    )
    assert hash_initial_weights({"w": bf16}) != hash_initial_weights(
        {"w": torch.zeros(4, dtype=torch.bfloat16)}
    )


def _record(run_id, arm, capacity, *, seed=17, rank=0, batch="a" * 64, weights="b" * 64):
    return {
        **pairing_record(
            run_id=run_id,
            seed=seed,
            rank=rank,
            first_batch_hash=batch,
            initial_weight_checksum=weights,
        ),
        "arm_id": arm,
        "capacity_name": capacity,
    }


def test_parity_passes_across_arms_and_capacities_within_seed():
    records = [
        _record("c1", "M0", "disabled"),
        _record("c2", "M1", "stress_075"),
        _record("c3", "M3", "stress_075"),
        # Different seed and rank may legitimately differ.
        _record("c4", "M3", "stress_075", seed=23, batch="c" * 64, weights="d" * 64),
        _record("c5", "M3", "stress_075", rank=1, batch="e" * 64),
    ]
    summary = check_pairing_parity(records)
    assert summary["status"] == "parity_verified"
    assert summary["per_seed_rank"]["17"]["0"]["first_batch_hash"] == "a" * 64


def test_parity_raises_on_first_batch_or_weight_mismatch():
    with pytest.raises(BenchError, match="pairing parity violated.*first_batch_hash"):
        check_pairing_parity(
            [_record("c1", "M0", "disabled"), _record("c2", "M3", "disabled", batch="f" * 64)]
        )
    with pytest.raises(
        BenchError, match="pairing parity violated.*initial_weight_checksum"
    ):
        check_pairing_parity(
            [
                _record("c1", "M2", "stress_075"),
                _record("c2", "M3", "stress_075", weights="f" * 64),
            ]
        )


def test_parity_rejects_malformed_or_unannotated_records():
    with pytest.raises(BenchError, match="at least one"):
        check_pairing_parity([])
    unannotated = pairing_record(
        run_id="c1",
        seed=17,
        rank=0,
        first_batch_hash="a" * 64,
        initial_weight_checksum="b" * 64,
    )
    with pytest.raises(BenchError, match="arm_id"):
        check_pairing_parity([unannotated])
    with pytest.raises(BenchError, match="sha256"):
        pairing_record(
            run_id="c1",
            seed=17,
            rank=0,
            first_batch_hash="not-a-hash",
            initial_weight_checksum="b" * 64,
        )
    with pytest.raises(BenchError, match="duplicate pairing record"):
        check_pairing_parity(
            [_record("c1", "M0", "disabled"), _record("c1", "M0", "disabled", batch="f" * 64)]
        )


def test_sequence_canonicalization_is_injective():
    # Mixed-depth nesting must not flatten-collide with rectangular data.
    for bad in ([1, [2]], [[1, 2], 3], [[1], []], [1, [2, 3]]):
        with pytest.raises(BenchError, match="rectangular"):
            hash_first_batch({"x": bad})
    # Distinct rectangular shapes/values hash distinctly.
    digests = {
        hash_first_batch({"x": value})
        for value in ([1, 2], [[1, 2]], [[1], [2]], [[2], [1]], [2, 1])
    }
    assert len(digests) == 5


def test_pairing_record_write_once(tmp_path):
    from moe_bench.bench.pairing import write_pairing_record

    record = pairing_record(
        run_id="c1", seed=17, rank=0,
        first_batch_hash="a" * 64, initial_weight_checksum="b" * 64,
    )
    path = tmp_path / "telemetry" / "pairing_rank00000.json"
    assert write_pairing_record(path, record) is True
    # Identical record on resume: accepted, not rewritten.
    assert write_pairing_record(path, dict(record)) is False
    # Differing record: refused, original preserved.
    differing = {**record, "first_batch_hash": "f" * 64}
    with pytest.raises(BenchError, match="write-once"):
        write_pairing_record(path, differing)
    import json

    assert json.loads(path.read_text(encoding="utf-8")) == record
    # Corrupt existing record: refused, not overwritten.
    path.write_text("not json", encoding="utf-8")
    with pytest.raises(BenchError, match="refusing to overwrite"):
        write_pairing_record(path, record)


def test_parity_partial_when_expected_set_incomplete():
    expected = [
        {"arm_id": arm, "capacity_name": cap, "seed": 17}
        for arm in ("M0", "M3")
        for cap in ("disabled", "stress_075")
    ]
    full = [
        _record(f"c-{arm}-{cap}", arm, cap)
        for arm in ("M0", "M3")
        for cap in ("disabled", "stress_075")
    ]
    verified = check_pairing_parity(full, expected_cells=expected)
    assert verified["status"] == "parity_verified"
    assert verified["expected_cells"] == verified["observed_cells"] == 4
    assert "first training microbatch" in verified["scope"]

    partial = check_pairing_parity(full[:3], expected_cells=expected)
    assert partial["status"] == "parity_partial"
    assert partial["observed_cells"] == 3
    assert len(partial["missing_cells"]) == 1

    # Rank-set mismatch across cells is partial, never verified.
    ranked = full + [_record("c-extra-rank", "M0", "disabled", rank=1)]
    mismatch = check_pairing_parity(ranked, expected_cells=expected)
    assert mismatch["status"] == "parity_partial"
    assert mismatch["rank_mismatch_cells"]

    # Records outside the expected plan set are refused.
    with pytest.raises(BenchError, match="outside the plan"):
        check_pairing_parity(
            full + [_record("c9", "M1", "disabled")], expected_cells=expected
        )
