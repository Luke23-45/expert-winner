"""ReplayParams.validate full coverage, to_dict, arm normalization,
decay path, admitted-only arm, manifest error paths (P1 gaps).

Fixtures (make_scores, scores_dir) come from tests/replay/conftest.py.
Decay expectations come from the documented update
q+ = Pi_g((1-delta) q + eta*gamma*eps): with delta>0 the pressure
contracts toward zero each step, so a decaying run must still complete
and record the same manifest shape as a delta=0 run.
"""

from __future__ import annotations

import pytest

from moe_bench.data.errors import ReplayError
from moe_bench.replay import ReplayParams, load_replay_manifest, run_replay
from moe_bench.replay.replay import _validate_arms


@pytest.mark.parametrize("bad", [
    {"top_k": 0}, {"top_k": -1}, {"top_k": 2.5}, {"top_k": "2"},
    {"eta": 0.0}, {"eta": -0.1},
    {"gamma": 0.0}, {"gamma": -1.0},
    {"delta": 1.0}, {"delta": -0.1},
    {"capacity_factor": 0.0}, {"capacity_factor": -0.5},
])
def test_validate_rejects_each_bad_field(bad):
    params = ReplayParams(
        top_k=2, eta=0.5, gamma=1.0, delta=0.0, capacity_factor=0.5
    )
    import dataclasses

    with pytest.raises(ReplayError):
        dataclasses.replace(params, **bad).validate()


def test_validate_accepts_boundary_values():
    # delta just below 1 and just above 0 are valid; top_k=1 is valid.
    ReplayParams(top_k=1, eta=0.5, gamma=1.0, delta=0.999,
                 capacity_factor=0.5).validate()
    ReplayParams(top_k=2, eta=1e-9, gamma=1e-9, delta=0.0,
                 capacity_factor=1e-9).validate()


def test_to_dict_roundtrip():
    params = ReplayParams(top_k=2, eta=0.5, gamma=1.0, delta=0.1,
                          capacity_factor=0.5)
    d = params.to_dict()
    assert d == {"top_k": 2, "eta": 0.5, "gamma": 1.0, "delta": 0.1,
                 "capacity_factor": 0.5}
    assert ReplayParams(**d) == params


def test_validate_arms_normalizes_order():
    # Passing admitted first must reorder to the canonical (requested,
    # admitted) order, not preserve input order.
    assert _validate_arms(("admitted", "requested")) == ("requested", "admitted")
    assert _validate_arms(("requested",)) == ("requested",)
    assert _validate_arms(("admitted",)) == ("admitted",)


def test_validate_arms_rejects_empty():
    with pytest.raises(ReplayError, match="at least one arm"):
        _validate_arms(())


def test_decay_run_completes_with_same_manifest_shape(scores_dir, tmp_path):
    # delta=0.5 contracts pressure each step; the run must still complete,
    # write a manifest, and record both arms.
    out = tmp_path / "decay"
    params = ReplayParams(top_k=2, eta=0.5, gamma=1.0, delta=0.5,
                          capacity_factor=0.5)
    summary = run_replay(scores_dir, out, params)
    assert (out / "replay_manifest.json").is_file()
    manifest = load_replay_manifest(out)
    assert manifest["params"]["delta"] == 0.5
    assert manifest["arms"] == ["requested", "admitted"]
    # Summary carries both arms' per-arm records.
    assert set(summary["arms"].keys()) == {"requested", "admitted"}
    # Both arms' telemetry files exist.
    assert (out / "telemetry" / "requested.jsonl").is_file()
    assert (out / "telemetry" / "admitted.jsonl").is_file()


def test_single_admitted_only_arm(scores_dir, tmp_path):
    out = tmp_path / "admitted-only"
    params = ReplayParams(top_k=2, eta=0.5, gamma=1.0, delta=0.0,
                          capacity_factor=0.5)
    run_replay(scores_dir, out, params, arms=("admitted",))
    assert (out / "telemetry" / "admitted.jsonl").is_file()
    assert not (out / "telemetry" / "requested.jsonl").exists()


def test_load_replay_manifest_missing_dir_raises(tmp_path):
    with pytest.raises(ReplayError, match="no replay manifest"):
        load_replay_manifest(tmp_path / "never-ran")
