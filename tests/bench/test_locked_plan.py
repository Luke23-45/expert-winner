"""Locked repo plan.json: design source of truth, never silently changes.

plan.json is input design only. It never stores ``complete``.
Gated arms sit in the locked design with pending evidence; pending
evidence blocks neither derived completeness nor launching.
"""

import json
from collections import Counter
from pathlib import Path

import pytest

from moe_bench.bench.launch_builder import LaunchConfig
from moe_bench.bench.protocol import load_plan
from moe_bench.bench.sweep import run_sweep

PLAN_PATH = Path(__file__).resolve().parents[2] / "plan.json"


def test_locked_plan_design():
    raw = json.loads(PLAN_PATH.read_text())
    assert "complete" not in raw
    plan = load_plan(PLAN_PATH)
    assert plan["plan_kind"] == "confirmatory"
    assert plan["cell_count"] == 120
    assert plan["complete"] is True  # derived; pending gates do not block
    protocol = plan["protocol"]
    assert protocol["arm_ids"] == ["M0", "M1", "M2", "M3", "M4", "M6"]
    assert protocol["seeds"] == [17, 23, 42, 101, 202]
    assert protocol["token_budget"] == 13107200
    assert protocol["seed_provenance"] == "power-calculated"
    assert protocol["data_manifest_sha256"] == (
        "b29740f8ed9bd4fc4efd15c0643506de74dd67096b5f770d207ba5f4102b3775"
    )
    cells = plan["cells"]
    assert Counter(c["arm_id"] for c in cells) == {
        arm: 20 for arm in protocol["arm_ids"]
    }
    assert Counter(c["capacity_name"] for c in cells) == {
        "disabled": 30,
        "slack_125": 30,
        "nominal_100": 30,
        "stress_075": 30,
    }
    primary = [c for c in cells if c["is_primary_cell"]]
    assert len(primary) == 10
    assert {c["arm_id"] for c in primary} == {"M2", "M3"}
    assert {c["capacity_name"] for c in primary} == {"stress_075"}
    for arm in ("M1", "M4", "M6"):
        evidence = protocol["arm_params"][arm]["gate_evidence"]
        assert evidence["status"] == "pending"


def _config(tmp_path):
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


@pytest.mark.parametrize("arm", ["M2", "M1", "M4", "M6"])
def test_final_seed17_dry_run_builds_four_cells(tmp_path, arm):
    result = run_sweep(
        PLAN_PATH,
        tmp_path / "runs" / f"wave1-{arm}-seed17",
        _config(tmp_path),
        arms=arm,
        seeds="17",
        expected_cells=4,
        timeout_s=21600,
        dry_run=True,
    )
    assert result["dry_run"] is True
    commands = result["commands"]
    assert len(commands) == 4
    assert {c["cell"]["arm_id"] for c in commands} == {arm}
    assert {c["cell"]["seed"] for c in commands} == {17}
    assert {c["cell"]["capacity_name"] for c in commands} == {
        "disabled", "slack_125", "nominal_100", "stress_075",
    }
