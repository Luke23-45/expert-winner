"""Locked repo plan.json: design source of truth, never silently changes.

plan.json is input design only. It never stores ``complete``; gate
outcome is evidence/output, so gated arms sit in the locked design
with pending evidence, derived completeness is False, and the
launcher refuses their confirmatory cells until evidence passes.
"""

import json
from collections import Counter
from pathlib import Path

import pytest

from moe_bench.bench.launch_builder import LaunchConfig, build_run_command
from moe_bench.bench.protocol import load_plan
from moe_bench.data.errors import BenchError

PLAN_PATH = Path(__file__).resolve().parents[2] / "plan.json"


def test_locked_plan_design():
    raw = json.loads(PLAN_PATH.read_text())
    assert "complete" not in raw
    plan = load_plan(PLAN_PATH)
    assert plan["plan_kind"] == "confirmatory"
    assert plan["cell_count"] == 120
    assert plan["complete"] is False  # derived: gates pending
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
        allow_incomplete_plan=True,
    )


def test_gated_confirmatory_launch_refused(tmp_path):
    plan = load_plan(PLAN_PATH)
    cell = next(
        c for c in plan["cells"]
        if c["arm_id"] == "M1" and c["capacity_name"] == "disabled"
    )
    with pytest.raises(BenchError, match="method-admission gate"):
        build_run_command(plan, cell["cell_id"], _config(tmp_path))


def test_ungated_non_stress_launch_builds(tmp_path):
    plan = load_plan(PLAN_PATH)
    cell = next(
        c for c in plan["cells"]
        if c["arm_id"] == "M2" and c["capacity_name"] == "disabled"
        and c["seed"] == 17
    )
    command = build_run_command(plan, cell["cell_id"], _config(tmp_path))
    assert command["cell_id"] == cell["cell_id"]
    assert command["env"]["MOE_BENCH_SEED"] == "17"
