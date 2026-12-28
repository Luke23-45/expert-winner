"""Versioned output roots: resume identical, fork anything else.

A unit folder is an execution identity.  Identical manifest resumes;
different/corrupt/missing manifest or a completed unit forks the next
deterministic version (UNIT, UNIT-v2, UNIT-v3) and preserves the old
folder untouched, with lineage recorded in the new manifest.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

from moe_bench.bench import sweep as sweep_module
from moe_bench.bench.launcher import STATE_FAILED, STATE_SUCCEEDED
from moe_bench.bench.sweep import _claim_version_dir, run_sweep

PLAN_PATH = Path(__file__).resolve().parents[2] / "plan.json"
NOTEBOOK = (
    Path.home()
    / "workspace/your_files/expert-winner-colab/expert-winner-sweep.ipynb"
)


def _config(tmp_path):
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


def _fake_launch_factory(calls, *, fail_on_call=None):
    def fake_launch(argv, run_dir, *, env_extra=None, timeout_s=None, progress=None):
        calls.append(Path(run_dir))
        logs = Path(run_dir) / "logs"
        logs.mkdir(exist_ok=True)
        (logs / "stdout.log").write_text(
            "validation loss at iteration 100 | lm loss value: 7.75E+00 |\n",
            encoding="utf-8",
        )
        (logs / "stderr.log").write_text("", encoding="utf-8")
        if progress is not None:
            progress.close()
        if fail_on_call is not None and len(calls) == fail_on_call:
            return {
                "state": STATE_FAILED,
                "exit_code": 1,
                "failure": "process exited with code 1",
            }
        return {"state": STATE_SUCCEEDED, "exit_code": 0, "failure": None}

    return fake_launch


def _run(tmp_path, monkeypatch, calls, *, arms="M2", fail_on_call=None, stream=None):
    _patch_preflight(monkeypatch)
    monkeypatch.setattr(
        sweep_module,
        "launch",
        _fake_launch_factory(calls, fail_on_call=fail_on_call),
    )
    return run_sweep(
        PLAN_PATH,
        tmp_path / "runs" / "wave1-M2-seed17",
        _config(tmp_path),
        arms=arms,
        seeds="17",
        expected_cells=4,
        timeout_s=21600,
        progress_stream=stream if stream is not None else io.StringIO(),
    )


def _manifest(path: Path) -> dict:
    return json.loads((path / "sweep_manifest.json").read_text(encoding="utf-8"))


def test_fresh_v1_lineage_and_out_root(tmp_path, monkeypatch):
    calls = []
    stream = io.StringIO()
    result = _run(tmp_path, monkeypatch, calls, stream=stream)
    unit_dir = tmp_path / "runs" / "wave1-M2-seed17"
    assert result["version"] == 1 and result["forked"] is False
    assert result["out_root"] == str(unit_dir)
    assert f"OUT_ROOT={unit_dir}" in stream.getvalue()
    lineage = _manifest(unit_dir)["lineage"]
    assert lineage["unit"] == "wave1-M2-seed17"
    assert lineage["version"] == 1
    assert lineage["parent_version"] is None
    assert lineage["fork_reason"] == "initial"
    assert lineage["changed_fields"] == []
    assert lineage["new_source_sha256"]
    assert lineage["created_at_utc"]


def test_resume_identical_incomplete_skips_succeeded(tmp_path, monkeypatch):
    calls = []
    first = _run(tmp_path, monkeypatch, calls, fail_on_call=2)
    assert [r["status"] for r in first["results"]] == [
        STATE_SUCCEEDED,
        STATE_FAILED,
    ]
    calls.clear()
    stream = io.StringIO()
    second = _run(tmp_path, monkeypatch, calls, stream=stream)
    assert second["version"] == 1 and second["forked"] is False
    assert not (tmp_path / "runs" / "wave1-M2-seed17-v2").exists()
    assert [r["status"] for r in second["results"]] == [
        "SKIPPED_SUCCEEDED",
        STATE_SUCCEEDED,
        STATE_SUCCEEDED,
        STATE_SUCCEEDED,
    ]
    assert len(calls) == 3  # succeeded cell not relaunched
    assert "SKIPPED_SUCCEEDED" in stream.getvalue()


def test_fork_on_source_change_preserves_old(tmp_path, monkeypatch):
    calls = []
    _run(tmp_path, monkeypatch, calls, fail_on_call=1)
    unit_dir = tmp_path / "runs" / "wave1-M2-seed17"
    old_manifest_bytes = (unit_dir / "sweep_manifest.json").read_bytes()
    old_source = _manifest(unit_dir)["source_sha256"]

    monkeypatch.setattr(
        sweep_module, "_source_fingerprint", lambda: "f" * 64
    )
    # Runtime-unchanged assert compares against the new manifest, so
    # the forked run is internally consistent.
    stream = io.StringIO()
    result = _run(tmp_path, monkeypatch, calls, stream=stream)
    v2 = tmp_path / "runs" / "wave1-M2-seed17-v2"
    assert result["version"] == 2 and result["forked"] is True
    assert result["parent_version"] == 1
    assert "source_sha256" in result["changed_fields"]
    assert result["out_root"] == str(v2)
    assert (unit_dir / "sweep_manifest.json").read_bytes() == old_manifest_bytes
    lineage = _manifest(v2)["lineage"]
    assert lineage["parent_version"] == 1
    assert lineage["parent_out_root"] == str(unit_dir)
    assert "source_sha256" in lineage["changed_fields"]
    assert lineage["old_source_sha256"] == old_source
    assert lineage["new_source_sha256"] == "f" * 64
    assert "old_project_git_head" in lineage
    assert "new_project_git_head" in lineage
    assert f"forked {unit_dir} -> {v2}" in stream.getvalue()


def test_fork_on_corrupt_manifest(tmp_path, monkeypatch):
    unit_dir = tmp_path / "runs" / "wave1-M2-seed17"
    unit_dir.mkdir(parents=True)
    (unit_dir / "sweep_manifest.json").write_text("{not json", encoding="utf-8")
    (unit_dir / "evidence.txt").write_text("keep me", encoding="utf-8")
    calls = []
    stream = io.StringIO()
    result = _run(tmp_path, monkeypatch, calls, stream=stream)
    assert result["version"] == 2 and result["forked"] is True
    assert "corrupt" in result["fork_reason"]
    assert (unit_dir / "evidence.txt").read_text() == "keep me"
    assert "WARNING" in stream.getvalue()
    lineage = _manifest(tmp_path / "runs" / "wave1-M2-seed17-v2")["lineage"]
    assert lineage["changed_fields"] == ["sweep_manifest.json"]
    assert lineage["old_source_sha256"] is None


def test_fork_on_missing_manifest(tmp_path, monkeypatch):
    unit_dir = tmp_path / "runs" / "wave1-M2-seed17"
    unit_dir.mkdir(parents=True)
    (unit_dir / "partial.log").write_text("partial", encoding="utf-8")
    calls = []
    result = _run(tmp_path, monkeypatch, calls)
    assert result["version"] == 2 and result["forked"] is True
    assert "missing sweep_manifest.json" in result["fork_reason"]
    assert (unit_dir / "partial.log").exists()


def test_v3_sequencing(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    (runs / "wave1-M2-seed17").mkdir(parents=True)
    (runs / "wave1-M2-seed17" / "sweep_manifest.json").write_text(
        "{bad", encoding="utf-8"
    )
    (runs / "wave1-M2-seed17-v2").mkdir(parents=True)
    (runs / "wave1-M2-seed17-v2" / "sweep_manifest.json").write_text(
        "{}", encoding="utf-8"
    )
    calls = []
    result = _run(tmp_path, monkeypatch, calls)
    assert result["version"] == 3 and result["parent_version"] == 2
    assert (runs / "wave1-M2-seed17-v3" / "sweep_manifest.json").is_file()


def test_completed_rerun_forks_with_warning(tmp_path, monkeypatch):
    calls = []
    _run(tmp_path, monkeypatch, calls)
    assert len(calls) == 4
    calls.clear()
    stream = io.StringIO()
    result = _run(tmp_path, monkeypatch, calls, stream=stream)
    assert result["version"] == 2 and result["forked"] is True
    assert result["fork_reason"] == "completed unit rerun"
    assert result["changed_fields"] == []
    assert len(calls) == 4  # explicit rerun reruns all cells in v2
    assert any("already complete" in w for w in result["warnings"])
    assert "already complete" in stream.getvalue()


def test_plan_selection_change_forks_with_loud_warning(tmp_path, monkeypatch):
    calls = []
    _run(tmp_path, monkeypatch, calls, fail_on_call=1)
    stream = io.StringIO()
    result = _run(tmp_path, monkeypatch, calls, arms="M3", stream=stream)
    assert result["version"] == 2 and result["forked"] is True
    assert "selection" in result["changed_fields"]
    assert any("plan/selection changed" in w for w in result["warnings"])
    assert "WARNING: plan/selection changed" in stream.getvalue()


def test_atomic_claim_retries_next_version(tmp_path):
    parent = tmp_path / "runs"
    (parent / "wave1-M2-seed17-v2").mkdir(parents=True)
    claimed, version = _claim_version_dir(parent, "wave1-M2-seed17", 2)
    assert version == 3
    assert claimed == parent / "wave1-M2-seed17-v3"
    # Second claim from same start cannot reuse the claimed folder.
    claimed2, version2 = _claim_version_dir(parent, "wave1-M2-seed17", 2)
    assert version2 == 4
    assert claimed2 != claimed


def test_cli_prints_out_root_first_and_last(tmp_path, monkeypatch, capsys):
    # Exercise the CLI print block via run_sweep result shape without
    # GPU: patch run_sweep in cli namespace path by faking the module
    # function the CLI imports lazily.
    import moe_bench.bench.sweep as sweep_mod
    from moe_bench import cli

    fake_result = {
        "dry_run": False,
        "progress": True,
        "preflight": [],
        "results": [
            {"cell_id": "abc", "status": "SUCCEEDED", "run_dir": "abc"}
        ],
        "expected_cells": 1,
        "registry": "/tmp/runs/wave1-M2-seed17-v2/_runner/state.json",
        "out_root": "/tmp/runs/wave1-M2-seed17-v2",
        "unit": "wave1-M2-seed17",
        "version": 2,
        "forked": True,
        "parent_version": 1,
        "fork_reason": "manifest differs: source_sha256",
        "changed_fields": ["source_sha256"],
        "warnings": ["WARNING: example"],
    }
    monkeypatch.setattr(sweep_mod, "run_sweep", lambda *a, **k: fake_result)
    # Minimal args reaching the sweep branch: reuse parser defaults by
    # constructing argv for bench sweep with required flags.
    argv = [
        "bench", "sweep",
        "--plan", str(PLAN_PATH),
        "--out-root", "/tmp/runs/wave1-M2-seed17",
        "--megatron-root", str(tmp_path),
        "--nproc-per-node", "1",
        "--data-train", str(tmp_path / "train"),
        "--data-valid", str(tmp_path / "valid"),
        "--tokenizer-dir", str(tmp_path),
        "--arms", "M2", "--seeds", "17", "--expect-cells", "4",
    ]
    try:
        code = cli.main(argv)
    except SystemExit as exc:  # argparse mismatch would surface here
        raise AssertionError(f"CLI argv rejected: {exc}") from exc
    out = capsys.readouterr().out.strip().splitlines()
    assert code == 0
    assert out[0] == "OUT_ROOT=/tmp/runs/wave1-M2-seed17-v2"
    assert out[-1] == "OUT_ROOT=/tmp/runs/wave1-M2-seed17-v2"
    assert "WARNING: example" in out
    assert any(line.startswith("forked v1 -> v2") for line in out)


def test_notebook_discovery_picks_highest_version(tmp_path):
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert len(nb["cells"]) == 100
    verify_source = "".join(nb["cells"][93]["source"])
    assert "discover_unit_dir" in verify_source
    # Extract and exec only the discovery function definition.
    lines = verify_source.splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("def discover_unit_dir"))
    end = next(
        i for i in range(start + 1, len(lines))
        if lines[i] and not lines[i].startswith((" ", "\t"))
    )
    namespace = {"Path": Path, "re": __import__("re")}
    exec("\n".join(lines[start:end]), namespace)
    discover = namespace["discover_unit_dir"]
    runs = tmp_path / "runs"
    for name in (
        "wave1-M2-seed17",
        "wave1-M2-seed17-v2",
        "wave1-M2-seed17-v10",
        "wave1-M3-seed17-v99",
        "wave1-M2-seed17-cancelled-oldcode",
    ):
        (runs / name).mkdir(parents=True)
    assert discover("wave1-M2-seed17", runs).name == "wave1-M2-seed17-v10"
    # Hash + zip cells must use discovered dir, not assumed UNIT folder.
    hash_source = "".join(nb["cells"][96]["source"])
    zip_source = "".join(nb["cells"][98]["source"])
    assert "discover_unit_dir" in hash_source
    assert "discover_unit_dir" in zip_source
    assert 'f"/content/runs/{UNIT}"' not in hash_source
    assert "UNIT_DIR.name" in zip_source
    # Session commands unchanged: 30 explicit sweep cells.
    session = [
        "".join(c["source"])
        for c in nb["cells"]
        if c["cell_type"] == "code" and "--expect-cells 4" in "".join(c["source"])
    ]
    assert len(session) == 30
