"""run_matrix.main --execute path with stubbed subprocess (P0 gap).

The subprocess (torchrun) is stubbed at the subprocess boundary — the
dependency — while main(), cell generation, manifest writing, output-dir
refusal, and the GPU-resolve wiring all run for real.

The pinned-SHA guard is NOT bypassed silently: one test asserts a wrong-SHA
repo is refused (SystemExit), and the happy-path tests use a git_value stub
that returns the pinned SHA — the guard's presence is verified separately.
"""

from __future__ import annotations

import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parent.parent / "experiments" / "megatron_feedback")
)

import run_matrix

PINNED = "62c063f2b731b57b1c2031b2b4f4c6a769271ccb"


def _torch_stub(*, available=True, count=1):
    module = types.ModuleType("torch")
    module.__version__ = "2.5.1"
    module.version = types.SimpleNamespace(cuda="12.4")
    module.cuda = types.SimpleNamespace(
        is_available=lambda: available,
        device_count=lambda: count,
        get_device_name=lambda i: f"Fake GPU {i}",
    )
    return module


def _fake_git_value(root, *args):
    if args[:2] == ("rev-parse", "HEAD"):
        return PINNED
    return ""  # status --porcelain (clean) and --short (clean)


def _setup_megatron(tmp_path):
    root = tmp_path / "Megatron-LM"
    root.mkdir()
    (root / "pretrain_gpt.py").write_text("# entry\n", encoding="utf-8")
    return root


def _run_main(monkeypatch, argv, *, torch_stub=None):
    monkeypatch.setattr(run_matrix, "git_value", _fake_git_value)
    # Checkout-preparation steps that require the real pinned Megatron tree
    # (patch application against pinned mlp.py, C++ helper compilation)
    # cannot run against a fake root offline — same residual-risk class as
    # the SHA guard. They are stubbed at the helper boundary, but the stub
    # records that main() invoked them, so a silent skip would fail the
    # happy-path test instead of passing unnoticed.
    calls = {"patch": 0, "dataset_helper": 0}

    def _fake_patch(root):
        calls["patch"] += 1
        return "0" * 64

    def _fake_dataset_helper(root):
        calls["dataset_helper"] += 1

    monkeypatch.setattr(run_matrix, "ensure_megatron_compat_patch", _fake_patch)
    monkeypatch.setattr(run_matrix, "preflight_dataset_helper", _fake_dataset_helper)
    if torch_stub is not None:
        monkeypatch.setitem(sys.modules, "torch", torch_stub)
    monkeypatch.setattr(sys, "argv", argv)
    return run_matrix.main(), calls


def _completed_process():
    # stdout="" matters: runtime_metadata() calls nvidia-smi via
    # subprocess.run and does probe.stdout.strip() on success.
    return subprocess.CompletedProcess(args=["fake"], returncode=0, stdout="")


def test_execute_creates_four_completed_smoke_runs(tmp_path, monkeypatch):
    megatron = _setup_megatron(tmp_path)
    out_root = tmp_path / "smoke_gpu1"
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return _completed_process()

    monkeypatch.setattr(subprocess, "run", fake_run)
    rc, prep_calls = _run_main(
        monkeypatch,
        ["run_matrix.py", "--megatron-root", str(megatron),
         "--output-root", str(out_root), "--profile", "smoke",
         "--steps", "20", "--execute"],
        torch_stub=_torch_stub(available=True, count=1),
    )
    assert rc == 0
    # main() must still perform its checkout-preparation steps (stubbed
    # here only because the pinned tree is unmanufacturable offline).
    assert prep_calls["patch"] == 1
    assert prep_calls["dataset_helper"] == 1
    # Smoke profile: 1 seed x 4 cells.
    run_dirs = sorted(d for d in out_root.iterdir() if d.is_dir())
    assert len(run_dirs) == 4
    # fake_run also records runtime_metadata's probes (uname, nvidia-smi),
    # so count only the torchrun training commands, not every subprocess.
    train_calls = [c for c in calls if "torch.distributed.run" in c]
    assert len(train_calls) == 4
    for run_dir in run_dirs:
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["status"] == "completed"
        assert (run_dir / "command.txt").is_file()
        assert (run_dir / "cell.json").is_file()
        assert (run_dir / "stdout.log").is_file()
    # Suite manifest written, and auto-detect resolved GPU 0 / nproc 1.
    suite = json.loads((out_root / "suite_smoke.json").read_text(encoding="utf-8"))
    assert suite["dry_run"] is False
    assert suite["megatron_sha"] == PINNED
    assert suite["cells"][0]["steps"] == 20


def test_execute_refuses_nonempty_output_dir(tmp_path, monkeypatch):
    megatron = _setup_megatron(tmp_path)
    out_root = tmp_path / "smoke_gpu1"
    out_root.mkdir()
    (out_root / "stale.txt").write_text("stale", encoding="utf-8")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _completed_process())
    with pytest.raises(SystemExit, match="not empty"):
        _run_main(
            monkeypatch,
            ["run_matrix.py", "--megatron-root", str(megatron),
             "--output-root", str(out_root), "--profile", "smoke",
             "--steps", "20", "--execute"],
            torch_stub=_torch_stub(available=True, count=1),
        )


def test_execute_fails_closed_when_a_run_fails(tmp_path, monkeypatch):
    megatron = _setup_megatron(tmp_path)
    out_root = tmp_path / "smoke_gpu1"

    def failing_run(command, **kwargs):
        return subprocess.CompletedProcess(args=["fake"], returncode=1, stdout="")

    monkeypatch.setattr(subprocess, "run", failing_run)
    with pytest.raises(SystemExit, match="failed"):
        _run_main(
            monkeypatch,
            ["run_matrix.py", "--megatron-root", str(megatron),
             "--output-root", str(out_root), "--profile", "smoke",
             "--steps", "20", "--execute"],
            torch_stub=_torch_stub(available=True, count=1),
        )
    # The failed run's manifest must record the failure (not stay "running").
    failed = [d for d in out_root.iterdir() if d.is_dir()]
    assert len(failed) == 1
    manifest = json.loads((failed[0] / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "failed"


def test_execute_fails_fast_with_no_gpu(tmp_path, monkeypatch):
    megatron = _setup_megatron(tmp_path)
    out_root = tmp_path / "smoke_gpu1"
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _completed_process())
    with pytest.raises(SystemExit, match="No CUDA GPU detected"):
        _run_main(
            monkeypatch,
            ["run_matrix.py", "--megatron-root", str(megatron),
             "--output-root", str(out_root), "--profile", "smoke",
             "--steps", "20", "--execute"],
            torch_stub=_torch_stub(available=False, count=0),
        )
    # Nothing was created: the failure happened before any run dir.
    assert not out_root.exists()


def test_wrong_sha_repo_is_refused(tmp_path, monkeypatch):
    # The SHA guard itself: a repo whose HEAD is not the pinned commit must
    # be refused even in dry-run mode. This test does NOT stub git_value.
    megatron = _setup_megatron(tmp_path)
    out_root = tmp_path / "smoke_gpu1"

    def wrong_git_value(root, *args):
        if args[:2] == ("rev-parse", "HEAD"):
            return "0" * 40
        return ""

    monkeypatch.setattr(run_matrix, "git_value", wrong_git_value)
    monkeypatch.setattr(sys, "argv", [
        "run_matrix.py", "--megatron-root", str(megatron),
        "--output-root", str(out_root), "--profile", "smoke", "--steps", "20",
    ])
    with pytest.raises(SystemExit, match="SHA mismatch"):
        run_matrix.main()


def test_paper_profile_requires_steps_and_fingerprint(tmp_path, monkeypatch):
    megatron = _setup_megatron(tmp_path)
    out_root = tmp_path / "smoke_gpu1"
    monkeypatch.setattr(run_matrix, "git_value", _fake_git_value)
    monkeypatch.setattr(sys, "argv", [
        "run_matrix.py", "--megatron-root", str(megatron),
        "--output-root", str(out_root), "--profile", "paper",
    ])
    with pytest.raises(SystemExit, match="Set --steps explicitly"):
        run_matrix.main()


def test_relative_output_root_is_resolved_for_workers(tmp_path, monkeypatch):
    """A relative --output-root must not redirect worker-visible paths.

    The torchrun workers run with cwd=megatron_root, so a relative
    MOE_FEEDBACK_OUTPUT would land the telemetry under the Megatron tree
    instead of the run directory (2026-12-08: telemetry was found under
    /content/Megatron-LM/runs/ while analyze.py read the run dir and saw
    zero rows). Resolving the output root makes every worker-visible path
    absolute.
    """
    megatron = _setup_megatron(tmp_path)
    monkeypatch.chdir(tmp_path)
    envs = []

    def fake_run(command, **kwargs):
        if "torch.distributed.run" in command:
            envs.append(kwargs.get("env", {}))
        return _completed_process()

    monkeypatch.setattr(subprocess, "run", fake_run)
    rc, _ = _run_main(
        monkeypatch,
        ["run_matrix.py", "--megatron-root", str(megatron),
         "--output-root", "smoke_gpu1", "--profile", "smoke",
         "--steps", "2", "--execute"],
        torch_stub=_torch_stub(available=True, count=1),
    )
    assert rc == 0
    assert len(envs) == 4
    for env in envs:
        out = env["MOE_FEEDBACK_OUTPUT"]
        assert Path(out).is_absolute(), out
        assert out.startswith(str(tmp_path / "smoke_gpu1")), out
        assert out.endswith("telemetry"), out
