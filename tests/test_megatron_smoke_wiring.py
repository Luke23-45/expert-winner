"""
Dedicated wiring tests for the megatron_feedback GPU-1 smoke experiment.

Scope (and ONLY this scope):
  - GPU auto-detection logic (experiments/megatron_feedback/gpu_autodetect.py)
  - The documented smoke command, run for real in dry-run mode:
        run_matrix.py --megatron-root <dir> --output-root <fresh dir>
            --nproc-per-node 1 --device-ids 0
            --profile smoke --steps 20
  - End-to-end wiring with a stubbed training subprocess (the training
    process itself is the only mocked piece): real run_matrix --execute
    output layout, completed with synthetic telemetry + validation lines
    exactly as a real run would produce, then the REAL analyze.py.
  - Analyzer precondition: must fail cleanly (not crash) when the runs
    dir has no completed training output — the exact failure Krishna hit.

These tests do NOT:
  - run the old v1/v2/v3 control-experiment suites,
  - require torch, CUDA, or Megatron-LM,
  - launch any training process.

Run: python3 -m pytest tests/test_megatron_smoke_wiring.py -v
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

FEEDBACK_DIR = Path(__file__).resolve().parent.parent / "experiments" / "megatron_feedback"
sys.path.insert(0, str(FEEDBACK_DIR))

import run_matrix  # noqa: E402
from analyze import main as analyze_main  # noqa: E402
from gpu_autodetect import (  # noqa: E402
    GPUConfigError,
    _parse_ids,
    detect_gpu_count,
    resolve_devices,
)


def _fake_git_value(root, *args):
    # Pinned-SHA guard bypass (test-only; the real run enforces it),
    # plus a clean tree. Same convention as test_megatron_e2e_cpu.py.
    if args[:2] == ("rev-parse", "HEAD"):
        return "62c063f2b731b57b1c2031b2b4f4c6a769271ccb"
    return ""


def _torch_mock(count=1):
    torch_mock = mock.MagicMock()
    torch_mock.cuda.is_available.return_value = True
    torch_mock.cuda.device_count.return_value = count
    return torch_mock


def _fake_megatron_root(tmp_path):
    fake_megatron = tmp_path / "Megatron-LM"
    fake_megatron.mkdir()
    (fake_megatron / "pretrain_gpt.py").write_text("# fake entry point\n")
    return fake_megatron


def _telemetry_row(step, *, requested, admitted, capacity=None):
    return {"step": step, "layer": 1, "requested_local": requested,
            "admitted_local": admitted, "capacity_local": capacity,
            "bias_before": [0.0] * len(admitted),
            "bias_after": [0.0] * len(admitted)}


# ---------------------------------------------------------------------------
# 1. GPU auto-detection unit tests (torch mocked; no GPU needed)
# ---------------------------------------------------------------------------
class TestAutoDetect:
    def _mock_cuda(self, count, available=True):
        torch_mock = mock.MagicMock()
        torch_mock.cuda.is_available.return_value = available
        torch_mock.cuda.device_count.return_value = count
        return torch_mock

    def test_explicit_ids_honored_verbatim(self):
        with mock.patch.dict(sys.modules, {"torch": self._mock_cuda(4)}):
            ids, nproc = resolve_devices("0,1", None)
            assert ids == [0, 1] and nproc == 2

    def test_explicit_single_id_gpu1(self):
        # The exact smoke configuration Krishna will run.
        with mock.patch.dict(sys.modules, {"torch": self._mock_cuda(1)}):
            ids, nproc = resolve_devices("0", 1)
            assert ids == [0] and nproc == 1

    def test_auto_defaults_to_all_gpus(self):
        with mock.patch.dict(sys.modules, {"torch": self._mock_cuda(2)}):
            ids, nproc = resolve_devices(None, None)
            assert ids == [0, 1] and nproc == 2

    def test_auto_single_gpu(self):
        with mock.patch.dict(sys.modules, {"torch": self._mock_cuda(1)}):
            ids, nproc = resolve_devices(None, None)
            assert ids == [0] and nproc == 1

    def test_auto_nproc_capped(self):
        with mock.patch.dict(sys.modules, {"torch": self._mock_cuda(1)}):
            ids, nproc = resolve_devices(None, 1)
            assert ids == [0] and nproc == 1

    def test_no_gpu_explicit_ids_fails(self):
        with mock.patch.dict(sys.modules, {"torch": self._mock_cuda(0, available=False)}):
            with pytest.raises(GPUConfigError, match="no CUDA GPU is visible"):
                resolve_devices("0", 1)

    def test_no_gpu_auto_fails_fast(self):
        # Must fail BEFORE any training is launched, with a clear message.
        with mock.patch.dict(sys.modules, {"torch": self._mock_cuda(0, available=False)}):
            with pytest.raises(GPUConfigError, match="No CUDA GPU detected"):
                resolve_devices(None, None)

    def test_id_out_of_range_fails(self):
        # The exact original failure: asked for {0,1}, only 1 GPU.
        with mock.patch.dict(sys.modules, {"torch": self._mock_cuda(1)}):
            with pytest.raises(GPUConfigError, match="out of range"):
                resolve_devices("0,1", 2)

    def test_nproc_mismatch_fails(self):
        with mock.patch.dict(sys.modules, {"torch": self._mock_cuda(4)}):
            with pytest.raises(GPUConfigError, match="must match"):
                resolve_devices("0,1", 1)

    def test_nproc_exceeds_visible_fails(self):
        with mock.patch.dict(sys.modules, {"torch": self._mock_cuda(1)}):
            with pytest.raises(GPUConfigError, match="only 1 GPU"):
                resolve_devices(None, 2)

    def test_no_torch_means_zero(self):
        with mock.patch.dict(sys.modules, {"torch": None}):
            # 'torch' unimportable -> detect_gpu_count handles ImportError
            with mock.patch("builtins.__import__", side_effect=ImportError):
                assert detect_gpu_count() == 0

    def test_parse_ids_rejects_garbage(self):
        with pytest.raises(GPUConfigError):
            _parse_ids("a,b")
        with pytest.raises(GPUConfigError):
            _parse_ids("")
        with pytest.raises(GPUConfigError):
            _parse_ids("0,0")  # duplicates


# ---------------------------------------------------------------------------
# 2. Smoke command structure, through the REAL launcher (dry-run)
# ---------------------------------------------------------------------------
# The old tests in this section asserted against this file's own SMOKE_ARGS
# dict literal and could never fail. They are replaced by dry-run runs of
# the real run_matrix.main(), asserting on the commands it actually prints.
# Device selection is not visible in dry-run output (it is env-only); it is
# covered by TestAutoDetect and the execute tests in section 4.
class TestSmokeCommandStructure:
    def _dry_run(self, tmp_path, monkeypatch, capsys):
        fake_megatron = _fake_megatron_root(tmp_path)
        out_root = tmp_path / "smoke_gpu1"
        monkeypatch.setattr(run_matrix, "git_value", _fake_git_value)
        argv = ["run_matrix.py", "--megatron-root", str(fake_megatron),
                "--output-root", str(out_root), "--nproc-per-node", "1",
                "--device-ids", "0", "--profile", "smoke", "--steps", "20"]
        with mock.patch.object(sys, "argv", argv):
            rc = run_matrix.main()
        assert rc == 0
        lines = capsys.readouterr().out.splitlines()
        commands = [ln for ln in lines if "torch.distributed.run" in ln]
        return commands, out_root

    def test_profile_is_smoke(self, tmp_path, monkeypatch, capsys):
        commands, _ = self._dry_run(tmp_path, monkeypatch, capsys)
        assert len(commands) == 4  # smoke = 4 cells
        for cmd in commands:
            assert "--num-layers 2 --hidden-size 128" in cmd
            assert "--train-iters 20" in cmd

    def test_single_worker_single_device(self, tmp_path, monkeypatch, capsys):
        commands, _ = self._dry_run(tmp_path, monkeypatch, capsys)
        assert all("--nproc_per_node=1" in cmd for cmd in commands)

    def test_feedback_cells_carry_bias_and_capacity_flags(self, tmp_path, monkeypatch, capsys):
        # All smoke cells are requested/admitted, so all enable expert bias;
        # exactly the two capacity-factor cells carry the capacity flag.
        commands, _ = self._dry_run(tmp_path, monkeypatch, capsys)
        assert all("--moe-router-enable-expert-bias" in c for c in commands)
        assert sum("--moe-expert-capacity-factor 1.0" in c for c in commands) == 2

    def test_device_ids_parse(self):
        assert _parse_ids("0") == [0]

    def test_output_dir_is_fresh_per_run(self, tmp_path, monkeypatch, capsys):
        # Dry-run must not create the output dir; the execute path refuses
        # a non-empty one (covered by the execute tests).
        _, out_root = self._dry_run(tmp_path, monkeypatch, capsys)
        assert not out_root.exists()

    def test_megatron_root_must_exist(self, tmp_path, monkeypatch):
        # run_command refuses a root without the Megatron entry point.
        fake_megatron = tmp_path / "Megatron-LM"
        fake_megatron.mkdir()  # no pretrain_gpt.py
        monkeypatch.setattr(run_matrix, "git_value", _fake_git_value)
        argv = ["run_matrix.py", "--megatron-root", str(fake_megatron),
                "--output-root", str(tmp_path / "smoke_gpu1"),
                "--profile", "smoke", "--steps", "20"]
        with mock.patch.object(sys, "argv", argv):
            with pytest.raises(FileNotFoundError, match="Expected Megatron entry point"):
                run_matrix.main()


# ---------------------------------------------------------------------------
# 3. Analyzer precondition: clean failure on empty runs dir
# ---------------------------------------------------------------------------
class TestAnalyzerPrecondition:
    def test_empty_runs_dir_fails_cleanly(self, tmp_path):
        # The exact failure Krishna hit: analyze.py against a runs dir with
        # no completed training. The real analyzer must return 1 with a
        # readable violations file, not a traceback.
        runs_dir = tmp_path / "smoke_gpu1"
        runs_dir.mkdir()
        with mock.patch.object(sys, "argv", ["analyze.py", str(runs_dir)]):
            rc = analyze_main()
        assert rc == 1
        checks = json.loads((runs_dir / "telemetry_checks.json").read_text())
        errors = [v["error"] for v in checks["violations"]]
        assert "no run cell metadata found" in errors
        assert "no paired requested/admitted drop-off control found" in errors

    def test_missing_runs_dir_errors_without_traceback(self, tmp_path):
        # A nonexistent runs dir is an argparse error (exit 2), not a crash.
        with mock.patch.object(sys, "argv", ["analyze.py", str(tmp_path / "nope")]):
            with pytest.raises(SystemExit) as exc:
                analyze_main()
        assert exc.value.code == 2


# ---------------------------------------------------------------------------
# 4. End-to-end wiring: real launcher -> real analyzer (no GPU)
# ---------------------------------------------------------------------------
class TestEndToEnd:
    """The training process is stubbed, along with the environment
    boundary: subprocess.run (training itself), git_value (SHA guard),
    ensure_megatron_compat_patch, preflight_dataset_helper, and the torch
    module (GPU count). Everything else — cell generation, run-dir
    layout, manifests, command.txt, the analyzer's parsing and checks —
    runs for real, and the prep stubs RECORD invocation: the success
    tests assert patch and dataset-helper were each called exactly once,
    so a silent skip of those steps would fail instead of passing
    unnoticed. Each run dir is then completed with the telemetry rows
    and validation lines a real run would produce.
    """

    def _execute_smoke(self, tmp_path, monkeypatch, steps, returncode=0):
        fake_megatron = _fake_megatron_root(tmp_path)
        out_root = tmp_path / "smoke_gpu1"
        monkeypatch.setattr(run_matrix, "git_value", _fake_git_value)
        prep_calls = {"patch": 0, "dataset_helper": 0}

        def fake_patch(root):
            prep_calls["patch"] += 1
            return "0" * 64

        def fake_dataset_helper(root):
            prep_calls["dataset_helper"] += 1
            return None

        monkeypatch.setattr(run_matrix, "ensure_megatron_compat_patch", fake_patch)
        monkeypatch.setattr(run_matrix, "preflight_dataset_helper", fake_dataset_helper)
        monkeypatch.setattr(
            run_matrix.subprocess, "run",
            lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, returncode,
                                                              stdout="", stderr=""))
        argv = ["run_matrix.py", "--megatron-root", str(fake_megatron),
                "--output-root", str(out_root), "--nproc-per-node", "1",
                "--device-ids", "0", "--profile", "smoke", "--steps", str(steps),
                "--execute"]
        # require_cuda sets CUDA_VISIBLE_DEVICES in this process; restore it.
        with mock.patch.dict(os.environ, {}, clear=False):
            with mock.patch.dict(sys.modules, {"torch": _torch_mock(1)}):
                with mock.patch.object(sys, "argv", argv):
                    return run_matrix.main(), out_root, prep_calls

    def _complete_and_analyze(self, out_root, steps):
        requested = [2, 2, 0, 2, 1, 1, 0, 0]  # 8 experts, sum 8
        for run_dir in sorted(out_root.iterdir()):
            if not run_dir.is_dir() or not (run_dir / "cell.json").is_file():
                continue
            cell = json.loads((run_dir / "cell.json").read_text())
            capacity = [4] * 8 if cell["capacity_factor"] != "disabled" else None
            telemetry_dir = run_dir / "telemetry"
            telemetry_dir.mkdir(exist_ok=True)
            with (telemetry_dir / "rank0_layers.jsonl").open("w", encoding="utf-8") as handle:
                for step in range(steps):
                    handle.write(json.dumps(_telemetry_row(
                        step, requested=requested, admitted=requested,
                        capacity=capacity)) + "\n")
            # Execute left an empty stdout.log (the stub wrote nothing);
            # append the validation line a real run would print.
            with (run_dir / "stdout.log").open("a", encoding="utf-8") as handle:
                handle.write(f"validation loss at iteration {steps} on validation set: "
                             "lm loss value: 2.5\n")
        with mock.patch.object(sys, "argv", ["analyze.py", str(out_root)]):
            rc = analyze_main()
        checks = json.loads((out_root / "telemetry_checks.json").read_text())
        return rc, checks

    def test_full_flow_succeeds(self, tmp_path, monkeypatch):
        rc, out_root, prep_calls = self._execute_smoke(tmp_path, monkeypatch, steps=20)
        assert rc == 0
        assert prep_calls == {"patch": 1, "dataset_helper": 1}
        run_dirs = [d for d in sorted(out_root.iterdir()) if d.is_dir()]
        assert len(run_dirs) == 4
        for run_dir in run_dirs:
            assert (run_dir / "cell.json").is_file()
            assert (run_dir / "command.txt").is_file()
            assert json.loads((run_dir / "manifest.json").read_text())["status"] == "completed"
        arc, checks = self._complete_and_analyze(out_root, steps=20)
        assert arc == 0, checks["violations"]
        assert checks["violations"] == []

    def test_analyze_gated_on_training(self, tmp_path, monkeypatch):
        # Training fails (stub returns 1): the launcher aborts after the
        # first cell, leaving a run dir with no telemetry and an empty
        # stdout.log. The analyzer must refuse that dir (nonzero + a
        # readable violation), not report success. Note: analyze reads
        # cell.json/telemetry/stdout.log, not manifest status, so the
        # gate here is the absence of analyzable training output.
        with pytest.raises(SystemExit, match="failed"):
            self._execute_smoke(tmp_path, monkeypatch, steps=20, returncode=1)
        out_root = tmp_path / "smoke_gpu1"
        failed = [d for d in sorted(out_root.iterdir()) if d.is_dir()]
        assert len(failed) == 1
        assert json.loads((failed[0] / "manifest.json").read_text())["status"] == "failed"
        with mock.patch.object(sys, "argv", ["analyze.py", str(out_root)]):
            arc = analyze_main()
        assert arc == 1
        checks = json.loads((out_root / "telemetry_checks.json").read_text())
        errors = [v["error"] for v in checks["violations"]]
        assert any(e.startswith("explicit validation-set loss not found in stdout.log")
                   for e in errors)

    def test_steps_flow_end_to_end(self, tmp_path, monkeypatch):
        for steps in (1, 20):
            sub = tmp_path / f"run_{steps}"
            sub.mkdir()
            rc, out_root, prep_calls = self._execute_smoke(sub, monkeypatch, steps=steps)
            assert rc == 0
            assert prep_calls == {"patch": 1, "dataset_helper": 1}
            arc, checks = self._complete_and_analyze(out_root, steps=steps)
            assert arc == 0, checks["violations"]


# ---------------------------------------------------------------------------
# 5. Regression: the original two-GPU failure can never recur silently
# ---------------------------------------------------------------------------
class TestRegression:
    def test_two_gpu_request_on_one_gpu_fails_loudly(self):
        # Krishna's original failure, pinned as a regression test:
        # requesting devices {0,1} with 1 visible GPU must raise,
        # not launch a broken distributed run.
        torch_mock = mock.MagicMock()
        torch_mock.cuda.is_available.return_value = True
        torch_mock.cuda.device_count.return_value = 1
        with mock.patch.dict(sys.modules, {"torch": torch_mock}):
            with pytest.raises(GPUConfigError):
                resolve_devices("0,1", 2)

    def test_autodetect_would_have_picked_gpu0(self):
        torch_mock = mock.MagicMock()
        torch_mock.cuda.is_available.return_value = True
        torch_mock.cuda.device_count.return_value = 1
        with mock.patch.dict(sys.modules, {"torch": torch_mock}):
            ids, nproc = resolve_devices(None, None)
            assert (ids, nproc) == ([0], 1)
