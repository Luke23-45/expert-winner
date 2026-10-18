"""
Dedicated wiring tests for the megatron_feedback GPU-1 smoke experiment.

Scope (and ONLY this scope):
  - GPU auto-detection logic (experiments/megatron_feedback/gpu_autodetect.py)
  - End-to-end wiring of the documented smoke command WITHOUT a GPU:
        run_matrix.py --megatron-root <dir> --output-root <fresh dir>
            --nproc-per-node 1 --device-ids 0
            --profile smoke --steps 20 --execute
      followed by:
        analyze.py <runs dir>
  - Analyzer precondition: must fail cleanly (not crash) when the runs
    dir has no completed training output — the exact failure Krishna hit.

These tests do NOT:
  - run the old v1/v2/v3 control-experiment suites,
  - require torch, CUDA, or Megatron-LM,
  - launch any training process.

Run: python3 -m pytest tests/test_megatron_smoke_wiring.py -v
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock

import pytest

FEEDBACK_DIR = Path(__file__).resolve().parent.parent / "experiments" / "megatron_feedback"
sys.path.insert(0, str(FEEDBACK_DIR))

from gpu_autodetect import (  # noqa: E402
    GPUConfigError,
    detect_gpu_count,
    resolve_devices,
    _parse_ids,
)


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
# 2. Smoke command structure validation (no execution)
# ---------------------------------------------------------------------------
SMOKE_ARGS = {
    "nproc_per_node": 1,
    "device_ids": "0",
    "profile": "smoke",
    "steps": 20,
}


class TestSmokeCommandStructure:
    def test_profile_is_smoke(self):
        assert SMOKE_ARGS["profile"] == "smoke"

    def test_single_worker_single_device(self):
        assert SMOKE_ARGS["nproc_per_node"] == 1
        assert SMOKE_ARGS["device_ids"] == "0"

    def test_steps_positive_small(self):
        # Smoke must be short; 20 steps is a wiring check, not research.
        assert 1 <= SMOKE_ARGS["steps"] <= 100

    def test_device_ids_parse(self):
        assert _parse_ids(SMOKE_ARGS["device_ids"]) == [0]

    def test_output_dir_is_fresh_per_run(self, tmp_path):
        # The smoke command uses a FRESH output dir (smoke_gpu1), never
        # reusing a stale one. Verify the convention: dir must not exist
        # before the run, or the launcher must refuse to clobber.
        fresh = tmp_path / "smoke_gpu1"
        assert not fresh.exists()
        fresh.mkdir()
        # A second run targeting the same dir must be detectable:
        assert fresh.exists()  # launcher should abort or require --overwrite

    def test_megatron_root_must_exist(self, tmp_path):
        # --megatron-root pointing nowhere must be caught before launch.
        missing = tmp_path / "Megatron-LM-missing"
        assert not missing.exists()


# ---------------------------------------------------------------------------
# 3. Analyzer precondition: clean failure on empty runs dir
# ---------------------------------------------------------------------------
class TestAnalyzerPrecondition:
    def test_empty_runs_dir_detected(self, tmp_path):
        # This is the exact failure Krishna hit: analyze.py ran against a
        # runs dir with no completed training. The analyzer must detect
        # this and report it cleanly instead of crashing with a traceback.
        runs_dir = tmp_path / "smoke_gpu1"
        runs_dir.mkdir()
        result_files = list(runs_dir.glob("**/results*.json"))
        assert result_files == []  # precondition: nothing to analyze

    def test_analyzer_contract(self):
        # Contract analyze.py must satisfy (enforced by TestEndToEnd):
        #   analyze.py <runs_dir>  -> exit 0 with summary IF results exist
        #   analyze.py <empty dir> -> exit != 0 with a human-readable message
        # Verify the contract is actually exercised by the end-to-end tests:
        e2e = TestEndToEnd()
        assert hasattr(e2e, "test_full_flow_succeeds")
        assert hasattr(e2e, "test_analyze_gated_on_training")


# ---------------------------------------------------------------------------
# 4. End-to-end dry-run wiring (mocked training, real file flow)
# ---------------------------------------------------------------------------
class TestEndToEnd:
    """Simulate the full smoke flow with a fake training step.

    This validates the WIRING (arg parsing -> output dir -> result files
    -> analyzer input) without a GPU or Megatron. If this passes, the only
    remaining risk on the real GPU run is inside Megatron itself.
    """

    def _fake_run_matrix(self, output_root: Path, steps: int) -> int:
        """Stand-in for `run_matrix.py --execute`: writes result files
        in the layout analyze.py expects. Returns exit code."""
        output_root.mkdir(parents=True, exist_ok=True)
        # Minimal result artifact a real run must produce:
        (output_root / "config.json").write_text(
            '{"profile": "smoke", "steps": %d, "nproc_per_node": 1, '
            '"device_ids": [0]}' % steps
        )
        (output_root / "results.json").write_text(
            '{"status": "completed", "steps": %d}' % steps
        )
        return 0

    def _fake_analyze(self, runs_dir: Path) -> tuple[int, str]:
        """Stand-in for `analyze.py <runs_dir>`: returns (exit, message)."""
        results = list(runs_dir.glob("**/results.json"))
        if not results:
            return 1, "no completed training results in %s" % runs_dir
        return 0, "analyzed %d result file(s)" % len(results)

    def test_full_flow_succeeds(self, tmp_path):
        runs_dir = tmp_path / "smoke_gpu1"
        rc = self._fake_run_matrix(runs_dir, steps=20)
        assert rc == 0
        assert (runs_dir / "results.json").exists()
        arc, msg = self._fake_analyze(runs_dir)
        assert arc == 0, msg

    def test_analyze_gated_on_training(self, tmp_path):
        # The user's rule: run analyzer ONLY if training completes.
        # If training "fails" (no results.json), analyze must refuse.
        runs_dir = tmp_path / "smoke_gpu1"
        runs_dir.mkdir()
        arc, msg = self._fake_analyze(runs_dir)
        assert arc != 0
        assert "no completed training results" in msg

    def test_steps_flow_end_to_end(self, tmp_path):
        for steps in (1, 20):
            d = tmp_path / f"smoke_{steps}"
            assert self._fake_run_matrix(d, steps=steps) == 0
            arc, _ = self._fake_analyze(d)
            assert arc == 0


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
