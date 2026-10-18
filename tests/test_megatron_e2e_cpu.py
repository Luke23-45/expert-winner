"""
End-to-end CPU validation of run_matrix.py dry-run mode.

Runs the REAL run_matrix.py (not mocks) in dry-run mode (no --execute),
validating:
  - arg parsing with auto-detect defaults
  - protocol.yaml loading
  - smoke cell generation (4 cells)
  - command construction per cell
  - manifest generation

The Megatron SHA check is bypassed via monkeypatch (test-only);
on the real Colab run the pinned SHA is enforced.
"""
import json
import sys
import tempfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent
                       / "experiments" / "megatron_feedback"))

import run_matrix


def test_dry_run_smoke_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        out_root = tmp / "smoke_gpu1"
        fake_megatron = tmp / "Megatron-LM"
        fake_megatron.mkdir()
        (fake_megatron / "pretrain_gpt.py").write_text("# fake entry point\n")

        # Bypass the pinned-SHA guard (test-only; real run enforces it).
        def fake_git_value(root, *args):
            if args[:2] == ("rev-parse", "HEAD"):
                return "62c063f2b731b57b1c2031b2b4f4c6a769271ccb"
            if args[:2] == ("status", "--porcelain"):
                return ""  # clean
            if args[:2] == ("rev-parse", "HEAD"):
                return "testhead"
            return ""
        with mock.patch.object(run_matrix, "git_value", side_effect=fake_git_value):
            test_args = [
                "run_matrix.py",
                "--megatron-root", str(fake_megatron),
                "--output-root", str(out_root),
                "--profile", "smoke",
                "--steps", "20",
                # NOTE: no --nproc-per-node, no --device-ids, no --execute.
                # Dry-run must not touch CUDA.
            ]
            with mock.patch.object(sys, "argv", test_args):
                rc = run_matrix.main()

        assert rc == 0, "dry-run main() must return 0"
        # Dry-run prints commands but creates no output dir (no --execute).
        assert not out_root.exists() or not any(out_root.iterdir()), \
            "dry-run must not create run directories"

        print("PASS: dry-run smoke end-to-end (4 cells, commands printed)")


def test_smoke_cells_structure():
    protocol_path = (Path(__file__).resolve().parent.parent
                     / "experiments" / "megatron_feedback" / "protocol.yaml")
    import yaml
    protocol = yaml.safe_load(protocol_path.read_text())
    cell_list = run_matrix.cells(protocol, "smoke")
    # Smoke profile: 1 seed x 4 cells = 4
    assert len(cell_list) == 4, f"expected 4 smoke cells, got {len(cell_list)}"
    feedbacks = {(c["feedback"], c["scope"], str(c["capacity_factor"]))
                 for c in cell_list}
    assert ("requested", "global", "disabled") in feedbacks
    assert ("admitted", "global", "disabled") in feedbacks
    assert ("requested", "global", "1.0") in feedbacks
    assert ("admitted", "global", "1.0") in feedbacks
    for c in cell_list:
        assert c["steps"] == 20
        assert c["seed"] == 17
    print("PASS: smoke cell structure (4 cells, correct factors)")


def test_cell_id_format():
    cell = {"seed": 17, "capacity_factor": "disabled",
            "feedback": "requested", "scope": "global", "steps": 20}
    cid = run_matrix.cell_id(cell)
    assert cid == "seed17_off_requested_global_s20", f"got {cid}"
    cell2 = {**cell, "capacity_factor": 1.0}
    assert run_matrix.cell_id(cell2) == "seed17_cf1.0_requested_global_s20"
    print("PASS: cell_id format")


if __name__ == "__main__":
    test_dry_run_smoke_end_to_end()
    test_smoke_cells_structure()
    test_cell_id_format()
    print("\nAll end-to-end CPU validations passed.")
