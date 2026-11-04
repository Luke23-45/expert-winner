"""run_matrix --dataset selection: filling, fingerprint, refusals.

The pure resolution function is tested directly; the two refusals
are tested through main() (they fire before any Megatron checkout
check, so no checkout stubs are needed); the dry-run test proves
the filled arguments reach the printed commands; the execute test
proves the computed fingerprint reaches the run manifests.
"""

from __future__ import annotations

import hashlib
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


def _setup_smoke_root(tmp_path: Path) -> Path:
    """Conventional smoke layout with deterministic manifest contents."""
    root = tmp_path / "data"
    exports = root / "exports"
    exports.mkdir(parents=True)
    for split in ("train", "validation", "test"):
        prefix = exports / f"smoke_{split}"
        Path(str(prefix) + ".bin").write_bytes(b"\x00" * 16)
        Path(str(prefix) + ".idx").write_bytes(b"\x00" * 16)
        (exports / f"smoke_{split}.export_manifest.json").write_text(
            f'{{"split": "{split}"}}\n', encoding="utf-8"
        )
    tokenizer_dir = root / "smoke" / "tokenizer" / "smoke-wordlevel"
    tokenizer_dir.mkdir(parents=True)
    (tokenizer_dir / "tokenizer.json").write_text('{"version": "1.0"}\n', encoding="utf-8")
    (tokenizer_dir / "tokenizer_manifest.json").write_text(
        '{"tokenizer": "smoke"}\n', encoding="utf-8"
    )
    return root


def _expected_fingerprint(root: Path) -> str:
    """Independent construction of the fingerprint algorithm's output."""
    exports = root / "exports"
    files = [
        exports / f"smoke_{split}.export_manifest.json"
        for split in ("train", "validation", "test")
    ]
    files.append(
        root / "smoke" / "tokenizer" / "smoke-wordlevel" / "tokenizer_manifest.json"
    )
    digest = hashlib.sha256()
    for path in sorted(files, key=lambda p: p.name):
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\x00")
        digest.update(path.read_bytes())
        digest.update(b"\x00")
    return digest.hexdigest()


def _fake_git_value(root, *args):
    if args[:2] == ("rev-parse", "HEAD"):
        return PINNED
    return ""


def _setup_megatron(tmp_path: Path) -> Path:
    root = tmp_path / "Megatron-LM"
    root.mkdir()
    (root / "pretrain_gpt.py").write_text("# entry\n", encoding="utf-8")
    return root


def _torch_stub(*, count=1):
    module = types.ModuleType("torch")
    module.__version__ = "2.5.1"
    module.version = types.SimpleNamespace(cuda="12.4")
    module.cuda = types.SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: count,
        get_device_name=lambda i: f"Fake GPU {i}",
    )
    return module


def test_smoke_filling(tmp_path):
    root = _setup_smoke_root(tmp_path)
    merged, fingerprint = run_matrix.resolve_dataset_megatron_args(
        "smoke", root, []
    )
    exports = root / "exports"
    tokenizer_dir = root / "smoke" / "tokenizer" / "smoke-wordlevel"
    assert merged == [
        "--train-data-path", str(exports / "smoke_train"),
        "--valid-data-path", str(exports / "smoke_validation"),
        "--test-data-path", str(exports / "smoke_test"),
        "--tokenizer-type", "HuggingFaceTokenizer",
        "--tokenizer-model", str(tokenizer_dir),
    ]
    assert fingerprint == _expected_fingerprint(root)


def test_explicit_megatron_args_win(tmp_path):
    root = _setup_smoke_root(tmp_path)
    merged, _fingerprint = run_matrix.resolve_dataset_megatron_args(
        "smoke", root, ["--data-path", "/custom/train", "--split", "90,5,5"]
    )
    assert "--data-path" in merged
    assert merged[merged.index("--data-path") + 1] == "/custom/train"
    assert merged.count("--data-path") == 1
    assert "90,5,5" in merged
    assert "80,10,10" not in merged
    assert "--tokenizer-model" in merged
    # An explicit --data-path is the blended source: Megatron forbids
    # split paths beside it, so none of the three path fills apply.
    assert "--train-data-path" not in merged
    assert "--valid-data-path" not in merged
    assert "--test-data-path" not in merged


def test_explicit_train_data_path_keeps_split_fills(tmp_path):
    root = _setup_smoke_root(tmp_path)
    merged, _fingerprint = run_matrix.resolve_dataset_megatron_args(
        "smoke", root, ["--train-data-path", "/custom/train"]
    )
    assert merged[merged.index("--train-data-path") + 1] == "/custom/train"
    assert merged.count("--train-data-path") == 1
    assert "--valid-data-path" in merged
    assert "--test-data-path" in merged


def test_explicit_split_without_blended_source_is_refused(tmp_path):
    root = _setup_smoke_root(tmp_path)
    with pytest.raises(SystemExit, match="does not apply to per-split"):
        run_matrix.resolve_dataset_megatron_args(
            "smoke", root, ["--split", "90,5,5"]
        )


def test_missing_smoke_files_fail_closed(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    with pytest.raises(SystemExit, match="Smoke dataset files missing"):
        run_matrix.resolve_dataset_megatron_args("smoke", root, [])


def test_fineweb_and_none_fill_nothing(tmp_path):
    root = _setup_smoke_root(tmp_path)
    assert run_matrix.resolve_dataset_megatron_args("fineweb", root, ["--x", "1"]) == (
        ["--x", "1"],
        None,
    )
    assert run_matrix.resolve_dataset_megatron_args(None, root, ["--x", "1"]) == (
        ["--x", "1"],
        None,
    )


def test_paper_smoke_refusal_via_main(tmp_path, monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_matrix.py", "--megatron-root", str(tmp_path / "m"),
         "--output-root", str(tmp_path / "out"),
         "--profile", "paper", "--dataset", "smoke"],
    )
    with pytest.raises(SystemExit, match="must not run on smoke data"):
        run_matrix.main()


def test_smoke_mock_refusal_via_main(tmp_path, monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_matrix.py", "--megatron-root", str(tmp_path / "m"),
         "--output-root", str(tmp_path / "out"), "--dataset", "smoke"],
    )
    with pytest.raises(SystemExit, match="requires --data-mode real"):
        run_matrix.main()


def test_dry_run_prints_filled_command(tmp_path, monkeypatch, capsys):
    root = _setup_smoke_root(tmp_path)
    megatron = _setup_megatron(tmp_path)
    monkeypatch.setattr(run_matrix, "git_value", _fake_git_value)
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_matrix.py", "--megatron-root", str(megatron),
         "--output-root", str(tmp_path / "out"),
         "--profile", "smoke", "--data-mode", "real",
         "--dataset", "smoke", "--data-root", str(root)],
    )
    assert run_matrix.main() == 0
    printed = capsys.readouterr().out
    assert f"--train-data-path {root}/exports/smoke_train" in printed
    assert f"--valid-data-path {root}/exports/smoke_validation" in printed
    assert f"--test-data-path {root}/exports/smoke_test" in printed
    assert "--split" not in printed
    assert f"--tokenizer-model {root}/smoke/tokenizer/smoke-wordlevel" in printed
    assert "Prepared 4 cells" in printed


def test_execute_records_computed_fingerprint(tmp_path, monkeypatch):
    root = _setup_smoke_root(tmp_path)
    megatron = _setup_megatron(tmp_path)
    out_root = tmp_path / "runs"
    monkeypatch.setattr(run_matrix, "git_value", _fake_git_value)
    monkeypatch.setattr(
        run_matrix, "ensure_megatron_compat_patch", lambda root: "0" * 64
    )
    monkeypatch.setattr(run_matrix, "preflight_dataset_helper", lambda root: None)
    monkeypatch.setitem(sys.modules, "torch", _torch_stub())
    monkeypatch.setattr(
        subprocess, "run",
        lambda *a, **k: subprocess.CompletedProcess(args=["fake"], returncode=0, stdout=""),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_matrix.py", "--megatron-root", str(megatron),
         "--output-root", str(out_root),
         "--profile", "smoke", "--data-mode", "real",
         "--dataset", "smoke", "--data-root", str(root),
         "--steps", "20", "--execute"],
    )
    assert run_matrix.main() == 0
    expected = _expected_fingerprint(root)
    run_dirs = sorted(d for d in out_root.iterdir() if d.is_dir())
    assert len(run_dirs) == 4
    for run_dir in run_dirs:
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["data_fingerprint"] == expected
        assert manifest["status"] == "completed"
    suite = json.loads((out_root / "suite_smoke.json").read_text(encoding="utf-8"))
    assert suite["data_fingerprint"] == expected
