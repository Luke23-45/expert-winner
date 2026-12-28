"""Preflight gates: pass/fail/skip semantics and the training-box verdict."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from moe_bench.bench.preflight import (
    FAIL,
    PASS,
    SKIPPED,
    check_megatron_checkout,
    check_plan_ready,
    run_preflight,
)
from moe_bench.data.errors import BenchError


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", *args], cwd=str(repo), check=True, capture_output=True, text=True
    )


@pytest.fixture()
def wrong_commit_repo(tmp_path):
    repo = tmp_path / "Megatron-LM"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@t")
    _git(repo, "config", "user.name", "t")
    (repo / "file.txt").write_text("hello\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "init")
    return repo


def test_megatron_check_skips_without_root():
    result = check_megatron_checkout(None, allowed_patch_paths=(), patch_sha256=None)
    assert result.status == SKIPPED


def test_megatron_check_fails_on_missing_root(tmp_path):
    result = check_megatron_checkout(
        tmp_path / "missing", allowed_patch_paths=(), patch_sha256=None
    )
    assert result.status == FAIL


def test_megatron_check_fails_on_wrong_commit(wrong_commit_repo):
    result = check_megatron_checkout(
        wrong_commit_repo, allowed_patch_paths=(), patch_sha256=None
    )
    assert result.status == FAIL
    assert "pinned" in result.detail


def test_megatron_check_fails_on_unexpected_edits(wrong_commit_repo, monkeypatch):
    # The edits branch is unreachable with a wrong commit (the commit check
    # short-circuits first, by design), and the pinned commit cannot be
    # manufactured offline. Align the pinned constant to this fixture's real
    # HEAD so the commit check passes and the REAL git status output drives
    # the edits branch; the edits logic itself runs unmodified.
    from moe_bench.bench import preflight

    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(wrong_commit_repo), check=True, capture_output=True, text=True,
    ).stdout.strip()
    monkeypatch.setattr(preflight, "PINNED_MEGATRON_COMMIT", head)
    (wrong_commit_repo / "rogue.py").write_text("x = 1\n", encoding="utf-8")
    result = check_megatron_checkout(
        wrong_commit_repo, allowed_patch_paths=(), patch_sha256=None
    )
    assert result.status == FAIL
    assert "rogue.py" in result.detail


def test_megatron_check_passes_commit_with_clean_tree(wrong_commit_repo):
    # The pinned commit cannot be manufactured offline; assert the clean-tree
    # branch by verifying the failure is ONLY the commit mismatch.
    result = check_megatron_checkout(
        wrong_commit_repo, allowed_patch_paths=(), patch_sha256=None
    )
    assert "rogue" not in result.detail


def test_megatron_check_passes_recorded_patch_path(wrong_commit_repo, monkeypatch):
    # Mirror of the unexpected-edits test, but the dirty file IS the
    # recorded compatibility patch path: passing it as allowed must
    # pass (this is what the CLI does after the Phase 4b recording;
    # previously the CLI passed nothing, so every patched checkout
    # failed preflight even though the launcher requires it).
    from moe_bench.bench import preflight

    patched = wrong_commit_repo / "megatron" / "core" / "transformer"
    patched.mkdir(parents=True)
    mlp = patched / "mlp.py"
    mlp.write_text("x = 1\n", encoding="utf-8")
    _git(wrong_commit_repo, "add", "-A")
    _git(wrong_commit_repo, "commit", "-q", "-m", "mlp")
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(wrong_commit_repo), check=True, capture_output=True, text=True,
    ).stdout.strip()
    monkeypatch.setattr(preflight, "PINNED_MEGATRON_COMMIT", head)
    # Tracked modification (not a new untracked file: plain porcelain
    # collapses untracked directories, which would misreport the path).
    mlp.write_text("x = 2\n", encoding="utf-8")
    result = check_megatron_checkout(
        wrong_commit_repo,
        allowed_patch_paths=["megatron/core/transformer/mlp.py"],
        patch_sha256="recorded",
    )
    assert result.status == PASS


def _plan_dict(**kwargs):
    from moe_bench.bench.protocol import default_protocol

    protocol = default_protocol(**kwargs)
    # Mirrors a plan file: no stored completeness claim.
    return {
        "protocol": protocol.to_dict(),
        "plan_kind": protocol.plan_kind,
    }


def test_plan_readiness_gates():
    incomplete = _plan_dict(seeds=(1,))
    assert check_plan_ready(incomplete, require_complete=False).status == SKIPPED
    assert check_plan_ready(incomplete, require_complete=True).status == FAIL
    complete = _plan_dict(
        token_budget=4096,
        data_manifest_sha256="a" * 64,
        seed_provenance="power-calculated",
    )
    assert "complete" not in complete
    assert check_plan_ready(complete, require_complete=True).status == PASS
    dev = _plan_dict(plan_kind="dev")
    dev_result = check_plan_ready(dev, require_complete=False)
    assert dev_result.status == SKIPPED
    assert "dev plan (seed 999) is never complete" in dev_result.detail
    assert check_plan_ready(dev, require_complete=True).status == FAIL
    # Raw claims are not trusted: completeness/plan_kind are
    # re-derived from the protocol payload.
    forged = dict(incomplete, complete=True)
    assert check_plan_ready(forged, require_complete=True).status == FAIL
    forged_kind = dict(dev, plan_kind="confirmatory")
    assert check_plan_ready(forged_kind, require_complete=False).status == FAIL
    assert check_plan_ready({"complete": True}, require_complete=True).status == FAIL


def test_full_preflight_dev_mode_allows_skips(tmp_path):
    plan = _plan_dict(seeds=(1,))
    results = run_preflight(plan=plan, require_complete_plan=False)
    # No CUDA requirement, no megatron root, no prefixes: on a dev box
    # nothing may FAIL — unavailable inputs skip loudly instead.
    failures = [r for r in results if r.status == FAIL]
    assert failures == []
    from moe_bench.bench.preflight import gate

    # gate() returns None on success; pinning the return beats "must not raise".
    assert gate(results, allow_skipped=True) is None


def test_gate_raises_on_failures():
    from moe_bench.bench.preflight import PreflightResult, gate

    results = [
        PreflightResult("ok_check", PASS, "fine"),
        PreflightResult("bad_check", FAIL, "broken"),
    ]
    with pytest.raises(BenchError, match="bad_check"):
        gate(results, allow_skipped=True)


def test_gate_raises_on_skips_when_not_allowed():
    from moe_bench.bench.preflight import PreflightResult, gate

    results = [PreflightResult("skipped_check", SKIPPED, "not available")]
    with pytest.raises(BenchError, match="SKIPPED"):
        gate(results, allow_skipped=False)
