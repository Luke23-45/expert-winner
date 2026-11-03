"""Compatibility patch: provenance constants and fail-closed checkout state."""

from __future__ import annotations

import subprocess

import pytest

from moe_bench.bench.adapters.patch import (
    PATCHED_RELATIVE_PATH,
    PATCH_SHA256,
    apply_patch,
    patch_bytes,
    verify_checkout,
)
from moe_bench.data import hashing
from moe_bench.data.errors import BenchError


def _git(repo, *args: str) -> None:
    subprocess.run(
        ["git", *args], cwd=str(repo), check=True, capture_output=True, text=True
    )


@pytest.fixture()
def pinned_like_repo(tmp_path):
    """A git repo whose HEAD is NOT the pinned commit (it cannot be
    manufactured offline); used to assert the guard order and messages."""
    repo = tmp_path / "Megatron-LM"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@t")
    _git(repo, "config", "user.name", "t")
    (repo / "megatron" / "core" / "transformer").mkdir(parents=True)
    (repo / "megatron" / "core" / "transformer" / "mlp.py").write_text(
        "class MLP:\n    pass\n", encoding="utf-8"
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    return repo


def test_vendored_patch_matches_its_pinned_digest():
    assert hashing.sha256_bytes(patch_bytes()) == PATCH_SHA256
    assert b"output = output + output_bias" in patch_bytes()
    assert b"megatron/core/transformer/mlp.py" in patch_bytes()


def test_verify_rejects_a_non_pinned_head(pinned_like_repo):
    with pytest.raises(BenchError, match="pins"):
        verify_checkout(pinned_like_repo)


def test_verify_rejects_unexpected_edits_even_before_commit_match(pinned_like_repo):
    # The commit guard fires first by design; the point of this test is that
    # a rogue edit can NEVER sneak past the verifier.
    (pinned_like_repo / "rogue.py").write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(BenchError):
        verify_checkout(pinned_like_repo)


def test_apply_refuses_a_non_pinned_checkout(pinned_like_repo):
    with pytest.raises(BenchError, match="refusing to apply"):
        apply_patch(pinned_like_repo)


def test_apply_refuses_a_dirty_checkout(pinned_like_repo):
    (pinned_like_repo / "dirty.txt").write_text("x\n", encoding="utf-8")
    with pytest.raises(BenchError, match="dirty"):
        apply_patch(pinned_like_repo)


def test_patched_path_constant_matches_the_patch_header():
    assert PATCHED_RELATIVE_PATH in patch_bytes().decode("utf-8")
    assert PATCHED_RELATIVE_PATH == "megatron/core/transformer/mlp.py"
