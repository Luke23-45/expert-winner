"""Compatibility + SDPA patches: provenance constants and fail-closed checkout state."""

from __future__ import annotations

import subprocess

import pytest

from moe_bench.bench.adapters.patch import (
    COMBINED_PATCH_SHA256,
    PATCHED_RELATIVE_PATH,
    PATCHED_RELATIVE_PATHS,
    PATCH_SHA256,
    SDPA_PATCHED_RELATIVE_PATH,
    SDPA_PATCH_SHA256,
    apply_patch,
    combined_patch_bytes,
    patch_bytes,
    sdpa_patch_bytes,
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
    (repo / "megatron" / "core" / "transformer" / "dot_product_attention.py").write_text(
        "class DotProductAttention:\n    pass\n", encoding="utf-8"
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    return repo


def test_vendored_patches_match_pinned_digests():
    assert hashing.sha256_bytes(sdpa_patch_bytes()) == SDPA_PATCH_SHA256
    assert b"MOE_SDPA" in sdpa_patch_bytes()
    assert b"EFFICIENT_ATTENTION" in sdpa_patch_bytes()
    assert hashing.sha256_bytes(patch_bytes()) == PATCH_SHA256
    assert b"output = output + output_bias" in patch_bytes()
    assert b"megatron/core/transformer/mlp.py" in patch_bytes()
    assert hashing.sha256_bytes(combined_patch_bytes()) == COMBINED_PATCH_SHA256
    assert combined_patch_bytes() == sdpa_patch_bytes() + patch_bytes()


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


def test_patched_path_constants_match_patch_headers():
    assert SDPA_PATCHED_RELATIVE_PATH in sdpa_patch_bytes().decode("utf-8")
    assert (
        SDPA_PATCHED_RELATIVE_PATH
        == "megatron/core/transformer/dot_product_attention.py"
    )
    assert PATCHED_RELATIVE_PATH in patch_bytes().decode("utf-8")
    assert PATCHED_RELATIVE_PATH == "megatron/core/transformer/mlp.py"
    assert PATCHED_RELATIVE_PATHS == (
        SDPA_PATCHED_RELATIVE_PATH,
        PATCHED_RELATIVE_PATH,
    )


def test_verify_rejects_mlp_only_and_sdpa_only_states(pinned_like_repo, monkeypatch):
    import moe_bench.bench.adapters.patch as patch_mod

    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(pinned_like_repo),
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    monkeypatch.setattr(patch_mod, "PINNED_MEGATRON_COMMIT", head)

    # MLP only -> rejected (SDPA missing)
    (pinned_like_repo / PATCHED_RELATIVE_PATH).write_text(
        "class MLP:\n    modified = True\n", encoding="utf-8"
    )
    with pytest.raises(BenchError, match="must contain exactly"):
        verify_checkout(pinned_like_repo)

    # SDPA only -> rejected (MLP missing)
    _git(pinned_like_repo, "checkout", "--", PATCHED_RELATIVE_PATH)
    (pinned_like_repo / SDPA_PATCHED_RELATIVE_PATH).write_text(
        "class DotProductAttention:\n    modified = True\n", encoding="utf-8"
    )
    with pytest.raises(BenchError, match="must contain exactly"):
        verify_checkout(pinned_like_repo)

    # Both modified, wrong diff -> rejected
    (pinned_like_repo / PATCHED_RELATIVE_PATH).write_text(
        "class MLP:\n    modified = True\n", encoding="utf-8"
    )
    with pytest.raises(BenchError, match="does not equal the pinned patch bytes"):
        verify_checkout(pinned_like_repo)
