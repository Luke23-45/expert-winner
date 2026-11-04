"""Score block storage: manifest round-trips and fail-closed loading."""

from __future__ import annotations

import numpy as np
import pytest

from moe_bench.data.errors import ReplayError
from moe_bench.replay.scores import (
    load_scores_manifest,
    iter_score_batches,
    write_scores_block,
)


def test_write_and_iterate_blocks(tmp_path):
    # write_scores_block returns the manifest, not the directory; the
    # scores directory is the tmp_path passed as its first argument.
    write_scores_block(
        tmp_path,
        "block_00.npz",
        np.random.default_rng(1).normal(size=(5, 10, 8)),
        source_id="s",
        description="d",
        top_k=2,
        protocol_name="p",
    )
    manifest = load_scores_manifest(tmp_path)
    assert manifest.total_steps == 5
    batches = list(iter_score_batches(tmp_path))
    assert [step for step, _ in batches] == list(range(5))
    assert batches[0][1].shape == (10, 8)


def test_second_block_appends_and_steps_continue(tmp_path):
    rng = np.random.default_rng(2)
    write_scores_block(
        tmp_path,
        "a.npz",
        rng.normal(size=(4, 6, 8)),
        source_id="s",
        description="d",
        top_k=2,
        protocol_name="p",
    )
    write_scores_block(
        tmp_path,
        "b.npz",
        rng.normal(size=(3, 6, 8)),
        source_id="s",
        description="d",
        top_k=2,
        protocol_name="p",
    )
    batches = list(iter_score_batches(tmp_path))
    assert [step for step, _ in batches] == list(range(7))


def test_blocks_are_immutable(tmp_path):
    write_scores_block(
        tmp_path,
        "a.npz",
        np.zeros((2, 4, 8)),
        source_id="s",
        description="d",
        top_k=2,
        protocol_name="p",
    )
    with pytest.raises(ReplayError, match="immutable"):
        write_scores_block(
            tmp_path,
            "a.npz",
            np.zeros((2, 4, 8)),
            source_id="s",
            description="d",
            top_k=2,
            protocol_name="p",
        )


def test_tampered_block_fails_closed(tmp_path):
    write_scores_block(
        tmp_path,
        "a.npz",
        np.ones((2, 4, 8)),
        source_id="s",
        description="d",
        top_k=2,
        protocol_name="p",
    )
    block = tmp_path / "blocks" / "a.npz"
    payload = block.read_bytes()
    block.write_bytes(payload[:-1] + bytes([payload[-1] ^ 0xFF]))
    with pytest.raises(ReplayError, match="hash changed"):
        list(iter_score_batches(tmp_path))


def test_bad_block_name_rejected(tmp_path):
    with pytest.raises(ReplayError, match="bare"):
        write_scores_block(
            tmp_path,
            "sub/dir.npz",
            np.zeros((1, 4, 8)),
            source_id="s",
            description="d",
            top_k=2,
            protocol_name="p",
        )


def test_missing_manifest_fails(tmp_path):
    with pytest.raises(ReplayError, match="no scores manifest"):
        load_scores_manifest(tmp_path)
