"""Fixtures for the Track A replay test suite.

Deterministic synthetic scores with the theorem-aligned geometry: four
token groups strongly prefer their expert pair, so with equal group sizes
and a shortage capacity factor every expert is saturated at zero pressure
(the theorem regime), while a generous capacity factor produces the no-drop
regime where both arms must be identical.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from moe_bench.replay import ReplayParams, run_replay
from moe_bench.replay.scores import write_scores_block

EXPERTS = 8
TOP_K = 2
TOKENS = 44
# Unequal group sizes: the smallest pair still exceeds the shortage capacity
# (global saturation holds) while the requested load starts imbalanced, so
# the requested arm has a nonzero signal. Equal groups would freeze BOTH
# arms (the archived central-claim protocol rejected such profiles for the
# same reason).
GROUP_SIZES = (16, 12, 9, 7)
STEPS_PER_BLOCK = 30
N_BLOCKS = 2
NOISE_SCALE = 0.1
OFFSET_FIRST = 2.0
OFFSET_SECOND = 0.8  # still far above the noise, so pair selection is stable
FIXED_ETA = 0.5  # eta*gamma large enough that the requested arm diverts within ~10 steps


def make_scores(tmp_path: Path, *, n_blocks: int = N_BLOCKS) -> Path:
    scores_dir = tmp_path / "scores"
    rng = np.random.default_rng(7)
    for block in range(n_blocks):
        scores = np.empty((STEPS_PER_BLOCK, TOKENS, EXPERTS), dtype=np.float64)
        for step in range(STEPS_PER_BLOCK):
            batch = rng.normal(0.0, NOISE_SCALE, size=(TOKENS, EXPERTS))
            start = 0
            for group, size in enumerate(GROUP_SIZES):
                rows = slice(start, start + size)
                batch[rows, 2 * group] += OFFSET_FIRST
                batch[rows, 2 * group + 1] += OFFSET_SECOND
                start += size
            scores[step] = batch
        write_scores_block(
            scores_dir,
            f"block_{block:02d}.npz",
            scores,
            source_id="fixture-synthetic-scores",
            description="paired-group synthetic router scores for replay tests",
            top_k=TOP_K,
            protocol_name="moe-feedback-data-v1",
            provenance={"generator": "tests fixture", "noise_scale": str(NOISE_SCALE)},
        )
    return scores_dir


@pytest.fixture(scope="package")
def scores_dir(tmp_path_factory):
    return make_scores(tmp_path_factory.mktemp("replay-scores"))


@pytest.fixture(scope="package")
def stress_run(scores_dir, tmp_path_factory):
    """Global-saturation shortage run (theorem regime), both arms."""
    out = tmp_path_factory.mktemp("replay-runs") / "stress"
    params = ReplayParams(
        top_k=TOP_K, eta=FIXED_ETA, gamma=1.0, delta=0.0, capacity_factor=0.5
    )
    summary = run_replay(scores_dir, out, params)
    return out, summary


@pytest.fixture(scope="package")
def generous_run(scores_dir, tmp_path_factory):
    """No-drop control run: capacity exceeds every expert's request count."""
    out = tmp_path_factory.mktemp("replay-runs") / "generous"
    params = ReplayParams(
        top_k=TOP_K, eta=FIXED_ETA, gamma=1.0, delta=0.0, capacity_factor=8.0
    )
    summary = run_replay(scores_dir, out, params)
    return out, summary
