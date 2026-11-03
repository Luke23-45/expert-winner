"""Track A: formal-mechanism replay on saved router scores.

This package implements the clean-room Track A of the real-workload
benchmark protocol (section 2, table row "A. Formal-mechanism replay"): the
exact deterministic Top-K router, canonical per-expert capacity accounting,
and the formal gauge-pressure update from
``docs/central_claim/theorem.md`` and
``docs/formal_definitions/formal.md`` (sections 5 and 7), replayed over
saved score batches from a real source.

Boundary discipline: this is a mechanistic validation on real score
geometry. It is not a language-model training or quality claim, and the
Megatron signed-bias track (Track B) is a different controller and is never
merged into these results.
"""

from moe_bench.replay.analysis import analyze_replay_run
from moe_bench.replay.replay import ReplayParams, run_replay
from moe_bench.replay.scores import (
    SourceScoresManifest,
    iter_score_batches,
    load_scores_manifest,
    write_scores_block,
)

__all__ = [
    "ReplayParams",
    "SourceScoresManifest",
    "analyze_replay_run",
    "iter_score_batches",
    "load_scores_manifest",
    "run_replay",
    "write_scores_block",
]
