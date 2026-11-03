"""Track A replay runner: paired formal-controller arms over saved scores.

Both arms replay the SAME exogenous score batches (identical affinities in
the formal model); the only difference is the count signal feeding the gauge
update — pre-drop requests (R) for the ``requested`` arm, post-drop
admissions (A) for the ``admitted`` arm. This is the exact paired
construction of the theorem and of the benchmark protocol's primary
mechanism estimand (section 6): under identical inputs, trajectories differ
only through the controller.

Per layer×update records follow protocol section 9 ("Per layer × update
record"): pre-drop R, post-drop A, realized C, dropped J, pressure
before/after, saturation flags, and the derived requested-load TV. H1
condition strata are computed from pre-update counts on each arm's own
trajectory and aggregated in the analysis layer — never selected on
outcomes.

The theorem-aligned stress condition is expressed through
``capacity_factor``: the uniform integer capacity is ``floor(factor*K*T/E)``
and the *realized* ratio ``c = sum(C)/(K*T)`` is recorded explicitly
(section 5: capacity factor alone does not establish the theorem's
shortage regime).
"""

from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from moe_bench import __version__
from moe_bench.data import hashing, jsonlio
from moe_bench.data.errors import ReplayError
from moe_bench.data.jsonlio import incremental_jsonl_writer
from moe_bench.replay.dynamics import (
    canonical_admit,
    feedback_signal,
    pressured_scores,
    pressure_step,
    realized_capacity_ratio,
    requested_counts,
    topk_mask,
    tv_distance,
    uniform_capacity,
)
from moe_bench.replay.scores import (
    MANIFEST_FILENAME,
    iter_score_batches,
    load_scores_manifest,
)
from moe_bench.data.manifest import utc_now_iso

logger = logging.getLogger(__name__)

ARMS: tuple[str, ...] = ("requested", "admitted")
TELEMETRY_DIR_NAME = "telemetry"
REPLAY_MANIFEST_FILENAME = "replay_manifest.json"
SUMMARY_FILENAME = "summary.json"


@dataclass(frozen=True)
class ReplayParams:
    """Formal-update parameters (theorem notation, theorem.md conventions)."""

    top_k: int
    eta: float
    gamma: float
    delta: float
    capacity_factor: float

    def validate(self) -> None:
        if type(self.top_k) is not int or self.top_k < 1:
            raise ReplayError(f"top_k must be a positive integer, got {self.top_k!r}.")
        if self.eta <= 0:
            raise ReplayError(f"Require eta > 0, got {self.eta}.")
        if self.gamma <= 0:
            raise ReplayError(f"Require gamma > 0, got {self.gamma}.")
        if not (0.0 <= self.delta < 1.0):
            raise ReplayError(f"Require 0 <= delta < 1, got {self.delta}.")
        if self.capacity_factor <= 0:
            raise ReplayError(
                f"Require capacity_factor > 0, got {self.capacity_factor}."
            )

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def _validate_arms(arms: Sequence[str]) -> tuple[str, ...]:
    if not arms:
        raise ReplayError("at least one arm is required.")
    unknown = [arm for arm in arms if arm not in ARMS]
    if unknown:
        raise ReplayError(f"unknown arms {unknown}; expected {ARMS}.")
    ordered = tuple(arm for arm in ARMS if arm in arms)
    return ordered


def _telemetry_row(
    step: int,
    arm: str,
    requested: np.ndarray,
    admitted: np.ndarray,
    rejected: np.ndarray,
    capacity: np.ndarray,
    pressure_before: np.ndarray,
    pressure_after: np.ndarray,
    disagreement: float | None,
    top_k: int,
    tokens: int,
    mu: np.ndarray,
) -> dict:
    clipped = int((rejected > 0).sum())
    return {
        "step": step,
        "arm": arm,
        "requested_counts": [int(v) for v in requested],
        "admitted_counts": [int(v) for v in admitted],
        "rejected_counts": [int(v) for v in rejected],
        "capacity": [int(v) for v in capacity],
        "pressure_before": [float(v) for v in pressure_before],
        "pressure_after": [float(v) for v in pressure_after],
        "all_experts_saturated": bool((requested >= capacity).all()),
        "clipped_experts": clipped,
        "dropped_total": int(rejected.sum()),
        "tv_requested": tv_distance(requested, top_k, tokens, mu),
        "mask_disagreement_fraction": disagreement,
    }


def run_replay(
    scores_dir: Path,
    out_dir: Path,
    params: ReplayParams,
    *,
    arms: Sequence[str] = ARMS,
    max_steps: int | None = None,
    protocol_name: str = "moe-feedback-data-v1",
) -> dict:
    """Run the paired replay; returns the summary dict.

    The output directory is created fresh and refused if it exists: replay
    runs are immutable artifacts. Telemetry rows stream to
    ``telemetry/<arm>.jsonl``; ``replay_manifest.json`` (written last) is the
    completion marker.
    """
    params.validate()
    if max_steps is not None and max_steps < 1:
        raise ReplayError(
            f"max_steps must be a positive integer when set, got {max_steps}."
        )
    arm_tuple = _validate_arms(arms)
    manifest = load_scores_manifest(scores_dir)
    scores_manifest_path = scores_dir / MANIFEST_FILENAME
    scores_manifest_sha256 = hashing.sha256_file(scores_manifest_path)

    experts = manifest.experts
    tokens = manifest.tokens_per_batch
    top_k = params.top_k
    if not (1 <= top_k <= experts):
        raise ReplayError(
            f"params.top_k={params.top_k} is incompatible with E={experts}."
        )
    mu = np.full(experts, 1.0 / experts, dtype=np.float64)
    capacity = uniform_capacity(params.capacity_factor, top_k, tokens, experts)
    realized_c = realized_capacity_ratio(capacity, top_k, tokens)
    aggregate_shortage = top_k * tokens - int(capacity.sum())

    if out_dir.exists():
        raise ReplayError(
            f"replay output directory {out_dir} already exists; replay runs are "
            "immutable — choose a fresh directory."
        )
    out_dir.mkdir(parents=True)
    telemetry_dir = out_dir / TELEMETRY_DIR_NAME
    telemetry_dir.mkdir()

    pressures = {arm: np.zeros(experts, dtype=np.float64) for arm in arm_tuple}
    initial_requests: dict[str, np.ndarray] = {}
    first_change: dict[str, int | None] = {arm: None for arm in arm_tuple}
    tv_totals = {arm: 0.0 for arm in arm_tuple}
    saturated_steps = {arm: 0 for arm in arm_tuple}
    disagreement_total = 0.0
    steps_executed = 0

    writers = {
        arm: incremental_jsonl_writer(telemetry_dir / f"{arm}.jsonl")
        for arm in arm_tuple
    }
    try:
        for step, batch in iter_score_batches(scores_dir):
            if max_steps is not None and step >= max_steps:
                break
            masks: dict[str, np.ndarray] = {}
            counts: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
            for arm in arm_tuple:
                scores = pressured_scores(batch, pressures[arm], params.gamma)
                mask = topk_mask(scores, top_k)
                requested = requested_counts(mask)
                admitted, rejected = canonical_admit(requested, capacity)
                masks[arm] = mask
                counts[arm] = (requested, admitted, rejected)
                if arm not in initial_requests:
                    initial_requests[arm] = requested.copy()
                elif (
                    first_change[arm] is None
                    and not np.array_equal(requested, initial_requests[arm])
                ):
                    first_change[arm] = step

            disagreement: float | None = None
            if len(arm_tuple) == 2:
                first_mask, second_mask = (masks[arm] for arm in arm_tuple)
                disagreement = float(
                    (first_mask != second_mask).any(axis=1).mean()
                )
                disagreement_total += disagreement

            for arm in arm_tuple:
                requested, admitted, rejected = counts[arm]
                feedback = feedback_signal(
                    requested, admitted, top_k, tokens, mu, arm
                )
                pressure_before = pressures[arm]
                pressures[arm] = pressure_step(
                    pressure_before, feedback, params.eta, params.gamma, params.delta
                )
                writers[arm].write_row(
                    _telemetry_row(
                        step,
                        arm,
                        requested,
                        admitted,
                        rejected,
                        capacity,
                        pressure_before,
                        pressures[arm],
                        disagreement,
                        top_k,
                        tokens,
                        mu,
                    )
                )
                tv_totals[arm] += tv_distance(requested, top_k, tokens, mu)
                if bool((requested >= capacity).all()):
                    saturated_steps[arm] += 1
            steps_executed += 1
        for arm in arm_tuple:
            writers[arm].finish()
    except BaseException:
        for writer in writers.values():
            writer.abort()
        raise

    per_arm = {
        arm: {
            "steps": steps_executed,
            "time_mean_tv_requested": (
                tv_totals[arm] / steps_executed if steps_executed else None
            ),
            "fraction_steps_all_saturated": (
                saturated_steps[arm] / steps_executed if steps_executed else None
            ),
            "first_request_count_change": first_change[arm],
            "initial_requested_counts": [
                int(v) for v in initial_requests.get(arm, np.zeros(experts))
            ],
        }
        for arm in arm_tuple
    }
    summary = {
        "steps_executed": steps_executed,
        "replayed_all_available_steps": steps_executed == manifest.total_steps,
        "block_boundaries": [info.steps for info in manifest.files],
        "capacity": [int(v) for v in capacity],
        "realized_capacity_ratio": realized_c,
        "aggregate_capacity_shortage": aggregate_shortage,
        "experts": experts,
        "tokens_per_batch": tokens,
        "top_k": top_k,
        "mean_mask_disagreement_fraction": (
            disagreement_total / steps_executed if steps_executed and len(arm_tuple) == 2 else None
        ),
        "arms": per_arm,
    }

    replay_manifest = {
        "protocol_name": protocol_name,
        "moe_bench_version": __version__,
        "scores_manifest_sha256": scores_manifest_sha256,
        "scores_source_id": manifest.source_id,
        "scores_total_steps": manifest.total_steps,
        "params": params.to_dict(),
        "arms": list(arm_tuple),
        "max_steps": max_steps,
        "created_at_utc": utc_now_iso(),
    }
    jsonlio.write_json_atomic(out_dir / SUMMARY_FILENAME, summary)
    # Written last: its presence marks the run as complete.
    jsonlio.write_json_atomic(out_dir / REPLAY_MANIFEST_FILENAME, replay_manifest)
    logger.info(
        "replay complete: %d steps, arms=%s, realized c=%.4f",
        steps_executed,
        list(arm_tuple),
        realized_c,
    )
    return summary


def load_replay_manifest(run_dir: Path) -> dict:
    """Load the replay manifest; its absence means the run never completed."""
    path = run_dir / REPLAY_MANIFEST_FILENAME
    if not path.exists():
        raise ReplayError(
            f"no replay manifest at {path}; the run did not complete. Remove the "
            "directory and rerun."
        )
    return jsonlio.read_json(path)
