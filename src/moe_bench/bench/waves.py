"""Step 6 run order, wave selection, and hard technical abort rules.

The sweep is executed in waves (execution order only; the science
block stays one seed paired across arms/capacities):

* Wave 0 — dev seed 999 pre-matrix gates (GPU smoke/calibration).
  Gate evidence is pending until it actually runs on GPU; nothing
  here records a pass.
* Wave 1 — seed 17 live mechanism gate: M2 unit, then M3, then M0, M1
  (each unit = 1 arm x 1 seed x all 4 capacities).
* Wave 2 — Phase 1 core completion: M0-M3 x seeds 23/42/101/202.
* Wave 3 — Phase 2 extension: M4/M6 x all 5 confirmatory seeds.

Anti-peeking (protocol.ANTI_PEEKING_STATEMENT, serialized into every
plan): once Wave 1 passes the technical gates, all 5 seeds run;
early-seed results never stop the sweep. Only the hard technical
abort rules in ``check_hard_abort`` may stop it.

This module is plan/selection data plus validators, not a runner.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from moe_bench.bench.protocol import (
    ANTI_PEEKING_STATEMENT,
    CAPACITY_CONDITIONS,
    CONFIRMATORY_SEEDS,
    DEV_SEED,
    PLAN_KIND_CONFIRMATORY,
    PLAN_KIND_DEV,
)
from moe_bench.data.errors import BenchError

__all__ = [
    "ANTI_PEEKING_STATEMENT",
    "WAVES",
    "Wave",
    "check_hard_abort",
    "execution_units",
    "wave_by_name",
    "wave_cells",
]

ALL_CAPACITIES: tuple[str, ...] = tuple(c.name for c in CAPACITY_CONDITIONS)


@dataclass(frozen=True)
class Wave:
    name: str
    plan_kind: str
    arms: tuple[str, ...]  # execution order
    seeds: tuple[int, ...]
    capacities: tuple[str, ...]
    purpose: str
    gates: tuple[str, ...]  # evidence required before/inside the wave

    @property
    def expected_cells(self) -> int:
        return len(self.arms) * len(self.seeds) * len(self.capacities)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "plan_kind": self.plan_kind,
            "arms": list(self.arms),
            "seeds": list(self.seeds),
            "capacities": list(self.capacities),
            "purpose": self.purpose,
            "gates": list(self.gates),
            "expected_cells": self.expected_cells,
        }


WAVES: tuple[Wave, ...] = (
    Wave(
        name="wave0_dev_gates",
        plan_kind=PLAN_KIND_DEV,
        arms=("M0", "M1", "M2", "M3", "M4", "M6"),
        seeds=(DEV_SEED,),
        capacities=ALL_CAPACITIES,
        purpose="pre-matrix GPU gates on the reserved dev seed only",
        gates=(
            "gpu_validation_winner_config",
            "skipped_iters_zero",
            "loss_mask_checked",
            "config_dump_d0_d8",
            "m1_aux_loss_wiring_smoke",
            "m4_qb_capacity_gate_smoke",
            "m6_signal_gain_calibration",
            "pairing_hash_checksum_parity",
            "eval_zero_bias_update_zero_telemetry_pollution",
        ),
    ),
    Wave(
        name="wave1_seed17_mechanism_gate",
        plan_kind=PLAN_KIND_CONFIRMATORY,
        arms=("M2", "M3", "M0", "M1"),  # execution order: M2, M3, M0, M1
        seeds=(17,),
        capacities=ALL_CAPACITIES,
        purpose="live mechanism gate before the remaining seeds",
        gates=(
            "disabled_m2_equals_m3_identity",
            "cf075_saturation_and_bias_divergence",
            "hard_abort_rules_pass",
        ),
    ),
    Wave(
        name="wave2_phase1_core",
        plan_kind=PLAN_KIND_CONFIRMATORY,
        arms=("M0", "M1", "M2", "M3"),
        seeds=tuple(s for s in CONFIRMATORY_SEEDS if s != 17),
        capacities=ALL_CAPACITIES,
        purpose="complete Phase 1 core (banks 80 runs with Wave 1)",
        gates=("hard_abort_rules_pass",),
    ),
    Wave(
        name="wave3_phase2_extension",
        plan_kind=PLAN_KIND_CONFIRMATORY,
        arms=("M4", "M6"),
        seeds=CONFIRMATORY_SEEDS,
        capacities=ALL_CAPACITIES,
        purpose="Phase 2 extension arms across all seeds (40 runs)",
        gates=("m4_m6_gate_evidence_passed", "hard_abort_rules_pass"),
    ),
)

_WAVE_BY_NAME = {wave.name: wave for wave in WAVES}


def wave_by_name(name: str) -> Wave:
    wave = _WAVE_BY_NAME.get(name) if isinstance(name, str) else None
    if wave is None:
        raise BenchError(
            f"unknown wave {name!r}; waves are {sorted(_WAVE_BY_NAME)}."
        )
    return wave


def _cell_key(cell: Any) -> tuple[str, str, int]:
    if isinstance(cell, Mapping):
        arm, capacity, seed = (
            cell.get("arm_id"),
            cell.get("capacity_name"),
            cell.get("seed"),
        )
    else:
        arm = getattr(cell, "arm_id", None)
        capacity = getattr(cell, "capacity_name", None)
        seed = getattr(cell, "seed", None)
    if not isinstance(arm, str) or not isinstance(capacity, str) or type(seed) is not int:
        raise BenchError(f"malformed plan cell: {cell!r}.")
    return arm, capacity, seed


def wave_cells(wave: Wave, cells: Sequence[Any]) -> list[Any]:
    """Select exactly this wave's cells from a plan, in execution order.

    Fail-closed: a missing cell, a duplicate, or a dev/confirmatory
    seed leak raises instead of silently running a subset. Cells
    outside the wave (other waves of the same plan) are ignored.
    """
    if not isinstance(wave, Wave):
        raise BenchError(f"wave must be a Wave; got {wave!r}.")
    wanted = {
        (arm, capacity, seed)
        for arm in wave.arms
        for capacity in wave.capacities
        for seed in wave.seeds
    }
    found: dict[tuple[str, str, int], Any] = {}
    for cell in cells:
        key = _cell_key(cell)
        if key not in wanted:
            continue
        if key in found:
            raise BenchError(f"duplicate plan cell for {key} in {wave.name}.")
        found[key] = cell
    missing = wanted - set(found)
    if missing:
        raise BenchError(
            f"{wave.name} is missing {len(missing)} plan cell(s): "
            f"{sorted(missing)}; refusing a partial wave selection."
        )
    return [
        found[(arm, capacity, seed)]
        for arm in wave.arms
        for seed in wave.seeds
        for capacity in wave.capacities
    ]


def execution_units(wave: Wave, cells: Sequence[Any]) -> list[dict]:
    """Group a wave into execution units: 1 arm x 1 seed x 4 capacities."""
    selected = wave_cells(wave, cells)
    units: list[dict] = []
    for arm in wave.arms:
        for seed in wave.seeds:
            unit_cells = [
                cell for cell in selected if _cell_key(cell)[0] == arm
                and _cell_key(cell)[2] == seed
            ]
            if len(unit_cells) != len(wave.capacities):
                raise BenchError(
                    f"execution unit {arm}/seed{seed} has "
                    f"{len(unit_cells)} cells, expected "
                    f"{len(wave.capacities)} (all capacities)."
                )
            units.append(
                {
                    "unit_id": f"{wave.name}-{arm}-seed{seed}",
                    "wave": wave.name,
                    "arm_id": arm,
                    "seed": seed,
                    "cells": unit_cells,
                }
            )
    return units


def check_hard_abort(records: Sequence[Mapping[str, Any]]) -> dict:
    """Hard technical abort rules over finished-run records.

    Each record must carry: arm_id, capacity_name, seed,
    skipped_iters (strict int), requested_total and
    expected_requested_total (strict ints; expected =
    global_batch x seq_len x top_k - pad, summed over the run),
    saturation_fraction (float in [0,1], required at cf 0.75), and
    identity_hash (hash of requested counts + bias trajectory,
    required for disabled M2/M3). Missing/malformed evidence raises:
    an unverifiable run never passes the gate silently.

    Aborts (BenchError) on any of: disabled M2 != M3 identity for a
    seed, skipped_iters > 0, requested sum mismatch, or no saturation
    at cf 0.75. Returns a pass summary otherwise.
    """
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise BenchError("hard-abort records must be a sequence of mappings.")
    if not records:
        raise BenchError("hard-abort check requires at least one run record.")
    violations: list[str] = []
    disabled_identity: dict[tuple[int, str], str] = {}
    seen: set[tuple[str, str, int]] = set()
    for record in records:
        if not isinstance(record, Mapping):
            raise BenchError(f"hard-abort record must be a mapping: {record!r}.")
        arm, capacity, seed = _cell_key(record)
        key = (arm, capacity, seed)
        if key in seen:
            raise BenchError(f"duplicate hard-abort record for {key}.")
        seen.add(key)
        skipped = record.get("skipped_iters")
        if type(skipped) is not int or skipped < 0:
            raise BenchError(
                f"{key}: skipped_iters must be a nonnegative strict int; "
                f"got {skipped!r}."
            )
        if skipped > 0:
            violations.append(f"{key}: skipped_iters={skipped} > 0")
        requested = record.get("requested_total")
        expected = record.get("expected_requested_total")
        for field_name, value in (
            ("requested_total", requested),
            ("expected_requested_total", expected),
        ):
            if type(value) is not int or value < 0:
                raise BenchError(
                    f"{key}: {field_name} must be a nonnegative strict "
                    f"int; got {value!r}."
                )
        if requested != expected:
            violations.append(
                f"{key}: requested sum {requested} != expected {expected} "
                "(global_batch x seq_len x top_k - pad)"
            )
        if capacity == "stress_075":
            saturation = record.get("saturation_fraction")
            if (
                type(saturation) not in (int, float)
                or not math.isfinite(saturation)
                or not 0.0 <= saturation <= 1.0
            ):
                raise BenchError(
                    f"{key}: saturation_fraction at cf 0.75 must be a "
                    f"finite float in [0, 1]; got {saturation!r}."
                )
            if saturation <= 0.0:
                violations.append(
                    f"{key}: no saturation at cf 0.75 "
                    "(saturation_fraction=0); the censored regime the "
                    "primary contrast needs is absent"
                )
        if capacity == "disabled" and arm in ("M2", "M3"):
            identity = record.get("identity_hash")
            if not isinstance(identity, str) or not identity:
                raise BenchError(
                    f"{key}: disabled M2/M3 identity_hash is required "
                    "for the no-drop identity gate."
                )
            disabled_identity[(seed, arm)] = identity
    for seed in sorted({seed for seed, _ in disabled_identity}):
        m2 = disabled_identity.get((seed, "M2"))
        m3 = disabled_identity.get((seed, "M3"))
        if m2 is None or m3 is None:
            raise BenchError(
                f"disabled identity gate for seed {seed} needs both M2 "
                "and M3 records; one-sided evidence cannot pass."
            )
        if m2 != m3:
            violations.append(
                f"seed {seed}: disabled M2 != M3 identity "
                f"({m2} != {m3}); with dropping disabled the admitted "
                "and requested controllers must be identical"
            )
    if violations:
        raise BenchError(
            "HARD ABORT: " + "; ".join(violations)
        )
    return {
        "status": "pass",
        "records_checked": len(records),
        "rules": [
            "disabled_m2_equals_m3_identity",
            "skipped_iters_zero",
            "requested_sum_matches_expected",
            "saturation_present_at_cf075",
        ],
        "anti_peeking": ANTI_PEEKING_STATEMENT,
    }
