"""Exact formal gauge primitives for the Track A replay (clean-room).

These functions transcribe the formal model one-to-one from
``docs/formal_definitions/formal.md`` (sections 1, 2, 3 and 7) and
``docs/central_claim/theorem.md``:

* pressured scores ``s_{t,e}(q) = a_{t,e} - gamma * q_e`` (gamma > 0);
* hard Top-K selection with a fixed deterministic tie rule: stable
  descending sort, lower expert index wins ties (the same documented rule as
  the archived simulator; never ``torch.topk``/``np.argsort`` default
  ordering);
* requested counts ``R`` with the conservation law ``sum(R) = K*T``;
* canonical per-expert admission ``A_e = min(R_e, C_e)``, ``J = R - A``;
* the canonical nonnegative gauge representative
  ``Pi_g(z) = z - min(z)`` (NOT ReLU, NOT Euclidean projection);
* the gauge-quotient update ``q+ = Pi_g((1 - delta) q + eta * gamma * eps)``;
* the two feedback signals ``eps^R = R/(KT) - mu`` and
  ``eps^A = A/(KT) - mu``.

Everything is float64 numpy and pure: no state, no I/O, no framework. The
replay runner composes exactly these primitives, so the theorem's
assumptions map onto code without reinterpretation.
"""

from __future__ import annotations

import numpy as np

from moe_bench.data.errors import ReplayError


def pressured_scores(
    affinity: np.ndarray, pressure: np.ndarray, gamma: float
) -> np.ndarray:
    """``s_{t,e} = a_{t,e} - gamma * q_e`` for a (T, E) affinity batch."""
    if gamma <= 0:
        raise ReplayError(f"Require gamma > 0, got {gamma}.")
    return affinity.astype(np.float64, copy=True) - gamma * pressure.astype(np.float64)


def topk_mask(scores: np.ndarray, top_k: int) -> np.ndarray:
    """Boolean (T, E) mask with exactly ``top_k`` True entries per row.

    Tie rule: stable descending sort; among equal scores the lower expert
    index is selected first (stable sort preserves the original ascending
    index order within ties).
    """
    if scores.ndim != 2:
        raise ReplayError(f"scores must be (T, E), got shape {scores.shape}.")
    experts = scores.shape[1]
    if not (1 <= top_k <= experts):
        raise ReplayError(f"Require 1 <= K <= E, got K={top_k}, E={experts}.")
    order = np.argsort(-scores, axis=1, kind="stable")
    mask = np.zeros(scores.shape, dtype=bool)
    np.put_along_axis(mask, order[:, :top_k], True, axis=1)
    return mask


def requested_counts(mask: np.ndarray) -> np.ndarray:
    """``R_e = sum_t 1{e in I_t}`` as int64; sums to K*T by construction."""
    return mask.sum(axis=0).astype(np.int64)


def canonical_admit(
    requested: np.ndarray, capacity: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``A = min(R, C)``, ``J = R - A`` (canonical per-expert clipping)."""
    if requested.shape != capacity.shape:
        raise ReplayError(
            f"requested/capacity shape mismatch: {requested.shape} vs {capacity.shape}."
        )
    admitted = np.minimum(requested, capacity).astype(np.int64)
    rejected = (requested - admitted).astype(np.int64)
    return admitted, rejected


def gauge_project(z: np.ndarray) -> np.ndarray:
    """``Pi_g(z) = z - min(z)``: canonical nonnegative gauge representative."""
    return z - z.min()


def pressure_step(
    pressure: np.ndarray,
    feedback: np.ndarray,
    eta: float,
    gamma: float,
    delta: float,
) -> np.ndarray:
    """``q+ = Pi_g((1 - delta) q + eta * gamma * eps)`` in float64."""
    if eta <= 0:
        raise ReplayError(f"Require eta > 0, got {eta}.")
    if not (0.0 <= delta < 1.0):
        raise ReplayError(f"Require 0 <= delta < 1, got {delta}.")
    z = (1.0 - delta) * pressure.astype(np.float64) + eta * gamma * feedback.astype(
        np.float64
    )
    return gauge_project(z)


def feedback_signal(
    requested: np.ndarray,
    admitted: np.ndarray,
    top_k: int,
    tokens: int,
    mu: np.ndarray,
    arm: str,
) -> np.ndarray:
    """The arm's feedback vector: (R)/(K*T) - mu or (A)/(K*T) - mu."""
    kt = float(top_k * tokens)
    if arm == "requested":
        return requested.astype(np.float64) / kt - mu
    if arm == "admitted":
        return admitted.astype(np.float64) / kt - mu
    raise ReplayError(f"unknown replay arm {arm!r}; expected 'requested' or 'admitted'.")


def tv_distance(counts: np.ndarray, top_k: int, tokens: int, mu: np.ndarray) -> float:
    """``0.5 * ||counts/(K*T) - mu||_1`` — requested-load deviation from target."""
    kt = float(top_k * tokens)
    deviation = counts.astype(np.float64) / kt - mu
    return float(0.5 * np.abs(deviation).sum())


def uniform_capacity(
    capacity_factor: float, top_k: int, tokens: int, experts: int
) -> np.ndarray:
    """Uniform integer capacity ``C_e = floor(factor * K*T / E)``.

    Capacity factor is not the theorem's realized ratio ``c = E*C/(K*T)``:
    rounding changes it. The runner records the realized value alongside.
    """
    if capacity_factor <= 0:
        raise ReplayError(f"Require capacity_factor > 0, got {capacity_factor}.")
    nominal = capacity_factor * (top_k * tokens) / experts
    value = int(np.floor(nominal))
    if value < 0:
        raise ReplayError("uniform capacity rounded negative; check the factor.")
    return np.full(experts, value, dtype=np.int64)


def realized_capacity_ratio(
    capacity: np.ndarray, top_k: int, tokens: int
) -> float:
    """``c = sum_e C_e / (K*T)`` — the theorem's realized uniform ratio."""
    return float(capacity.astype(np.float64).sum() / (top_k * tokens))
