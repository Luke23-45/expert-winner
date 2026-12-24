"""Conference-standard MoE balance metrics and paired-seed inference.

Definitions (Step 1 spec, frozen 24 Dec 2026):

* Balance metrics are computed on REQUESTED (pre-drop) counts for every
  arm. Admitted counts at cf<1 are clipped at capacity and would
  artificially flatten apparent load; they are used only for drop rate
  and saturation, where clipping is the quantity of interest.
* ``requested_tv``: total variation distance of requested load shares
  from uniform 1/E, 0.5 * sum_e |r_e/sum(r) - 1/E|.
* ``requested_max_vio``: maximal violation (Wang et al., Loss-Free
  Balancing, arXiv:2408.15664), batch variant
  (max_e r_e - mean(r)) / mean(r); 0 is perfectly balanced.
* ``requested_min_vio``: (mean(r) - min_e r_e) / mean(r), the starved-
  expert counterpart reported by ID Balancing.
* ``requested_cv``: population std(r) / mean(r).
* ``utr`` / ``der``: fraction of experts below 25% / 1% of fair share
  mean(r) (under-trained / dead expert ratios, Hou & Yurtsever,
  arXiv:2611.09252 thresholds).
* ``drop_rate``: 1 - sum(admitted)/sum(requested).
* ``saturation_fraction``: fraction of experts with admitted >= capacity
  (undefined, hence None, when capacity is None / dropping disabled).
* ``bias_divergence``: L2 distance between two arms' bias vectors,
  averaged over matched (step, layer) rows in the window.

Window aggregates average per-(step, layer) metric values over the
inclusive step window. All inputs fail closed: empty windows, zero
totals, negative/NaN/inf counts, mismatched expert counts, duplicate
(step, layer) rows, and missing expected layers/steps raise BenchError.
No silent defaults anywhere.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence

import numpy as np

from moe_bench.data.errors import BenchError

BALANCE_METRICS = (
    "requested_tv",
    "requested_max_vio",
    "requested_min_vio",
    "requested_cv",
    "utr",
    "der",
)
SUPPORTING_METRICS = BALANCE_METRICS[1:] + (
    "drop_rate",
    "saturation_fraction",
    "bias_divergence",
    "bias_activity",
)


def _count_array(value: Sequence[float] | np.ndarray, where: str) -> np.ndarray:
    """Validate a count vector: 1-D, >=2 experts, finite, nonnegative, integral."""
    if value is None:
        raise BenchError(f"{where} is required; requested counts must be recorded for every arm.")
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 1 or array.size < 2:
        raise BenchError(f"{where} must be a 1-D vector of >=2 experts, got shape {array.shape}.")
    if not np.isfinite(array).all():
        raise BenchError(f"{where} contains NaN or inf.")
    if (array < 0).any():
        raise BenchError(f"{where} contains negative counts.")
    if not np.array_equal(array, np.floor(array)):
        raise BenchError(f"{where} contains non-integer counts.")
    if array.sum() <= 0:
        raise BenchError(f"{where} total is zero; balance metrics are undefined.")
    return array


def _bias_array(value: Sequence[float] | np.ndarray, where: str) -> np.ndarray:
    if value is None:
        raise BenchError(f"{where} is required.")
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 1 or array.size < 2:
        raise BenchError(f"{where} must be a 1-D vector of >=2 experts, got shape {array.shape}.")
    if not np.isfinite(array).all():
        raise BenchError(f"{where} contains NaN or inf.")
    return array


def balance_metrics(requested: Sequence[float] | np.ndarray) -> dict[str, float]:
    """All requested-count balance metrics for one (step, layer) row."""
    r = _count_array(requested, "requested_counts")
    mean = r.mean()
    shares = r / r.sum()
    return {
        "requested_tv": float(0.5 * np.abs(shares - 1.0 / r.size).sum()),
        "requested_max_vio": float((r.max() - mean) / mean),
        "requested_min_vio": float((mean - r.min()) / mean),
        "requested_cv": float(r.std(ddof=0) / mean),
        "utr": float((r < 0.25 * mean).mean()),
        "der": float((r < 0.01 * mean).mean()),
    }


def drop_rate(requested: Sequence[float], admitted: Sequence[float]) -> float:
    """Fraction of requested assignments dropped: 1 - sum(A)/sum(R)."""
    r = _count_array(requested, "requested_counts")
    a = _admitted_allow_zero(admitted)
    if a.shape != r.shape:
        raise BenchError(f"admitted/requested expert mismatch: {a.shape} vs {r.shape}.")
    if (a > r).any():
        raise BenchError("admitted counts exceed requested counts.")
    return float(1.0 - a.sum() / r.sum())


def _admitted_allow_zero(value: Sequence[float]) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 1 or array.size < 2 or not np.isfinite(array).all() or (array < 0).any():
        raise BenchError("admitted_counts is malformed.")
    if not np.array_equal(array, np.floor(array)):
        raise BenchError("admitted_counts contains non-integer counts.")
    return array


def saturation_fraction(
    admitted: Sequence[float], capacity: Sequence[float] | None
) -> float | None:
    """Fraction of experts at capacity; None when dropping is disabled."""
    if capacity is None:
        return None
    a = _admitted_allow_zero(admitted)
    c = _count_array(capacity, "capacity_counts")
    if a.shape != c.shape:
        raise BenchError(f"admitted/capacity expert mismatch: {a.shape} vs {c.shape}.")
    if (a > c).any():
        raise BenchError("admitted counts exceed capacity.")
    return float((a >= c).mean())


def _window_rows(
    rows: Sequence[Mapping],
    *,
    window_start: int,
    window_end: int,
    expected_layers: int | None,
    require_full_window: bool,
) -> list[Mapping]:
    if type(window_start) is not int or type(window_end) is not int:
        raise BenchError("evaluation window bounds must be integers.")
    if window_start < 1 or window_end < window_start:
        raise BenchError(f"invalid evaluation window [{window_start}, {window_end}].")
    selected: list[Mapping] = []
    seen: set[tuple[int, int]] = set()
    for row in rows:
        for key in ("step", "layer_id"):
            if key not in row or type(row[key]) is not int:
                raise BenchError(f"telemetry row missing integer {key!r}.")
        if not (window_start <= row["step"] <= window_end):
            continue
        identity = (row["step"], row["layer_id"])
        if identity in seen:
            raise BenchError(f"duplicate telemetry row at step {identity[0]} layer {identity[1]}.")
        seen.add(identity)
        selected.append(row)
    if not selected:
        raise BenchError(
            f"empty evaluation window [{window_start}, {window_end}]: no rows."
        )
    if expected_layers is not None:
        if type(expected_layers) is not int or expected_layers < 1:
            raise BenchError("expected_layers must be a positive integer.")
        layers = {row["layer_id"] for row in selected}
        if layers != set(range(expected_layers)):
            raise BenchError(
                f"telemetry layers {sorted(layers)} != expected 0..{expected_layers - 1}."
            )
        if require_full_window:
            steps = {row["step"] for row in selected}
            if steps != set(range(window_start, window_end + 1)):
                raise BenchError(
                    f"telemetry steps in window are incomplete: missing "
                    f"{sorted(set(range(window_start, window_end + 1)) - steps)}."
                )
            if len(selected) != expected_layers * (window_end - window_start + 1):
                raise BenchError("telemetry window grid is incomplete (missing step/layer rows).")
    return selected


def summarize_run_metrics(
    rows: Sequence[Mapping],
    *,
    window_start: int = 51,
    window_end: int = 100,
    expected_layers: int | None = None,
    require_full_window: bool = True,
) -> dict:
    """Window-averaged metrics for one run's telemetry rows.

    Balance metrics use requested counts (required on every row);
    drop_rate/saturation use admitted/capacity; bias_activity is the
    mean per-row L1 bias change. saturation_fraction is None only when
    every row has null capacity (dropping disabled); mixed capacity
    presence fails closed.
    """
    selected = _window_rows(
        rows,
        window_start=window_start,
        window_end=window_end,
        expected_layers=expected_layers,
        require_full_window=require_full_window,
    )
    totals: dict[str, float] = {name: 0.0 for name in BALANCE_METRICS}
    totals["drop_rate"] = 0.0
    totals["bias_activity"] = 0.0
    saturation_values: list[float] = []
    capacity_seen: set[bool] = set()
    experts: int | None = None
    for row in selected:
        for key in ("requested_counts", "admitted_counts", "capacity_counts",
                    "bias_before", "bias_after"):
            if key not in row:
                raise BenchError(f"telemetry row missing {key!r}.")
        requested = _count_array(row["requested_counts"], "requested_counts")
        if experts is None:
            experts = requested.size
        elif requested.size != experts:
            raise BenchError("mismatched expert counts across telemetry rows.")
        for name, value in balance_metrics(requested).items():
            totals[name] += value
        totals["drop_rate"] += drop_rate(requested, row["admitted_counts"])
        capacity_seen.add(row["capacity_counts"] is not None)
        sat = saturation_fraction(row["admitted_counts"], row["capacity_counts"])
        if sat is not None:
            saturation_values.append(sat)
        before = _bias_array(row["bias_before"], "bias_before")
        after = _bias_array(row["bias_after"], "bias_after")
        if before.shape != requested.shape or after.shape != requested.shape:
            raise BenchError("bias/expert count mismatch in telemetry row.")
        totals["bias_activity"] += float(np.abs(after - before).sum())
    if len(capacity_seen) > 1:
        raise BenchError("mixed null/non-null capacity within one run window.")
    n = len(selected)
    summary = {name: totals[name] / n for name in totals}
    summary["saturation_fraction"] = (
        float(np.mean(saturation_values)) if saturation_values else None
    )
    summary["window"] = [window_start, window_end]
    summary["rows"] = n
    return summary


def bias_divergence(
    rows_a: Sequence[Mapping],
    rows_b: Sequence[Mapping],
    *,
    window_start: int = 51,
    window_end: int = 100,
    expected_layers: int | None = None,
) -> float:
    """Mean L2 distance between bias_after vectors on matched (step, layer)."""
    def indexed(rows: Sequence[Mapping]) -> dict[tuple[int, int], np.ndarray]:
        selected = _window_rows(
            rows, window_start=window_start, window_end=window_end,
            expected_layers=expected_layers, require_full_window=True,
        )
        out = {}
        for row in selected:
            if "bias_after" not in row:
                raise BenchError("telemetry row missing 'bias_after'.")
            out[(row["step"], row["layer_id"])] = _bias_array(row["bias_after"], "bias_after")
        return out

    a, b = indexed(rows_a), indexed(rows_b)
    if set(a) != set(b):
        raise BenchError("bias_divergence requires identical (step, layer) grids for both arms.")
    distances = []
    for key in sorted(a):
        if a[key].shape != b[key].shape:
            raise BenchError("bias expert-count mismatch between arms.")
        distances.append(float(np.linalg.norm(a[key] - b[key])))
    return float(np.mean(distances))


# ---------------------------------------------------------------------------
# paired-seed inference (no scipy: t CDF via regularized incomplete beta)
# ---------------------------------------------------------------------------

def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (Numerical Recipes)."""
    max_iter, eps, fpmin = 200, 3e-14, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _regularized_beta(x: float, a: float, b: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_cdf(t: float, df: int) -> float:
    """CDF of Student's t distribution (exact relation to incomplete beta)."""
    if type(df) is not int or df < 1:
        raise BenchError("degrees of freedom must be a positive integer.")
    if not math.isfinite(t):
        raise BenchError("t statistic must be finite.")
    x = df / (df + t * t)
    ib = _regularized_beta(x, df / 2.0, 0.5)
    return 1.0 - 0.5 * ib if t >= 0 else 0.5 * ib


def _student_t_ppf(probability: float, df: int) -> float:
    """Inverse t CDF by bisection on student_t_cdf (monotone, fail-closed)."""
    if not (0.0 < probability < 1.0):
        raise BenchError("probability must lie in (0, 1).")
    lo, hi = -1.0, 1.0
    while student_t_cdf(lo, df) > probability:
        lo *= 2.0
    while student_t_cdf(hi, df) < probability:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if student_t_cdf(mid, df) < probability:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _diffs(values: Sequence[float]) -> np.ndarray:
    diffs = np.asarray(list(values), dtype=np.float64)
    if diffs.ndim != 1 or diffs.size < 2:
        raise BenchError("paired inference requires at least 2 paired differences.")
    if not np.isfinite(diffs).all():
        raise BenchError("paired differences contain NaN or inf.")
    return diffs


def paired_t_test(differences: Sequence[float]) -> dict:
    """Paired t-test on per-seed differences; H1 direction is mean > 0."""
    diffs = _diffs(differences)
    n = diffs.size
    mean = float(diffs.mean())
    std = float(diffs.std(ddof=1))
    if std == 0.0:
        raise BenchError("paired differences have zero variance; t-test undefined.")
    se = std / math.sqrt(n)
    t_stat = mean / se
    df = n - 1
    p_two = 2.0 * (1.0 - student_t_cdf(abs(t_stat), df))
    p_one = 1.0 - student_t_cdf(t_stat, df)
    crit = _student_t_ppf(0.975, df)
    return {
        "n": int(n),
        "mean": mean,
        "std": std,
        "t_statistic": float(t_stat),
        "df": int(df),
        "p_one_sided_greater": float(p_one),
        "p_two_sided": float(min(1.0, p_two)),
        "ci_95": [mean - crit * se, mean + crit * se],
    }


def exact_sign_permutation(differences: Sequence[float]) -> dict:
    """Exact sign-flip permutation test over all 2^n sign assignments.

    Zero differences are rejected: they make sign assignments degenerate
    and must be handled by a declared rule, not silently.
    """
    diffs = _diffs(differences)
    if (diffs == 0).any():
        raise BenchError("exact sign permutation rejects zero differences.")
    if diffs.size > 24:
        raise BenchError("exact sign permutation is limited to n <= 24 (2^n enumeration).")
    observed = float(diffs.mean())
    means = [
        float(np.dot(signs, diffs) / diffs.size)
        for signs in itertools.product((1.0, -1.0), repeat=diffs.size)
    ]
    total = len(means)
    return {
        "n": int(diffs.size),
        "observed_mean": observed,
        "p_one_sided_greater": sum(m >= observed for m in means) / total,
        "p_two_sided": sum(abs(m) >= abs(observed) for m in means) / total,
        "assignments": total,
    }


def paired_bootstrap_ci(
    differences: Sequence[float], *, replicates: int, seed: int
) -> dict:
    """Percentile bootstrap CI for the mean paired difference (seed-level)."""
    diffs = _diffs(differences)
    if type(replicates) is not int or replicates < 1:
        raise BenchError("bootstrap replicates must be a positive integer.")
    if type(seed) is not int or seed < 0:
        raise BenchError("bootstrap seed must be a nonnegative integer.")
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, diffs.size, size=(replicates, diffs.size))
    means = diffs[draws].mean(axis=1)
    lower, upper = np.percentile(means, [2.5, 97.5])
    return {
        "mean": float(diffs.mean()),
        "ci_95": [float(lower), float(upper)],
        "replicates": replicates,
        "seed": seed,
    }


def holm_bonferroni(pvalues: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values, returned in input order."""
    values = list(pvalues)
    for value in values:
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise BenchError("p-values must be numeric.")
        if not math.isfinite(value) or not (0.0 <= value <= 1.0):
            raise BenchError(f"p-value out of [0, 1]: {value!r}.")
    ordered = sorted(range(len(values)), key=lambda i: values[i])
    m = len(values)
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, index in enumerate(ordered):
        running_max = max(running_max, min(1.0, (m - rank) * values[index]))
        adjusted[index] = running_max
    return adjusted


def primary_contrast_inference(
    differences: Sequence[float], *, bootstrap_replicates: int, bootstrap_seed: int
) -> dict:
    """All pre-registered primary tests together (t, permutation, bootstrap).

    Raises BenchError when any test is undefined (n < 2, zero
    variance, zero differences); callers surface that as an explicit
    ``not_computable`` status rather than omitting inference.
    """
    t_test = paired_t_test(differences)
    permutation = exact_sign_permutation(differences)
    return {
        "status": "ok",
        # Step 5 freeze: single confirmatory test, directional
        # H1: mean(d_s) > 0 at alpha 0.05, unadjusted. Reject flags
        # are the one-sided p-values against that alpha, nothing else.
        "alpha": 0.05,
        "hypothesis": "mean_d_greater_than_zero",
        "directional": True,
        "multiplicity": "single_confirmatory_unadjusted",
        "reject_h0_paired_t": t_test["p_one_sided_greater"] < 0.05,
        "reject_h0_exact_permutation": (
            permutation["p_one_sided_greater"] < 0.05
        ),
        "paired_t": t_test,
        "exact_permutation": permutation,
        "bootstrap": paired_bootstrap_ci(
            differences, replicates=bootstrap_replicates, seed=bootstrap_seed
        ),
    }
