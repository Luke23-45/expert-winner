"""Versioned per-rank routing telemetry for the training runs.

Schema for the "per layer × update record" of benchmark protocol section 9:
the pre-drop request vector R, post-drop admitted vector A, realized
capacity C, dropped vector J, the controller's bias state before/after, and
the derived saturation flags — recorded rank-locally, one JSONL file per
rank, with strict row validation.

Discipline enforced here (protocol sections 9 and 13.2):

* counts are stored exactly as recorded; normalized views are derived
  offline, never at write time;
* the writer adds no collective: global views are reconstructed by summing
  rank files offline (:func:`aggregate_rank_rows`), which is only valid
  because the controlled bias update is global-scope by protocol;
* the writer is synchronous with OS buffering and an explicit bounded
  buffer — backpressure is applied by flushing when the buffer exceeds
  ``max_buffered_rows`` rather than allowing unbounded host-memory growth.
  A background-queue writer is an optimization deferred to the adapter
  phase and must preserve this schema;
* every row is validated against the mass-balance invariants
  (``sum(R) = K * batch_tokens``, ``A = min(R, C)`` elementwise bounds,
  ``J = R - A``) so a mis-wired adapter fails at write time, not in the
  analysis;
* schema v3 rows record ``capacity_rows``: the token-row count of every
  router call accumulated into the row, IN CALL ORDER and INCLUDING
  padding rows. ``batch_tokens`` counts only valid (non-padding)
  tokens, while the pinned capacity formula is evaluated per call on
  all rows presented to the router, so the exact accumulated capacity
  ``sum_i ceil(factor * K * capacity_rows[i] / experts)`` is only
  verifiable offline from this basis (microbatch partitioning and
  padding both change the per-call ceil). ``layer_id`` is 0-indexed
  (the adapter normalizes Megatron's 1-indexed ``layer_number``).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, Iterator, Mapping, Sequence

import numpy as np

from moe_bench.data import jsonlio
from moe_bench.data.errors import BenchError
from moe_bench.data.jsonlio import incremental_jsonl_writer

logger = logging.getLogger(__name__)

TELEMETRY_SCHEMA_VERSION = 3
SUPPORTED_TELEMETRY_SCHEMA_VERSIONS = frozenset({1, 2, TELEMETRY_SCHEMA_VERSION})
TELEMETRY_DIR_NAME = "telemetry"
CONTROLLER_INPUTS = (
    "requested",
    "admitted",
    "none",
    "aux_loss",
    "score_margin",
    "integral_derivative",
)
SCOPES = ("global", "local")


def _count_vector(value, experts: int, where: str) -> np.ndarray:
    # Strict integers only: np.asarray(..., dtype=int64) would silently
    # truncate 1.5 -> 1 and parse "1" -> 1, laundering malformed rows
    # (e.g. hand-edited JSONL read back by the analyzer) into valid
    # counts. Bools are not counts either.
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "iu":
            raise BenchError(f"{where} must contain strict integers.")
        array = value.astype(np.int64)
    elif isinstance(value, (list, tuple)):
        if any(type(item) is not int for item in value):
            raise BenchError(f"{where} must contain strict integers.")
        array = np.asarray(value, dtype=np.int64)
    else:
        raise BenchError(f"{where} must be a list of {experts} integers.")
    if array.shape != (experts,):
        raise BenchError(
            f"{where} must have {experts} entries, got shape {array.shape}."
        )
    if (array < 0).any():
        raise BenchError(f"{where} must be nonnegative.")
    return array


def _bias_vector(value, experts: int, where: str) -> np.ndarray:
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "fiu":
            raise BenchError(f"{where} must contain finite numbers.")
        array = value.astype(np.float64)
    elif isinstance(value, (list, tuple)):
        if any(type(item) not in (int, float) for item in value):
            raise BenchError(f"{where} must contain finite numbers.")
        array = np.asarray(value, dtype=np.float64)
    else:
        raise BenchError(f"{where} must be a list of {experts} numbers.")
    if array.shape != (experts,):
        raise BenchError(
            f"{where} must have {experts} entries, got shape {array.shape}."
        )
    if not np.isfinite(array).all():
        raise BenchError(f"{where} must be finite.")
    return array


def validate_record(row: Mapping, *, experts: int, top_k: int) -> None:
    """Enforce the schema and the mass-balance invariants on one row.

    Raises :class:`BenchError` on the first violation with a specific
    message; the writer calls this on every row before it hits disk.

    Two row kinds exist. Requested-arm rows record the pre-drop vector R, so
    the exact per-expert clipping ``J = R - A`` is known. Admitted-arm rows
    deliberately carry ``requested_counts = null`` — the deployed system
    does not observe pre-drop counts, which is the experimental subject —
    and their ``dropped_total`` is still exact through conservation
    (``sum(R) = K * batch_tokens`` holds unconditionally, so
    ``dropped = K * batch_tokens - sum(A)``); their saturation flags are the
    observed at-capacity proxies (``A == C`` / ``A >= C``), which the
    analysis layer reports with that caveat.

    Capacity is nullable: no-drop rows (capacity dropping disabled) carry
    ``capacity_counts = null`` — no per-expert capacity is enforced — and the
    schema then REQUIRES the H4 no-drop identity (``requested == admitted``
    when R is recorded) and ``dropped_total == 0``. A violated identity is
    therefore a schema violation at write time, not an offline finding.
    """
    for required in (
        "schema_version", "run_id", "seed", "arm", "step", "layer_id",
        "scope", "controller_input", "batch_tokens", "top_k", "experts",
        "requested_counts", "admitted_counts", "capacity_counts",
        "rejected_counts", "bias_before", "bias_after",
        "dropped_total", "clipped_experts", "all_experts_saturated",
    ):
        if required not in row:
            raise BenchError(f"telemetry row missing {required!r}.")
    schema_version = row["schema_version"]
    if type(schema_version) is not int or schema_version not in SUPPORTED_TELEMETRY_SCHEMA_VERSIONS:
        raise BenchError(
            f"telemetry schema version {schema_version!r} != "
            f"one of {sorted(SUPPORTED_TELEMETRY_SCHEMA_VERSIONS)}."
        )
    if schema_version >= 2:
        if "controller_metrics" not in row:
            raise BenchError("schema version 2 telemetry requires controller_metrics.")
        if row["controller_metrics"] is not None and not isinstance(
            row["controller_metrics"], Mapping
        ):
            raise BenchError("controller_metrics must be an object or null.")
    if schema_version >= 3 and "capacity_rows" not in row:
        raise BenchError(
            "schema version 3 telemetry requires capacity_rows (the "
            "per-router-call token-row basis, including padding)."
        )
    if "capacity_rows" in row:
        capacity_rows = row["capacity_rows"]
        if (
            not isinstance(capacity_rows, (list, tuple))
            or not capacity_rows
            or any(type(v) is not int or v < 0 for v in capacity_rows)
        ):
            raise BenchError(
                "capacity_rows must be a non-empty list of nonnegative "
                "strict integers (token rows per router call, including "
                "padding, in call order)."
            )
    if type(experts) is not int or type(top_k) is not int or experts < 1 or top_k < 1:
        raise BenchError("run geometry experts/top_k must be positive integers.")
    if (
        type(row["experts"]) is not int
        or type(row["top_k"]) is not int
        or row["experts"] != experts
        or row["top_k"] != top_k
    ):
        raise BenchError("row geometry disagrees with the run geometry.")
    for field in ("dropped_total", "clipped_experts"):
        if type(row[field]) is not int or row[field] < 0:
            raise BenchError(f"{field} must be a nonnegative integer.")
    if type(row["all_experts_saturated"]) is not bool:
        raise BenchError("all_experts_saturated must be a boolean.")
    if row["controller_input"] not in CONTROLLER_INPUTS:
        raise BenchError(f"unknown controller_input {row['controller_input']!r}.")
    if row["scope"] not in SCOPES:
        raise BenchError(f"unknown scope {row['scope']!r}.")
    if type(row["step"]) is not int or row["step"] < 0:
        raise BenchError("step must be a nonnegative integer.")
    if type(row["layer_id"]) is not int or row["layer_id"] < 0:
        raise BenchError("layer_id must be a nonnegative integer.")
    if type(row["batch_tokens"]) is not int or row["batch_tokens"] < 0:
        raise BenchError("batch_tokens must be a nonnegative integer.")
    if "capacity_rows" in row and sum(row["capacity_rows"]) < row["batch_tokens"]:
        raise BenchError(
            "capacity_rows total (rows including padding) must be at "
            "least batch_tokens (valid tokens only); got "
            f"sum(capacity_rows)={sum(row['capacity_rows'])} < "
            f"batch_tokens={row['batch_tokens']}."
        )

    admitted = _count_vector(row["admitted_counts"], experts, "admitted_counts")
    if row["capacity_counts"] is None:
        # No-drop row: nothing is ever rejected, and with a recorded request
        # vector the H4 identity is mandatory. The conservation law still
        # binds: dropped == K*batch - sum(A) must be zero, i.e. the admitted
        # mass must equal the offered mass exactly.
        conservation_dropped = top_k * row["batch_tokens"] - int(admitted.sum())
        if int(row["dropped_total"]) != 0 or conservation_dropped != 0:
            raise BenchError(
                "no-drop rows (null capacity) must record dropped_total == 0 "
                f"with sum(A) == K*batch_tokens (got dropped_total="
                f"{row['dropped_total']}, K*batch_tokens - sum(A) = "
                f"{conservation_dropped})."
            )
        if int(row["clipped_experts"]) != 0:
            raise BenchError("no-drop rows (null capacity) cannot have clipping.")
        if bool(row["all_experts_saturated"]):
            raise BenchError(
                "no-drop rows (null capacity) must not claim saturation: no "
                "capacity is enforced, so the flag is undefined and false."
            )
        if row["requested_counts"] is not None:
            requested = _count_vector(
                row["requested_counts"], experts, "requested_counts"
            )
            if not np.array_equal(requested, admitted):
                raise BenchError(
                    "no-drop identity violated: requested counts differ from "
                    "admitted counts under null capacity."
                )
        if row["rejected_counts"] is not None:
            raise BenchError("no-drop rows (null capacity) have no rejections.")
        _bias_vector(row["bias_before"], experts, "bias_before")
        _bias_vector(row["bias_after"], experts, "bias_after")
        return

    capacity = _count_vector(row["capacity_counts"], experts, "capacity_counts")
    if (admitted > capacity).any():
        raise BenchError("admitted counts exceed capacity.")
    _bias_vector(row["bias_before"], experts, "bias_before")
    _bias_vector(row["bias_after"], experts, "bias_after")

    dropped_total = top_k * row["batch_tokens"] - int(admitted.sum())
    if row["requested_counts"] is None:
        if row["rejected_counts"] is not None:
            raise BenchError(
                "rows without a requested vector must not claim per-expert rejections."
            )
        if int(row["dropped_total"]) != dropped_total:
            raise BenchError(
                "dropped_total must equal K*batch_tokens - sum(A) "
                f"({dropped_total})."
            )
        if int(row["clipped_experts"]) != int((admitted == capacity).sum()):
            raise BenchError(
                "clipped_experts must count the at-capacity coordinates when the "
                "requested vector is not recorded."
            )
        if bool(row["all_experts_saturated"]) != bool((admitted >= capacity).all()):
            raise BenchError(
                "all_experts_saturated must reflect the at-capacity proxy when "
                "the requested vector is not recorded."
            )
        return

    requested = _count_vector(row["requested_counts"], experts, "requested_counts")
    if int(requested.sum()) != top_k * row["batch_tokens"]:
        raise BenchError(
            f"mass conservation violated: sum(R)={int(requested.sum())} != "
            f"K*batch_tokens={top_k * row['batch_tokens']}."
        )
    if (admitted > requested).any():
        raise BenchError("admitted counts exceed requested counts.")
    rejected = _count_vector(row["rejected_counts"], experts, "rejected_counts")
    if not np.array_equal(rejected, requested - admitted):
        raise BenchError("rejected counts must equal R - A elementwise.")
    if int(row["dropped_total"]) != dropped_total:
        raise BenchError(
            "dropped_total must equal K*batch_tokens - sum(A) "
            f"({dropped_total}); the conservation law makes this exact for "
            "both row kinds."
        )
    if int(row["clipped_experts"]) != int((rejected > 0).sum()):
        raise BenchError("clipped_experts disagrees with the rejected vector.")
    if bool(row["all_experts_saturated"]) != bool((requested >= capacity).all()):
        raise BenchError("all_experts_saturated disagrees with R and C.")


def make_record(
    *,
    run_id: str,
    seed: int,
    arm: str,
    step: int,
    layer_id: int,
    scope: str,
    controller_input: str,
    batch_tokens: int,
    top_k: int,
    requested: Sequence[int] | None,
    admitted: Sequence[int],
    capacity: Sequence[int] | None,
    bias_before: Sequence[float],
    bias_after: Sequence[float],
    capacity_rows: Sequence[int],
    controller_metrics: Mapping | None = None,
) -> dict:
    """Build one validated telemetry row, deriving the redundant fields.

    ``requested=None`` marks an admitted-arm row (no per-expert pre-drop
    vector is observed there). ``capacity=None`` marks a no-drop row, where
    the schema enforces the H4 identity (``requested == admitted``) and
    ``dropped_total == 0``. The derived fields are computed here and
    re-validated, so the writer can never emit a row whose derived fields
    disagree with its counts.

    ``capacity_rows`` is REQUIRED (no default): the token-row count of
    each router call accumulated into this row, in call order, including
    padding rows. It is the exact basis of the pinned per-call capacity
    formula; deriving it from ``batch_tokens`` would silently assume a
    single padding-free call, which is exactly the assumption schema v3
    exists to remove. Callers representing a single padding-free call
    pass ``[batch_tokens]`` explicitly. ``layer_id`` is 0-indexed.
    """
    experts = len(admitted)
    admitted_array = _count_vector(admitted, experts, "admitted")
    if len(bias_before) != experts or len(bias_after) != experts:
        raise BenchError("bias vectors must have one entry per expert.")
    if controller_metrics is not None and not isinstance(controller_metrics, Mapping):
        raise BenchError("controller_metrics must be an object or null.")
    if capacity is None:
        capacity_counts = None
        rejected = None
        dropped_total = top_k * batch_tokens - int(admitted_array.sum())
        clipped = 0
        saturated = False
        requested_rows = (
            None if requested is None else [int(v) for v in requested]
        )
    else:
        capacity_array = _count_vector(capacity, experts, "capacity")
        capacity_counts = [int(v) for v in capacity_array]
        if requested is None:
            rejected = None
            dropped_total = top_k * batch_tokens - int(admitted_array.sum())
            clipped = int((admitted_array == capacity_array).sum())
            saturated = bool((admitted_array >= capacity_array).all())
            requested_rows = None
        else:
            requested_array = _count_vector(requested, experts, "requested")
            rejected = (requested_array - admitted_array).tolist()
            dropped_total = int(sum(rejected))
            clipped = int(sum(1 for v in rejected if v > 0))
            saturated = bool((requested_array >= capacity_array).all())
            requested_rows = [int(v) for v in requested_array]
    row = {
        "schema_version": TELEMETRY_SCHEMA_VERSION,
        "run_id": run_id,
        "seed": seed,
        "arm": arm,
        "step": step,
        "layer_id": layer_id,
        "scope": scope,
        "controller_input": controller_input,
        "batch_tokens": batch_tokens,
        "top_k": top_k,
        "experts": experts,
        "requested_counts": requested_rows,
        "admitted_counts": [int(v) for v in admitted_array],
        "capacity_counts": capacity_counts,
        "capacity_rows": (
            list(capacity_rows)
            if isinstance(capacity_rows, (list, tuple))
            else capacity_rows
        ),
        "rejected_counts": rejected,
        "bias_before": [float(v) for v in bias_before],
        "bias_after": [float(v) for v in bias_after],
        "controller_metrics": (
            None if controller_metrics is None else dict(controller_metrics)
        ),
        "dropped_total": dropped_total,
        "clipped_experts": clipped,
        "all_experts_saturated": saturated,
    }
    validate_record(row, experts=experts, top_k=top_k)
    return row


class RoutingTelemetryWriter:
    """Per-rank JSONL writer with schema enforcement and a flush cadence.

    The writer is bound to the run geometry (``experts``, ``top_k``) and
    validates EVERY row against the schema and the mass-balance invariants
    before it reaches disk, so a mis-wired adapter fails at write time.
    Writes go through the OS-buffered file handle (no unbounded Python-side
    buffer by construction) with an explicit
    :func:`~moe_bench.data.jsonlio.incremental_jsonl_writer.flush` every
    ``flush_every_rows`` rows. The file is atomically completed by
    :meth:`finish`; a crash before that leaves no finished telemetry file,
    and downstream loaders fail closed on its absence.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        experts: int,
        top_k: int,
        flush_every_rows: int = 256,
    ) -> None:
        if flush_every_rows < 1:
            raise BenchError("flush_every_rows must be positive.")
        self._path = Path(path)
        self._experts = experts
        self._top_k = top_k
        self._flush_every_rows = flush_every_rows
        self._writer = incremental_jsonl_writer(self._path)
        self._since_flush = 0
        self.rows_written = 0

    def write(self, row: Mapping) -> None:
        validate_record(row, experts=self._experts, top_k=self._top_k)
        self._writer.write_row(row)
        self.rows_written += 1
        self._since_flush += 1
        if self._since_flush >= self._flush_every_rows:
            self._writer.flush()
            self._since_flush = 0

    def finish(self) -> None:
        self._writer.finish()


def iter_telemetry(path: str | Path) -> Iterator[dict]:
    """Strictly iterate a telemetry JSONL file (schema version checked)."""
    for row in jsonlio.iter_jsonl(path):
        schema_version = row.get("schema_version")
        if (
            type(schema_version) is not int
            or schema_version not in SUPPORTED_TELEMETRY_SCHEMA_VERSIONS
        ):
            raise BenchError(
                f"telemetry file {path} has schema version "
                f"{schema_version!r}; supported versions are "
                f"{sorted(SUPPORTED_TELEMETRY_SCHEMA_VERSIONS)}."
            )
        yield row


def aggregate_rank_rows(
    rows_by_rank: Mapping[int, Iterable[Mapping]], *, experts: int
) -> Iterator[dict]:
    """Reconstruct global views by summing rank-local counts per (step, layer).

    Valid only for global-scope updates whose per-rank count vectors sum to
    the global histogram (the controlled configuration). Rows are grouped
    by (step, layer_id); each group must contain every rank exactly once.
    """
    groups: dict[tuple[int, int], dict[int, Mapping]] = {}
    for rank, rows in rows_by_rank.items():
        for row in rows:
            key = (row["step"], row["layer_id"])
            group = groups.setdefault(key, {})
            if rank in group:
                raise BenchError(
                    f"rank {rank} contributed twice at step {key[0]} layer {key[1]}."
                )
            group[rank] = row
    expected_ranks = set().union(*(set(group) for group in groups.values())) if groups else set()
    for (step, layer_id), group in sorted(groups.items()):
        if set(group) != expected_ranks:
            raise BenchError(
                f"rank sets differ across steps: step {step} layer {layer_id} has "
                f"{sorted(group)} of the expected {sorted(expected_ranks)}; a rank "
                "stream is incomplete."
            )
        if not group:
            continue
        first = next(iter(group.values()))
        requested_global: list[int] | None = [0] * experts
        capacity_global: list[int] | None = [0] * experts
        admitted = np.zeros(experts, dtype=np.int64)
        for row in group.values():
            if row["scope"] != "global":
                raise BenchError(
                    "aggregate_rank_rows is only valid for global-scope updates."
                )
            if row["requested_counts"] is None:
                requested_global = None  # admitted-arm rows carry no R
            elif requested_global is not None:
                requested_global = (
                    np.asarray(requested_global, dtype=np.int64)
                    + np.asarray(row["requested_counts"], dtype=np.int64)
                ).tolist()
            if row["capacity_counts"] is None:
                capacity_global = None  # no-drop rows carry no capacity
            elif capacity_global is not None:
                capacity_global = (
                    np.asarray(capacity_global, dtype=np.int64)
                    + np.asarray(row["capacity_counts"], dtype=np.int64)
                ).tolist()
            admitted += np.asarray(row["admitted_counts"], dtype=np.int64)
        yield {
            "step": step,
            "layer_id": layer_id,
            "ranks": sorted(group),
            "requested_counts_global": requested_global,
            "admitted_counts_global": admitted.tolist(),
            "capacity_counts_global": capacity_global,
            "batch_tokens": first["batch_tokens"],
            "top_k": first["top_k"],
            "arm": first["arm"],
            "seed": first["seed"],
        }
