"""D8 pairing hashes: first-batch hash + initial-weight checksum.

A seed is a joint initialization + data-order replicate (protocol D8):
every arm and capacity condition paired within a seed must start from the
same initial weights and see the same first batch. These utilities make
that checkable instead of assumed:

* :func:`hash_first_batch` hashes the first training microbatch as the
  adapter observes it — the router logits (plus padding mask) at the
  first MoE router call, before any controller update. At that point the
  expert bias is zero in every arm and the aux loss has not touched the
  forward pass, so identical init + identical data order give identical
  logits in every arm/capacity, and any init or data-order divergence
  changes the hash. It verifies the first microbatch only; later
  data-order identity rests on the shared seed/sampler contract.
* :func:`hash_initial_weights` checksums named parameters (never
  buffers: arm-specific buffers such as M6's previous-error state or
  M4's histogram legitimately differ in presence across arms, while the
  parameter set must not). The adapter captures it at the first
  finalize boundary, before the first optimizer step, when parameters
  are still at their initial values.
* :func:`check_pairing_parity` is the analysis-side gate: per seed (and
  rank, since sharded first-batch logits are rank-local), every arm and
  capacity must report identical hashes, or it raises.

Hashing is domain-separated and length-framed SHA-256 over canonical
(name, dtype, shape, raw little-endian bytes) entries sorted by name, so
dict ordering never matters and entry boundaries cannot be forged by
concatenation. CPU-testable: tensors, numpy arrays, nested sequences,
and bytes are all accepted without importing torch or numpy here.
"""

from __future__ import annotations

import hashlib
import json
import struct
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from moe_bench.data.errors import BenchError

PAIRING_FILENAME_PREFIX = "pairing_rank"
FIRST_BATCH_HASH_FIELD = "first_batch_hash"
INITIAL_WEIGHT_CHECKSUM_FIELD = "initial_weight_checksum"
_HASH_FIELDS = (FIRST_BATCH_HASH_FIELD, INITIAL_WEIGHT_CHECKSUM_FIELD)
_HEX = frozenset("0123456789abcdef")
# Exported scope statement: analysis must carry it so the first-batch
# hash is never read as whole-run data-order verification.
PAIRING_SCOPE = (
    "first training microbatch only (first router logits + padding mask) "
    "and initial named-parameter checksum; later data-order identity "
    "rests on the shared seed/sampler contract and is NOT verified by "
    "these hashes"
)


def _frame(hasher: Any, payload: bytes) -> None:
    hasher.update(struct.pack("<Q", len(payload)))
    hasher.update(payload)


def _tensor_bytes(value: Any) -> tuple[str, tuple[int, ...], bytes] | None:
    """(dtype, shape, raw bytes) for torch tensors / numpy arrays, else None."""
    # Torch tensor (duck-typed; no torch import in this module).
    if hasattr(value, "detach") and hasattr(value, "untyped_storage"):
        tensor = value.detach().cpu().contiguous()
        # Never bytes(tensor.untyped_storage()): UntypedStorage iteration
        # is Python-level per byte (~0.24 MB/s measured), so hashing a
        # model-sized parameter set stalls the first finalize boundary
        # for tens of minutes. NumPy exposes the contiguous buffer
        # directly; bf16 (no NumPy dtype) goes through a uint8 view.
        try:
            raw = tensor.numpy().tobytes()
        except (TypeError, RuntimeError):
            import torch

            raw = tensor.view(torch.uint8).numpy().tobytes()
        return (
            str(tensor.dtype).removeprefix("torch."),
            tuple(int(dim) for dim in tensor.shape),
            raw,
        )
    # Numpy array.
    if hasattr(value, "tobytes") and hasattr(value, "dtype") and hasattr(value, "shape"):
        array = value
        if hasattr(array, "flags") and not array.flags["C_CONTIGUOUS"]:
            array = array.copy(order="C")
        return str(array.dtype), tuple(int(dim) for dim in array.shape), array.tobytes()
    return None


def _canonical_entry(value: Any) -> tuple[str, tuple[int, ...], bytes]:
    tensor = _tensor_bytes(value)
    if tensor is not None:
        return tensor
    if isinstance(value, (bytes, bytearray)):
        return "bytes", (len(value),), bytes(value)
    if isinstance(value, bool) or value is None:
        raise BenchError(f"pairing hash entries must be numeric/bytes, got {value!r}.")
    if isinstance(value, int):
        return "int64", (), struct.pack("<q", value)
    if isinstance(value, float):
        return "float64", (), struct.pack("<d", value)
    if isinstance(value, Sequence) and not isinstance(value, str):
        # Injective canonicalization: the nested structure must be a
        # rectangular tensor shape — every branch at a given depth has
        # the same length and leaves occur only at the deepest level.
        # Without this, [1, [2]] and [[1], [2]] would flatten to the
        # same (shape, values) pair and collide.
        def walk(item: Any) -> tuple[tuple[int, ...], list[Any]]:
            if isinstance(item, Sequence) and not isinstance(
                item, (str, bytes, bytearray)
            ):
                if len(item) == 0:
                    return (0,), []
                child_shapes = []
                flat: list[Any] = []
                for child in item:
                    child_shape, child_flat = walk(child)
                    child_shapes.append(child_shape)
                    flat.extend(child_flat)
                if any(shape != child_shapes[0] for shape in child_shapes):
                    raise BenchError(
                        "pairing hash sequences must be rectangular "
                        "(uniform nesting depth and branch lengths)."
                    )
                return (len(item), *child_shapes[0]), flat
            return (), [item]

        shape_tuple, flat = walk(value)
        shape = list(shape_tuple)
        if not flat:
            return "empty", tuple(shape), b""
        if all(isinstance(item, bool) for item in flat):
            return "bool", tuple(shape), bytes(1 if item else 0 for item in flat)
        if all(isinstance(item, int) and not isinstance(item, bool) for item in flat):
            return (
                "int64",
                tuple(shape),
                b"".join(struct.pack("<q", item) for item in flat),
            )
        if all(
            isinstance(item, (int, float)) and not isinstance(item, bool)
            for item in flat
        ):
            return (
                "float64",
                tuple(shape),
                b"".join(struct.pack("<d", float(item)) for item in flat),
            )
        raise BenchError("pairing hash sequences must contain numbers or booleans.")
    raise BenchError(f"unsupported pairing hash entry type: {type(value).__name__}.")


def _hash_named_entries(domain: str, entries: Mapping[str, Any]) -> str:
    if not entries:
        raise BenchError(f"{domain} hash requires at least one named entry.")
    hasher = hashlib.sha256()
    _frame(hasher, domain.encode("utf-8"))
    for name in sorted(entries):
        if not isinstance(name, str) or not name:
            raise BenchError("pairing hash entry names must be non-empty strings.")
        dtype, shape, raw = _canonical_entry(entries[name])
        _frame(hasher, name.encode("utf-8"))
        _frame(hasher, dtype.encode("utf-8"))
        _frame(hasher, ",".join(str(dim) for dim in shape).encode("utf-8"))
        _frame(hasher, raw)
    return hasher.hexdigest()


def hash_first_batch(batch: Mapping[str, Any]) -> str:
    """Hash the first training microbatch (adapter: first router logits)."""
    return _hash_named_entries("moe-bench-first-batch-v1", batch)


def hash_initial_weights(named_parameters: Mapping[str, Any]) -> str:
    """Checksum initial named parameters (buffers excluded by the caller)."""
    return _hash_named_entries("moe-bench-initial-weights-v1", named_parameters)


def pairing_record(
    *,
    run_id: str,
    seed: int,
    rank: int,
    first_batch_hash: str,
    initial_weight_checksum: str,
) -> dict:
    """One rank-local pairing record as written by the adapter."""
    record = {
        "run_id": run_id,
        "seed": seed,
        "rank": rank,
        FIRST_BATCH_HASH_FIELD: first_batch_hash,
        INITIAL_WEIGHT_CHECKSUM_FIELD: initial_weight_checksum,
    }
    _validate_record(record)
    return record


def _validate_record(record: Mapping[str, Any]) -> None:
    for field in ("run_id", "seed", "rank", *_HASH_FIELDS):
        if field not in record:
            raise BenchError(f"pairing record missing {field!r}.")
    if not isinstance(record["run_id"], str) or not record["run_id"]:
        raise BenchError("pairing record run_id must be a non-empty string.")
    for field in ("seed", "rank"):
        if type(record[field]) is not int or record[field] < 0:
            raise BenchError(f"pairing record {field} must be a nonnegative integer.")
    for field in _HASH_FIELDS:
        value = record[field]
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(char not in _HEX for char in value)
        ):
            raise BenchError(
                f"pairing record {field} must be a lowercase sha256 hex digest."
            )


def _strict_equal(left: Any, right: Any) -> bool:
    """Type-strict deep equality: ``True != 1`` and ``1.0 != 1`` here.

    Plain ``==`` would treat an existing record whose seed/rank was
    rewritten as ``true``/``1.0`` as identical to the integer record,
    silently accepting a tampered write-once file.
    """
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            _strict_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(
            _strict_equal(a, b) for a, b in zip(left, right)
        )
    return left == right


def write_pairing_record(path: Path, record: Mapping[str, Any]) -> bool:
    """Write a pairing record write-once; refuse to overwrite a differing one.

    Returns True when the record was newly written, False when an
    identical record already existed (a resume that reproduces the same
    first batch / initial weights). A differing existing record means
    the resumed process did not start from the paired initial state —
    overwriting it would erase that evidence, so it raises instead.
    """
    _validate_record(record)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(dict(record), indent=2, sort_keys=True) + "\n"
    try:
        with path.open("x", encoding="utf-8") as handle:
            handle.write(payload)
        return True
    except FileExistsError:
        pass
    try:
        existing = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise BenchError(
            f"existing pairing record at {path} is unreadable/corrupt; "
            f"refusing to overwrite it: {exc}"
        ) from exc
    if _strict_equal(existing, dict(record)):
        return False
    existing_view = existing if isinstance(existing, Mapping) else {}
    raise BenchError(
        f"pairing record at {path} already exists with different "
        f"contents (existing run_id={existing_view.get('run_id')!r} "
        f"seed={existing_view.get('seed')!r} "
        f"rank={existing_view.get('rank')!r}); "
        "pairing records are write-once and a differing record on resume "
        "means the initial state diverged — refusing to overwrite."
    )


def check_pairing_parity(
    records: Sequence[Mapping[str, Any]],
    *,
    expected_cells: Sequence[Mapping[str, Any]] | None = None,
) -> dict:
    """Raise unless hashes agree across arms/capacities within each seed.

    ``records`` are pairing records annotated by the caller with the plan
    cell's ``arm_id`` and ``capacity_name`` (the adapter file itself only
    knows run_id/seed/rank). Parity is per (seed, rank): sharded
    first-batch logits legitimately differ across ranks, never across
    arms or capacities on the same rank. Returns a per-seed summary.

    ``expected_cells`` (plan cells as mappings with arm_id /
    capacity_name / seed) binds coverage: ``parity_verified`` is
    returned ONLY when every expected cell is present and every cell
    reports the same rank set. A subset returns explicit
    ``parity_partial`` status with the missing cells — never a verified
    claim. Without ``expected_cells`` the caller asserts the record set
    is the full paired set.
    """
    if not records:
        raise BenchError("pairing parity requires at least one pairing record.")
    groups: dict[tuple[int, int], dict[str, str]] = {}
    seen_cells: dict[tuple[str, int], Mapping[str, Any]] = {}
    seen_plan_cells: set[tuple[str, str, int, int]] = set()
    for record in records:
        _validate_record(record)
        for field in ("arm_id", "capacity_name"):
            if not isinstance(record.get(field), str) or not record[field]:
                raise BenchError(
                    f"pairing record for run {record['run_id']} lacks {field}; "
                    "annotate records from the plan cell before checking parity."
                )
        cell_key = (record["run_id"], record["rank"])
        if cell_key in seen_cells:
            # Even an identical duplicate is rejected: two records for
            # one (run, rank) cell means the record set was assembled
            # from overlapping sources and coverage counting is unsafe.
            raise BenchError(
                f"duplicate pairing record for run {record['run_id']} "
                f"rank {record['rank']}; each cell/rank may appear once."
            )
        seen_cells[cell_key] = record
        plan_cell_key = (
            record["arm_id"],
            record["capacity_name"],
            record["seed"],
            record["rank"],
        )
        if plan_cell_key in seen_plan_cells:
            raise BenchError(
                "duplicate pairing record for plan cell "
                f"arm={plan_cell_key[0]} capacity={plan_cell_key[1]} "
                f"seed={plan_cell_key[2]} rank={plan_cell_key[3]}; "
                "each cell/rank may appear once."
            )
        seen_plan_cells.add(plan_cell_key)
        group = groups.setdefault((record["seed"], record["rank"]), {})
        for field in _HASH_FIELDS:
            expected = group.setdefault(field, record[field])
            if record[field] != expected:
                raise BenchError(
                    f"D8 pairing parity violated for seed {record['seed']} "
                    f"rank {record['rank']}: {field} differs across "
                    f"arms/capacities (arm {record['arm_id']}, capacity "
                    f"{record['capacity_name']} reported {record[field]}, "
                    f"paired value is {expected}); init or data order "
                    "diverged within the seed replicate."
                )
    summary: dict[str, dict] = {}
    for (seed, rank), group in sorted(groups.items()):
        summary.setdefault(str(seed), {})[str(rank)] = dict(group)
    result: dict[str, Any] = {
        "status": "parity_verified",
        "scope": PAIRING_SCOPE,
        "per_seed_rank": summary,
    }
    if expected_cells is not None:
        expected = {
            (cell["arm_id"], cell["capacity_name"], int(cell["seed"]))
            for cell in expected_cells
        }
        observed_ranks: dict[tuple[str, str, int], set[int]] = {}
        for record in records:
            key = (record["arm_id"], record["capacity_name"], int(record["seed"]))
            observed_ranks.setdefault(key, set()).add(int(record["rank"]))
        unexpected = sorted(set(observed_ranks) - expected)
        if unexpected:
            raise BenchError(
                f"pairing records for cells outside the plan: {unexpected}."
            )
        missing = sorted(expected - set(observed_ranks))
        rank_sets = {frozenset(ranks) for ranks in observed_ranks.values()}
        rank_mismatch = []
        if len(rank_sets) > 1:
            full_ranks = set().union(*rank_sets) if rank_sets else set()
            rank_mismatch = [
                {
                    "arm_id": arm,
                    "capacity_name": capacity,
                    "seed": seed,
                    "missing_ranks": sorted(full_ranks - ranks),
                }
                for (arm, capacity, seed), ranks in sorted(observed_ranks.items())
                if ranks != full_ranks
            ]
        result["expected_cells"] = len(expected)
        result["observed_cells"] = len(observed_ranks)
        if missing or rank_mismatch:
            result["status"] = "parity_partial"
            result["missing_cells"] = [
                {"arm_id": arm, "capacity_name": capacity, "seed": seed}
                for arm, capacity, seed in missing
            ]
            if rank_mismatch:
                result["rank_mismatch_cells"] = rank_mismatch
    return result
