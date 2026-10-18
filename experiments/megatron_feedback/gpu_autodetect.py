"""
GPU auto-detection for the megatron_feedback experiment launcher.

Drop-in module: `run_matrix.py` should import `resolve_devices` and use
it when the user does not pass explicit `--device-ids`.

Design contract (derived from the documented smoke command):
    python experiments/megatron_feedback/run_matrix.py \
        --megatron-root /path/to/Megatron-LM \
        --output-root  $PWD/experiments/megatron_feedback/runs/smoke_gpu1 \
        --nproc-per-node 1 --device-ids 0 \
        --profile smoke --steps 20 --execute

Auto-detect rules:
  1. If `--device-ids` is given explicitly, honor it verbatim (no override).
  2. Otherwise, query torch.cuda.device_count(). If 0, fail fast with a
     clear error telling the user the experiment needs a GPU.
  3. Default `--nproc-per-node` to the detected count when not given.
  4. `--device-ids` defaults to `0..<nproc-per-node>`.
  5. Validate: len(device_ids) == nproc_per_node, each id < device_count.

This prevents the exact failure Krishna hit: launcher asked for 2 workers
on devices {0,1} while only 1 GPU existed, aborting before training.
"""

from __future__ import annotations

import sys


class GPUConfigError(RuntimeError):
    """Raised when the GPU configuration is unusable."""


def detect_gpu_count() -> int:
    """Return the number of visible CUDA GPUs, 0 if torch/CUDA unavailable."""
    try:
        import torch
    except ImportError:
        return 0
    try:
        if not torch.cuda.is_available():
            return 0
        return int(torch.cuda.device_count())
    except Exception:
        return 0


def resolve_devices(
    device_ids: str | None,
    nproc_per_node: int | None,
) -> tuple[list[int], int]:
    """
    Resolve (device_ids, nproc_per_node) applying auto-detect rules.

    Args:
        device_ids: comma-separated string like "0,1", or None for auto.
        nproc_per_node: explicit worker count, or None for auto.

    Returns:
        (device_id_list, nproc) with all validation applied.

    Raises:
        GPUConfigError: no GPU available, or ids/nproc inconsistent.
    """
    count = detect_gpu_count()

    if device_ids is not None:
        ids = _parse_ids(device_ids)
        if count == 0:
            raise GPUConfigError(
                "Explicit --device-ids %r given but no CUDA GPU is visible. "
                "Check nvidia-smi and CUDA_VISIBLE_DEVICES." % (device_ids,)
            )
        for i in ids:
            if i < 0 or i >= count:
                raise GPUConfigError(
                    "Device id %d out of range: only %d GPU(s) visible "
                    "(ids must satisfy 0 <= id < %d)." % (i, count, count)
                )
        nproc = nproc_per_node if nproc_per_node is not None else len(ids)
        if nproc != len(ids):
            raise GPUConfigError(
                "--nproc-per-node=%d but --device-ids has %d entries %r; "
                "they must match." % (nproc, len(ids), ids)
            )
        return ids, nproc

    # Auto-detect path.
    if count == 0:
        raise GPUConfigError(
            "No CUDA GPU detected (torch.cuda.is_available() is False). "
            "The megatron_feedback experiment requires at least one GPU. "
            "If running on CPU-only for wiring checks, use --dry-run."
        )
    nproc = nproc_per_node if nproc_per_node is not None else count
    if nproc < 1:
        raise GPUConfigError("--nproc-per-node must be >= 1, got %d." % nproc)
    if nproc > count:
        raise GPUConfigError(
            "--nproc-per-node=%d but only %d GPU(s) visible; "
            "reduce --nproc-per-node or pass explicit --device-ids." % (nproc, count)
        )
    return list(range(nproc)), nproc


def _parse_ids(spec: str) -> list[int]:
    """Parse "0,1,2" into [0, 1, 2]; raises GPUConfigError on bad input."""
    parts = [p.strip() for p in spec.split(",") if p.strip() != ""]
    if not parts:
        raise GPUConfigError("--device-ids is empty.")
    ids: list[int] = []
    for p in parts:
        if not p.lstrip("-").isdigit():
            raise GPUConfigError("--device-ids entry %r is not an integer." % p)
        ids.append(int(p))
    if len(set(ids)) != len(ids):
        raise GPUConfigError("--device-ids has duplicates: %r." % (spec,))
    return ids


def describe() -> str:
    """One-line summary of detected hardware, for logging."""
    n = detect_gpu_count()
    if n == 0:
        return "GPUs detected: 0 (CPU-only)"
    names: list[str] = []
    try:
        import torch
        for i in range(n):
            try:
                names.append(torch.cuda.get_device_name(i))
            except Exception:
                names.append("unknown")
    except ImportError:
        pass
    return "GPUs detected: %d %s" % (n, names)


if __name__ == "__main__":
    # Manual check: python gpu_autodetect.py ["0,1"] [nproc]
    ids_arg = sys.argv[1] if len(sys.argv) > 1 else None
    nproc_arg = int(sys.argv[2]) if len(sys.argv) > 2 else None
    print(describe())
    try:
        ids, nproc = resolve_devices(ids_arg, nproc_arg)
        print("resolved: device_ids=%s nproc_per_node=%d" % (ids, nproc))
    except GPUConfigError as e:
        print("ERROR: %s" % e)
        sys.exit(2)
