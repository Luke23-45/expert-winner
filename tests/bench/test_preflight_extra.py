"""Preflight checks: python/torch, CUDA topology, exported prefixes,
PreflightResult.passed, run_preflight verdicts, gate mixing (P0/P1 gaps).

torch/CUDA branches are exercised with stub modules (the dependency), so
the tests are deterministic on CPU-only and GPU machines alike.
"""

from __future__ import annotations

import sys
import types

import pytest

from moe_bench.bench.preflight import (
    FAIL,
    PASS,
    SKIPPED,
    PreflightResult,
    check_cuda,
    check_exported_prefixes,
    check_python_and_torch,
    gate,
    run_preflight,
)
from moe_bench.data.errors import BenchError


def _torch_stub(*, available, count=0):
    module = types.ModuleType("torch")
    cuda = types.SimpleNamespace(
        is_available=lambda: available,
        device_count=lambda: count,
    )
    module.cuda = cuda
    return module


# --- check_python_and_torch ---------------------------------------------------

def test_python_and_torch_pass_when_installed(monkeypatch):
    import importlib.metadata

    monkeypatch.setattr(importlib.metadata, "version", lambda name: "2.5.1")
    result = check_python_and_torch()
    assert result.name == "python_and_torch"
    assert result.status == PASS
    assert "torch 2.5.1" in result.detail


def test_python_and_torch_skipped_when_missing(monkeypatch):
    import importlib.metadata

    def _missing(name):
        raise importlib.metadata.PackageNotFoundError("torch")

    monkeypatch.setattr(importlib.metadata, "version", _missing)
    result = check_python_and_torch()
    assert result.status == SKIPPED
    assert "not importable" in result.detail


# --- check_cuda ----------------------------------------------------------------

def test_cuda_skipped_when_unavailable_and_not_required(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _torch_stub(available=False))
    result = check_cuda(None)
    assert result.status == SKIPPED
    assert "not required" in result.detail


def test_cuda_fails_when_required_but_unavailable(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _torch_stub(available=False))
    result = check_cuda(2)
    assert result.status == FAIL
    assert "needed 2 GPU(s)" in result.detail


def test_cuda_fails_when_fewer_visible_than_required(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _torch_stub(available=True, count=1))
    result = check_cuda(2)
    assert result.status == FAIL
    assert "2 GPU(s) required, 1 visible" in result.detail


def test_cuda_passes_when_requirement_met(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _torch_stub(available=True, count=4))
    result = check_cuda(2)
    assert result.status == PASS
    assert "meets the 2 required" in result.detail


def test_cuda_skipped_when_torch_unimportable(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    result = check_cuda(None)
    assert result.status == SKIPPED
    assert "torch unavailable" in result.detail


# --- check_exported_prefixes ----------------------------------------------------

def test_exported_prefixes_skipped_when_none_given():
    results = check_exported_prefixes([])
    assert len(results) == 1
    assert results[0].status == SKIPPED
    assert "no --export-prefix given" in results[0].detail


def test_exported_prefixes_fail_on_bad_prefix(tmp_path):
    results = check_exported_prefixes([tmp_path / "nope"])
    assert len(results) == 1
    assert results[0].status == FAIL


# --- PreflightResult.passed ------------------------------------------------------

def test_passed_property():
    assert PreflightResult("x", PASS, "").passed is True
    assert PreflightResult("x", FAIL, "").passed is False
    assert PreflightResult("x", SKIPPED, "").passed is False


# --- run_preflight + gate ----------------------------------------------------------

def test_run_preflight_complete_plan_off_box(monkeypatch):
    # Complete plan, no megatron root, no prefixes: plan_ready PASS, the
    # box-dependent checks SKIP loudly. Gate allows skips only explicitly.
    monkeypatch.setitem(sys.modules, "torch", _torch_stub(available=False))
    from moe_bench.bench.protocol import default_protocol

    protocol = default_protocol(
        token_budget=4096,
        data_manifest_sha256="a" * 64,
        seed_provenance="power-calculated",
    )
    assert protocol.complete is True
    results = run_preflight(
        plan={
            "protocol": protocol.to_dict(),
            "complete": True,
            "plan_kind": "confirmatory",
        },
        megatron_root=None,
        require_complete_plan=True,
    )
    by_name = {r.name: r for r in results}
    assert by_name["plan_ready"].status == PASS
    assert by_name["megatron_checkout_pinned"].status == SKIPPED
    assert by_name["cuda_topology"].status == SKIPPED
    gate(results, allow_skipped=True)  # must not raise
    with pytest.raises(BenchError, match="SKIPPED"):
        gate(results, allow_skipped=False)


def test_gate_mixed_pass_and_skipped_allowed():
    results = [
        PreflightResult("a", PASS, ""),
        PreflightResult("b", SKIPPED, "off-box"),
    ]
    gate(results, allow_skipped=True)  # must not raise


def test_gate_failure_raises_even_when_skips_allowed():
    results = [
        PreflightResult("a", PASS, ""),
        PreflightResult("b", SKIPPED, "off-box"),
        PreflightResult("c", FAIL, "broken"),
    ]
    with pytest.raises(BenchError, match="broken"):
        gate(results, allow_skipped=True)
