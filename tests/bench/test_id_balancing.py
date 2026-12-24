"""Unit tests and Algorithm 1 reference fixtures for ID Balancing."""

from __future__ import annotations

import pytest
import torch

from moe_bench.bench.controllers.id_balancing import update_id_bias
from moe_bench.data.errors import BenchError


def test_id_algorithm_1_hand_calculated_trajectory():
    # Step 1: e_prev = 0, bias = 0, counts = [10, 6, 4, 0] -> total=20, mean=5.0
    # e1 = [-1.0, -0.2, 0.2, 1.0], delta_e = e1, gate = [F, F, F, F].
    # With K_i = 0.01, K_d = 0.02: b1 = [-0.01, -0.002, 0.002, 0.01] (already zero-mean).
    k_i = 0.01
    k_d = 0.02
    b0 = torch.zeros(4, dtype=torch.float32)
    e0 = torch.zeros(4, dtype=torch.float32)

    u1 = update_id_bias(
        torch.tensor([10, 6, 4, 0], dtype=torch.int64),
        b0,
        e0,
        integral_gain=k_i,
        derivative_gain=k_d,
    )
    assert u1.update_applied is True
    assert float(u1.target_load.item()) == pytest.approx(5.0)
    assert u1.error.tolist() == pytest.approx([-1.0, -0.2, 0.2, 1.0], abs=1e-6)
    assert u1.delta_error.tolist() == pytest.approx([-1.0, -0.2, 0.2, 1.0], abs=1e-6)
    assert u1.derivative_gate.tolist() == [False, False, False, False]
    assert u1.bias.tolist() == pytest.approx([-0.01, -0.002, 0.002, 0.01], abs=1e-6)

    # Step 2: counts = [12, 5, 3, 0] -> mean=5.0, e2 = [-1.4, 0.0, 0.4, 1.0]
    # delta_e = [-0.4, +0.2, +0.2, 0.0]
    # e_prev * delta_e = [+0.4, -0.04, +0.04, 0.0] -> gate = [True, False, True, False]
    # raw update = b1 + [0.01*(-1.4)+0.02*(-0.4), 0, 0.01*0.4+0.02*0.2, 0.01*1.0]
    #            = [-0.01, -0.002, 0.002, 0.01] + [-0.022, 0.0, 0.008, 0.01]
    #            = [-0.032, -0.002, 0.010, 0.020], mean = -0.004 / 4 = -0.001
    # centered b2 = [-0.031, -0.001, 0.011, 0.021]
    u2 = update_id_bias(
        torch.tensor([12, 5, 3, 0], dtype=torch.int64),
        u1.bias,
        u1.error,
        integral_gain=k_i,
        derivative_gain=k_d,
    )
    assert u2.error.tolist() == pytest.approx([-1.4, 0.0, 0.4, 1.0], abs=1e-6)
    assert u2.delta_error.tolist() == pytest.approx([-0.4, 0.2, 0.2, 0.0], abs=1e-6)
    assert u2.derivative_gate.tolist() == [True, False, True, False]
    assert u2.bias.tolist() == pytest.approx([-0.031, -0.001, 0.011, 0.021], abs=1e-6)
    assert u2.bias.mean().item() == pytest.approx(0.0, abs=1e-6)

    # Step 3: sign-crossing on E2 (0.4 -> -0.2), improving on E0 (-1.4 -> -0.4),
    # unchanged on E1 (0 -> 0), balanced except E0/E3 -> gate must stay False everywhere.
    # counts = [7, 5, 6, 2] -> e3 = [-0.4, 0.0, -0.2, 0.6]
    # delta_e = [+1.0, 0.0, -0.6, -0.4]; e2 * delta_e = [-1.4, 0.0, -0.24, -0.4] <= 0.
    u3 = update_id_bias(
        torch.tensor([7, 5, 6, 2], dtype=torch.int64),
        u2.bias,
        u2.error,
        integral_gain=k_i,
        derivative_gain=k_d,
    )
    assert u3.derivative_gate.tolist() == [False, False, False, False]
    expected_b3 = u2.bias + k_i * u3.error
    expected_b3 = expected_b3 - expected_b3.mean()
    assert torch.allclose(u3.bias, expected_b3, atol=1e-6)


def test_id_empty_observation_preserves_bias_and_marks_unapplied():
    bias = torch.tensor([0.2, -0.1, -0.1, 0.0], dtype=torch.float32)
    prev_error = torch.tensor([0.3, -0.2, -0.1, 0.0], dtype=torch.float32)
    res = update_id_bias(
        torch.zeros(4, dtype=torch.int64),
        bias,
        prev_error,
        integral_gain=0.006,
        derivative_gain=0.006,
    )
    assert res.update_applied is False
    assert res.error is None
    assert torch.equal(res.bias, bias)
    assert float(res.target_load.item()) == 0.0
    assert res.derivative_gate.tolist() == [False, False, False, False]


def test_id_bias_direction_encourages_underloaded_experts():
    bias = torch.zeros(4, dtype=torch.float32)
    prev = torch.zeros(4, dtype=torch.float32)
    # Expert 0 overloaded, expert 3 underloaded -> b_0 decreases, b_3 increases
    res = update_id_bias(
        torch.tensor([8, 4, 4, 0], dtype=torch.int64),
        bias,
        prev,
        integral_gain=0.01,
        derivative_gain=0.0,
    )
    assert res.bias[0].item() < 0.0
    assert res.bias[3].item() > 0.0


def test_id_fp32_preserves_small_worsening_error_vs_fp16_truncation():
    # Regression guard for keep_in_fp32 protection on _moe_bench_id_previous_error:
    # A small imbalance (count=10000 vs 10005 out of 40000 -> e_prev = 5e-4,
    # e_curr = 7e-4) opens the worsening gate in fp32, whereas fp16 rounding can
    # collapse consecutive small errors or flip small deltas.
    e_prev_fp32 = torch.tensor([0.0005, -0.0005, 0.0, 0.0], dtype=torch.float32)
    e_prev_fp16_cast = e_prev_fp32.half().float()
    assert not torch.equal(e_prev_fp32, e_prev_fp16_cast)

    counts = torch.tensor([9993, 10007, 10000, 10000], dtype=torch.int64)  # e = [0.0007, -0.0007, 0, 0]
    res = update_id_bias(
        counts,
        torch.zeros(4, dtype=torch.float32),
        e_prev_fp32,
        integral_gain=0.01,
        derivative_gain=0.01,
    )
    assert res.derivative_gate.tolist() == [True, True, False, False]


def test_id_validation_rejects_invalid_inputs_and_gains():
    counts = torch.tensor([2, 2], dtype=torch.int64)
    bias = torch.zeros(2, dtype=torch.float32)
    prev = torch.zeros(2, dtype=torch.float32)

    with pytest.raises(BenchError, match="equal-length"):
        update_id_bias(counts, torch.zeros(3), prev, integral_gain=0.01, derivative_gain=0.01)
    with pytest.raises(BenchError, match="at least one expert"):
        update_id_bias(
            torch.zeros(0, dtype=torch.int64),
            torch.zeros(0),
            torch.zeros(0),
            integral_gain=0.01,
            derivative_gain=0.01,
        )
    with pytest.raises(BenchError, match="integer tensor dtype"):
        update_id_bias(counts.float(), bias, prev, integral_gain=0.01, derivative_gain=0.01)
    with pytest.raises(BenchError, match="nonnegative"):
        update_id_bias(torch.tensor([-1, 3], dtype=torch.int64), bias, prev, integral_gain=0.01, derivative_gain=0.01)
    with pytest.raises(BenchError, match="finite"):
        update_id_bias(counts, torch.tensor([float("nan"), 0.0]), prev, integral_gain=0.01, derivative_gain=0.01)
    with pytest.raises(BenchError, match="finite and nonnegative"):
        update_id_bias(counts, bias, prev, integral_gain=True, derivative_gain=0.01)
    with pytest.raises(BenchError, match="finite and nonnegative"):
        update_id_bias(counts, bias, prev, integral_gain=-0.1, derivative_gain=0.01)
    with pytest.raises(BenchError, match="finite and nonnegative"):
        update_id_bias(counts, bias, prev, integral_gain=float("nan"), derivative_gain=0.01)
    with pytest.raises(BenchError, match="positive"):
        update_id_bias(counts, bias, prev, integral_gain=0.0, derivative_gain=0.0)


def test_id_frozen_gains_worsening_gate_and_zero_mean_centering():
    # Frozen Step 3 gains Ki=Kd=0.006 in sigmoid score space.
    # e_prev=0 at init: worsening gate closed on the first update no
    # matter how large the error (previous_error * delta == 0).
    first = update_id_bias(
        torch.tensor([16, 0, 0, 0], dtype=torch.int64),
        torch.zeros(4),
        torch.zeros(4),
        integral_gain=0.006,
        derivative_gain=0.006,
    )
    assert first.derivative_gate.tolist() == [False] * 4
    # e = [-3, 1, 1, 1]; bias = 0.006*e, already zero-mean.
    assert first.bias.tolist() == pytest.approx(
        [-0.018, 0.006, 0.006, 0.006], abs=1e-7
    )

    # Worsening error opens the gate; improving error keeps it closed.
    # counts [14,2,0,0] -> e=[-2.5,-0.5,1,1], delta=[0.5,-1.5,0,0],
    # e_prev*delta = [-1.5, -1.5, 0, 0] -> gate all closed (improving
    # or unchanged), despite large errors.
    second = update_id_bias(
        torch.tensor([14, 2, 0, 0], dtype=torch.int64),
        first.bias,
        first.error,
        integral_gain=0.006,
        derivative_gain=0.006,
    )
    assert second.derivative_gate.tolist() == [False] * 4
    assert second.bias.mean().item() == pytest.approx(0.0, abs=1e-7)

    # Zero-mean centering also removes any pre-existing mean in bias.
    shifted = update_id_bias(
        torch.tensor([4, 4, 4, 4], dtype=torch.int64),
        torch.tensor([1.0, 1.0, 1.0, 1.0]),
        torch.zeros(4),
        integral_gain=0.006,
        derivative_gain=0.006,
    )
    assert shifted.bias.tolist() == pytest.approx([0.0] * 4, abs=1e-7)
