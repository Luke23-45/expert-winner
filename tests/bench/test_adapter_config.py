"""Adapter configuration parsing and the H4 no-drop identity contract."""

from __future__ import annotations

import pytest
import torch

from moe_bench.bench.adapters.megatron_62c063f2 import (
    AdapterConfig,
    assert_no_drop_identity,
    config_from_env,
)
from moe_bench.data.errors import BenchError


def _env(**overrides) -> dict[str, str]:
    env = {
        "MOE_BENCH_EXPERIMENT": "1",
        "MOE_BENCH_ARM": "requested",
        "MOE_BENCH_SCOPE": "global",
        "MOE_BENCH_TELEMETRY_DIR": "/tmp/telemetry",
        "MOE_BENCH_RUN_ID": "cell-x",
        "MOE_BENCH_SEED": "17",
    }
    env.update(overrides)
    return env


def test_config_parses_the_controller_arms():
    config = config_from_env(_env())
    assert config.arm == "requested"
    assert config.capture_requested is True
    # Measurement capture on every arm; M2 controller input stays admitted.
    assert config_from_env(_env(MOE_BENCH_ARM="admitted")).capture_requested is True


def test_config_rejects_missing_or_malformed_values():
    with pytest.raises(BenchError, match="MOE_BENCH_EXPERIMENT"):
        config_from_env(_env(MOE_BENCH_EXPERIMENT="0"))
    with pytest.raises(BenchError, match="MOE_BENCH_ARM"):
        config_from_env({k: v for k, v in _env().items() if k != "MOE_BENCH_ARM"})
    with pytest.raises(BenchError, match="integer"):
        config_from_env(_env(MOE_BENCH_SEED="seventeen"))
    with pytest.raises(BenchError, match="arm must be one of"):
        config_from_env(_env(MOE_BENCH_ARM="bias"))


def test_non_controller_arms_run_no_scope_but_capture_for_measurement():
    config = config_from_env(_env(MOE_BENCH_ARM="none", MOE_BENCH_SCOPE="global"))
    assert config.capture_requested is True
    with pytest.raises(BenchError, match="runs no controller"):
        config_from_env(_env(MOE_BENCH_ARM="none", MOE_BENCH_SCOPE="local"))


def test_config_validate_covers_scope_and_seed():
    with pytest.raises(BenchError, match="scope"):
        AdapterConfig(
            arm="requested",
            scope="per-rank",
            telemetry_dir="/tmp/t",
            run_id="c",
            seed=1,
        ).validate()
    with pytest.raises(BenchError, match="seed"):
        AdapterConfig(
            arm="requested",
            scope="global",
            telemetry_dir="/tmp/t",
            run_id="c",
            seed=-1,
        ).validate()


def test_no_drop_identity_passes_on_equal_counts():
    requested = torch.tensor([2, 2, 2, 2], dtype=torch.int64)
    assert_no_drop_identity(requested, requested.clone())


def test_no_drop_identity_fails_closed_on_divergence():
    requested = torch.tensor([2, 2, 2, 2], dtype=torch.int64)
    admitted = torch.tensor([1, 2, 2, 2], dtype=torch.int64)
    with pytest.raises(BenchError, match="no-drop identity violated"):
        assert_no_drop_identity(requested, admitted)


def test_config_parses_and_validates_qb_and_id_arms():
    qb_cfg = config_from_env(
        _env(MOE_BENCH_ARM="qb", MOE_BENCH_QB_HISTOGRAM_BINS="1000")
    )
    assert qb_cfg.arm == "qb"
    assert qb_cfg.capture_requested is True
    assert qb_cfg.qb_histogram_bins == 1000

    with pytest.raises(BenchError, match="histogram bins are frozen"):
        config_from_env(_env(MOE_BENCH_ARM="qb"))
    with pytest.raises(BenchError, match="histogram bins are frozen"):
        config_from_env(
            _env(MOE_BENCH_ARM="qb", MOE_BENCH_QB_HISTOGRAM_BINS="200")
        )
    # Stray bin/gain env on other arms is rejected, not ignored.
    with pytest.raises(BenchError, match="only valid for the qb arm"):
        config_from_env(_env(MOE_BENCH_QB_HISTOGRAM_BINS="1000"))
    with pytest.raises(BenchError, match="only valid for the id_requested arm"):
        config_from_env(_env(MOE_BENCH_ID_INTEGRAL_GAIN="0.006"))
    with pytest.raises(BenchError, match="cannot be labeled local"):
        config_from_env(
            _env(
                MOE_BENCH_ARM="qb",
                MOE_BENCH_SCOPE="local",
                MOE_BENCH_QB_HISTOGRAM_BINS="1000",
            )
        )

    id_cfg = config_from_env(
        _env(
            MOE_BENCH_ARM="id_requested",
            MOE_BENCH_ID_INTEGRAL_GAIN="0.006",
            MOE_BENCH_ID_DERIVATIVE_GAIN="0.006",
        )
    )
    assert id_cfg.arm == "id_requested"
    assert id_cfg.capture_requested is True
    assert id_cfg.id_integral_gain == 0.006
    assert id_cfg.id_derivative_gain == 0.006

    with pytest.raises(BenchError, match="gains are frozen"):
        config_from_env(_env(MOE_BENCH_ARM="id_requested"))
    with pytest.raises(BenchError, match="gains are frozen"):
        config_from_env(
            _env(
                MOE_BENCH_ARM="id_requested",
                MOE_BENCH_ID_INTEGRAL_GAIN="0.01",
                MOE_BENCH_ID_DERIVATIVE_GAIN="0.02",
            )
        )
    with pytest.raises(BenchError, match="cannot be labeled local"):
        config_from_env(
            _env(
                MOE_BENCH_ARM="id_requested",
                MOE_BENCH_SCOPE="local",
                MOE_BENCH_ID_INTEGRAL_GAIN="0.006",
                MOE_BENCH_ID_DERIVATIVE_GAIN="0.006",
            )
        )


def test_config_plan_kind_and_dev_seed_reservation():
    dev = config_from_env(
        _env(MOE_BENCH_PLAN_KIND="dev", MOE_BENCH_SEED="999", MOE_BENCH_ARM="qb",
             MOE_BENCH_QB_HISTOGRAM_BINS="1000")
    )
    assert dev.plan_kind == "dev"
    assert dev.seed == 999
    with pytest.raises(BenchError, match="reserved for development"):
        config_from_env(_env(MOE_BENCH_SEED="999"))
    with pytest.raises(BenchError, match="dev plan uses seed 999 only"):
        config_from_env(_env(MOE_BENCH_PLAN_KIND="dev"))
    with pytest.raises(BenchError, match="plan_kind"):
        config_from_env(_env(MOE_BENCH_PLAN_KIND="exploratory"))


def test_config_aux_loss_requires_frozen_coeff():
    config = config_from_env(
        _env(MOE_BENCH_ARM="aux_loss", MOE_BENCH_AUX_LOSS_COEFF="0.01")
    )
    assert config.arm == "aux_loss"
    assert config.aux_loss_coeff == 0.01
    assert config.capture_requested is True
    with pytest.raises(BenchError, match="frozen coeff"):
        config_from_env(_env(MOE_BENCH_ARM="aux_loss"))
    with pytest.raises(BenchError, match="frozen coeff"):
        config_from_env(
            _env(MOE_BENCH_ARM="aux_loss", MOE_BENCH_AUX_LOSS_COEFF="0.001")
        )
    with pytest.raises(BenchError, match="only valid for the aux_loss arm"):
        config_from_env(_env(MOE_BENCH_AUX_LOSS_COEFF="0.01"))


def test_actual_router_config_checked_for_every_arm():
    from types import SimpleNamespace

    from moe_bench.bench.adapters.megatron_62c063f2 import (
        validate_actual_router_config,
    )

    def cfg(score="sigmoid", coeff=0.0, rate=0.0):
        return SimpleNamespace(
            moe_router_score_function=score,
            moe_aux_loss_coeff=coeff,
            moe_router_bias_update_rate=rate,
        )

    for arm in ("none", "admitted", "requested", "qb", "id_requested"):
        # Signed-bias arms consume rate 0.001; every other arm runs
        # with the native update disabled at exactly 0.0.
        good_rate = 0.001 if arm in ("admitted", "requested") else 0.0
        validate_actual_router_config(cfg(rate=good_rate), arm)
        with pytest.raises(RuntimeError, match="moe_router_bias_update_rate"):
            validate_actual_router_config(
                cfg(rate=0.0 if good_rate else 0.001), arm
            )
        # Aux loss leaking into a non-M1 arm via the actual config.
        with pytest.raises(RuntimeError, match="moe_aux_loss_coeff"):
            validate_actual_router_config(cfg(coeff=0.01), arm)
        # Score-space drift on the actual config.
        with pytest.raises(RuntimeError, match="moe_router_score_function"):
            validate_actual_router_config(cfg(score="softmax"), arm)
    # M1 requires exactly the frozen coeff on the actual config.
    validate_actual_router_config(cfg(coeff=0.01), "aux_loss")
    validate_actual_router_config(cfg(coeff=[0.01, 0.01]), "aux_loss")
    for bad in (0.0, 0.001, [0.01, 0.0], None, "0.01", True):
        with pytest.raises(RuntimeError, match="moe_aux_loss_coeff"):
            validate_actual_router_config(cfg(coeff=bad), "aux_loss")
    # Missing field fails closed.
    with pytest.raises(RuntimeError, match="moe_aux_loss_coeff"):
        validate_actual_router_config(
            SimpleNamespace(moe_router_score_function="sigmoid"), "none"
        )
