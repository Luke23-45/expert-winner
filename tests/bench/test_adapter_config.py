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
    assert config_from_env(_env(MOE_BENCH_ARM="admitted")).capture_requested is False


def test_config_rejects_missing_or_malformed_values():
    with pytest.raises(BenchError, match="MOE_BENCH_EXPERIMENT"):
        config_from_env(_env(MOE_BENCH_EXPERIMENT="0"))
    with pytest.raises(BenchError, match="MOE_BENCH_ARM"):
        config_from_env({k: v for k, v in _env().items() if k != "MOE_BENCH_ARM"})
    with pytest.raises(BenchError, match="integer"):
        config_from_env(_env(MOE_BENCH_SEED="seventeen"))
    with pytest.raises(BenchError, match="arm must be one of"):
        config_from_env(_env(MOE_BENCH_ARM="bias"))


def test_non_controller_arms_run_no_scope_and_no_capture():
    config = config_from_env(_env(MOE_BENCH_ARM="none", MOE_BENCH_SCOPE="global"))
    assert config.capture_requested is False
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

    with pytest.raises(BenchError, match="histogram-bin"):
        config_from_env(_env(MOE_BENCH_ARM="qb"))
    with pytest.raises(BenchError, match="cannot be labeled local"):
        config_from_env(
            _env(
                MOE_BENCH_ARM="qb",
                MOE_BENCH_SCOPE="local",
                MOE_BENCH_QB_HISTOGRAM_BINS="100",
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

    with pytest.raises(BenchError, match="both gains"):
        config_from_env(_env(MOE_BENCH_ARM="id_requested"))
    with pytest.raises(BenchError, match="positive"):
        config_from_env(
            _env(
                MOE_BENCH_ARM="id_requested",
                MOE_BENCH_ID_INTEGRAL_GAIN="0",
                MOE_BENCH_ID_DERIVATIVE_GAIN="0",
            )
        )
    with pytest.raises(BenchError, match="cannot be labeled local"):
        config_from_env(
            _env(
                MOE_BENCH_ARM="id_requested",
                MOE_BENCH_SCOPE="local",
                MOE_BENCH_ID_INTEGRAL_GAIN="0.01",
                MOE_BENCH_ID_DERIVATIVE_GAIN="0.0",
            )
        )
