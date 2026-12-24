"""LR schedule + D0/D6/D7 builder freeze (Krishna, 24 Dec 2026).

Warmup 10 / cosine decay 100 for 100-step runs; peak/min LR from the
older pinned launcher. D0/D6/D7 flags must be emitted by the newer
builder, not only exist in experiments/megatron_feedback. D4
--calculate-per-token-loss stays unemitted pending the Wave 0 check.
"""

from __future__ import annotations

import dataclasses

import pytest

from moe_bench.bench.launch_builder import LaunchConfig, build_run_command
from moe_bench.bench.protocol import (
    LEARNING_RATE,
    LR_DECAY_ITERS,
    LR_DECAY_STYLE,
    LR_WARMUP_ITERS,
    MIN_LEARNING_RATE,
    ExperimentProtocol,
    default_protocol,
    write_plan,
)
from moe_bench.data.errors import BenchError


def _env(tmp_path):
    megatron = tmp_path / "Megatron-LM"
    megatron.mkdir(exist_ok=True)
    (megatron / "pretrain_gpt.py").write_text("# entry\n")
    for name in ("train", "valid"):
        (tmp_path / f"data_{name}.bin").write_text("bin\n")
        (tmp_path / f"data_{name}.idx").write_text("idx\n")
    tokenizer = tmp_path / "tokenizer"
    tokenizer.mkdir(exist_ok=True)
    sitecustomize = tmp_path / "sitecustomize"
    sitecustomize.mkdir(exist_ok=True)
    (sitecustomize / "sitecustomize.py").write_text("# bootstrap\n")
    return megatron, tokenizer, sitecustomize


def _config(tmp_path, **overrides):
    megatron, tokenizer, sitecustomize = _env(tmp_path)
    values = dict(
        megatron_root=megatron,
        megatron_script=None,
        nproc_per_node=1,
        device_ids=None,
        data_train_prefix=tmp_path / "data_train",
        data_valid_prefix=tmp_path / "data_valid",
        tokenizer_dir=tokenizer,
        sitecustomize_dir=sitecustomize,
        allow_incomplete_plan=True,
    )
    values.update(overrides)
    return LaunchConfig(**values)


def _argv(tmp_path, **config_overrides):
    plan = write_plan(
        default_protocol(arm_ids=("M0", "M2", "M3")), tmp_path / "plan.json"
    )
    cell_id = plan["cells"][0]["cell_id"]
    return build_run_command(plan, cell_id, _config(tmp_path, **config_overrides))[
        "argv"
    ]


def _flag_value(argv, flag):
    return argv[argv.index(flag) + 1]


def test_protocol_lr_defaults_frozen():
    protocol = default_protocol()
    assert protocol.learning_rate == LEARNING_RATE == 3e-4
    assert protocol.min_learning_rate == MIN_LEARNING_RATE == 3e-5
    assert protocol.lr_warmup_iters == LR_WARMUP_ITERS == 10
    assert protocol.lr_decay_iters == LR_DECAY_ITERS == 100
    assert protocol.lr_decay_style == LR_DECAY_STYLE == "cosine"
    protocol.validate()


@pytest.mark.parametrize(
    "field,value",
    [
        ("learning_rate", 1e-3),
        ("min_learning_rate", 0.0),
        ("lr_warmup_iters", 100),
        ("lr_warmup_iters", 10.0),  # strict type: float is not int
        ("lr_warmup_iters", True),
        ("lr_decay_iters", 1000),
        ("lr_decay_style", "linear"),
    ],
)
def test_protocol_lr_mismatch_rejected(field, value):
    protocol = dataclasses.replace(default_protocol(), **{field: value})
    with pytest.raises(BenchError, match="frozen"):
        protocol.validate()


def test_legacy_plan_without_lr_fields_migrates_to_frozen():
    payload = default_protocol().to_dict()
    for field in (
        "learning_rate",
        "min_learning_rate",
        "lr_warmup_iters",
        "lr_decay_iters",
        "lr_decay_style",
    ):
        del payload[field]
    migrated = ExperimentProtocol.from_dict(payload)
    assert migrated.lr_warmup_iters == 10
    assert migrated.lr_decay_iters == 100
    assert migrated.lr_decay_style == "cosine"
    migrated.validate()


def test_argv_emits_frozen_lr_schedule(tmp_path):
    argv = _argv(tmp_path)
    assert float(_flag_value(argv, "--lr")) == 3e-4
    assert float(_flag_value(argv, "--min-lr")) == 3e-5
    assert _flag_value(argv, "--lr-warmup-iters") == "10"
    assert _flag_value(argv, "--lr-decay-iters") == "100"
    assert _flag_value(argv, "--lr-decay-style") == "cosine"


def test_argv_emits_d0_d6_d7_and_not_d4(tmp_path):
    argv = _argv(tmp_path)
    # D0
    assert "--fp16" in argv
    assert _flag_value(argv, "--initial-loss-scale") == "65536"
    assert "--disable-bias-linear" in argv
    # D6 boundaries ON, mask created in dataloader
    assert "--reset-position-ids" in argv
    assert "--reset-attention-mask" in argv
    assert "--eod-mask-loss" in argv
    assert "--no-create-attention-mask-in-dataloader" not in argv
    # D7 fp32 paths
    assert "--accumulate-allreduce-grads-in-fp32" in argv
    assert "--attention-softmax-in-fp32" in argv
    assert _flag_value(argv, "--moe-router-dtype") == "fp32"
    # D4 undecided until Wave 0: never emitted by the builder
    assert "--calculate-per-token-loss" not in argv


@pytest.mark.parametrize(
    "extra",
    [
        "--lr=0.001",
        "--min-lr=0",
        "--lr-warmup-iters=100",
        "--lr-decay-iters=1000",
        "--lr-decay-style=linear",
        "--initial-loss-scale=1",
        "--fp16",
        "--bf16",
        "--reset-attention-mask",
        "--no-create-attention-mask-in-dataloader",
        "--accumulate-allreduce-grads-in-fp32",
        "--attention-softmax-in-fp32",
        "--moe-router-dtype=fp16",
        "--calculate-per-token-loss",
    ],
)
def test_extras_cannot_override_lr_or_d_flags(tmp_path, extra):
    with pytest.raises(BenchError, match="denied|owned"):
        _argv(tmp_path, extra_args=(extra,))
