"""Real tests for experiments/megatron_feedback/run_matrix.run_command (P0 gap).

Calls the real command builder with fabricated args/cells and asserts on
the exact flags. Flag values come from the documented protocol (smoke
model 2 layers / 128 hidden / seq 128; paper model 12 / 768 / 2048).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parent.parent / "experiments" / "megatron_feedback")
)

from run_matrix import run_command


def _args(tmp_path, *, profile="smoke", nproc=1, data_mode="mock",
          save_checkpoints=False, megatron_arg=(), torchrun_arg=()):
    root = tmp_path / "Megatron-LM"
    root.mkdir(exist_ok=True)
    (root / "pretrain_gpt.py").write_text("# entry\n", encoding="utf-8")
    return argparse.Namespace(
        megatron_root=root, profile=profile, nproc_per_node=nproc,
        torchrun_arg=list(torchrun_arg), save_checkpoints=save_checkpoints,
        data_mode=data_mode, megatron_arg=list(megatron_arg),
    )


def _cell(*, seed=17, steps=20, capacity_factor="disabled", feedback="requested",
          scope="global"):
    # run_command reads seed/steps/capacity_factor/feedback/scope plus
    # router_score_function, which cells() fills from design.model
    # (protocol.yaml: sigmoid). Other model numbers are hardcoded in
    # run_command itself (experts 8, topk 2).
    return {"seed": seed, "steps": steps, "capacity_factor": capacity_factor,
            "feedback": feedback, "scope": scope,
            "router_score_function": "sigmoid"}


def _flag_value(argv, flag):
    assert flag in argv, f"{flag} missing from {argv}"
    return argv[argv.index(flag) + 1]


def test_smoke_requested_command_flags(tmp_path):
    argv = run_command(_cell(), _args(tmp_path), tmp_path / "out")
    assert argv[0] == sys.executable
    assert argv[1:3] == ["-m", "torch.distributed.run"]
    assert "--nproc_per_node=1" in argv
    assert _flag_value(argv, "--num-layers") == "2"
    assert _flag_value(argv, "--hidden-size") == "128"
    assert _flag_value(argv, "--num-attention-heads") == "4"
    assert _flag_value(argv, "--seq-length") == "128"
    assert _flag_value(argv, "--micro-batch-size") == "1"
    assert _flag_value(argv, "--global-batch-size") == "4"
    assert _flag_value(argv, "--train-iters") == "20"
    assert _flag_value(argv, "--num-experts") == "8"
    assert _flag_value(argv, "--moe-router-topk") == "2"
    assert _flag_value(argv, "--seed") == "17"
    # Requested feedback: expert bias on, aux loss zeroed.
    assert "--moe-router-enable-expert-bias" in argv
    assert _flag_value(argv, "--moe-router-bias-update-rate") == "0.001"
    assert _flag_value(argv, "--moe-aux-loss-coeff") == "0.0"
    # Disabled capacity: no capacity-factor flag at all.
    assert "--moe-expert-capacity-factor" not in argv
    # Mock data flags.
    assert "--mock-data" in argv
    assert _flag_value(argv, "--tokenizer-type") == "NullTokenizer"
    assert _flag_value(argv, "--vocab-size") == "32000"


def test_d0_precision_freeze_flags(tmp_path):
    # D0 (2026-12-15): T4 has no BF16 tensor cores; fp16 with explicit
    # initial loss scale (Megatron default 2**32 overflowed pilot steps);
    # no linear biases, matching pilot parameter count 521,614,848.
    for profile in ("smoke", "paper"):
        argv = run_command(_cell(), _args(tmp_path, profile=profile),
                           tmp_path / "out")
        assert "--fp16" in argv
        assert "--bf16" not in argv
        assert _flag_value(argv, "--initial-loss-scale") == "65536"
        assert "--disable-bias-linear" in argv
        assert "--deterministic-mode" in argv


def test_capacity_factor_flag_present_when_enabled(tmp_path):
    argv = run_command(_cell(capacity_factor=1.0), _args(tmp_path), tmp_path / "out")
    assert _flag_value(argv, "--moe-expert-capacity-factor") == "1.0"


def test_aux_loss_arm_uses_aux_coeff_not_bias(tmp_path):
    argv = run_command(_cell(feedback="aux_loss"), _args(tmp_path), tmp_path / "out")
    assert _flag_value(argv, "--moe-aux-loss-coeff") == "0.01"
    assert "--moe-router-enable-expert-bias" not in argv


def test_none_arm_uses_zero_aux_and_no_bias(tmp_path):
    argv = run_command(_cell(feedback="none"), _args(tmp_path), tmp_path / "out")
    assert _flag_value(argv, "--moe-aux-loss-coeff") == "0.0"
    assert "--moe-router-enable-expert-bias" not in argv


def test_admitted_arm_matches_requested_flag_shape(tmp_path):
    argv = run_command(_cell(feedback="admitted"), _args(tmp_path), tmp_path / "out")
    assert "--moe-router-enable-expert-bias" in argv
    assert _flag_value(argv, "--moe-aux-loss-coeff") == "0.0"


def test_paper_profile_model_size(tmp_path):
    argv = run_command(_cell(steps=1000), _args(tmp_path, profile="paper"),
                       tmp_path / "out")
    assert _flag_value(argv, "--num-layers") == "12"
    assert _flag_value(argv, "--hidden-size") == "768"
    assert _flag_value(argv, "--num-attention-heads") == "12"
    assert _flag_value(argv, "--seq-length") == "2048"
    assert _flag_value(argv, "--micro-batch-size") == "2"
    assert _flag_value(argv, "--global-batch-size") == "64"
    assert _flag_value(argv, "--train-iters") == "1000"


def test_save_checkpoints_adds_save_flags(tmp_path):
    out = tmp_path / "out"
    argv = run_command(_cell(), _args(tmp_path, save_checkpoints=True), out)
    assert _flag_value(argv, "--save") == str(out / "checkpoints")
    assert _flag_value(argv, "--save-interval") == "20"  # min(20, steps)


def test_missing_entry_point_raises(tmp_path):
    args = _args(tmp_path)
    (args.megatron_root / "pretrain_gpt.py").unlink()
    with pytest.raises(FileNotFoundError, match="pretrain_gpt.py"):
        run_command(_cell(), args, tmp_path / "out")


def test_eval_interval_and_warmup_clamped(tmp_path):
    # steps=20 -> eval_interval = max(1, min(100, 20)) = 20;
    # warmup = max(1, min(100, 20//10)) = 2.
    argv = run_command(_cell(steps=20), _args(tmp_path), tmp_path / "out")
    assert _flag_value(argv, "--eval-interval") == "20"
    assert _flag_value(argv, "--lr-warmup-iters") == "2"
    # steps=5 -> eval 5, warmup max(1, min(100, 0)) = 1.
    argv = run_command(_cell(steps=5), _args(tmp_path), tmp_path / "out")
    assert _flag_value(argv, "--eval-interval") == "5"
    assert _flag_value(argv, "--lr-warmup-iters") == "1"


def test_defaults_audit_crash_traps_frozen_both_profiles(tmp_path):
    # 2026-12-15 defaults audit: transformer_impl defaults to
    # transformer_engine; legacy store_false flags leave four fusions ON.
    for profile in ("smoke", "paper"):
        argv = run_command(_cell(), _args(tmp_path, profile=profile), tmp_path / "out")
        assert _flag_value(argv, "--transformer-impl") == "local"
        for flag in ("--no-gradient-accumulation-fusion",
                     "--no-masked-softmax-fusion",
                     "--no-persist-layer-norm",
                     "--no-bias-dropout-fusion",
                     "--no-bias-gelu-fusion"):
            assert flag in argv, (profile, flag)


def test_paper_protocol_freezes_explicit(tmp_path):
    argv = run_command(_cell(steps=1000), _args(tmp_path, profile="paper"),
                       tmp_path / "out")
    assert _flag_value(argv, "--ffn-hidden-size") == "3072"
    assert _flag_value(argv, "--moe-ffn-hidden-size") == "3072"
    assert _flag_value(argv, "--hidden-dropout") == "0.1"
    assert _flag_value(argv, "--attention-dropout") == "0.1"
    assert _flag_value(argv, "--adam-beta1") == "0.9"
    assert _flag_value(argv, "--adam-beta2") == "0.999"
    assert _flag_value(argv, "--lr-decay-iters") == "1000"
    assert _flag_value(argv, "--moe-token-dispatcher-type") == "allgather"


def test_quality_decisions_frozen(tmp_path):
    # 2026-12-15 triple-check: fp32 grad accumulation + fp32 softmax both
    # profiles; boundary handling + fp32 router paper profile.
    for profile in ("smoke", "paper"):
        argv = run_command(_cell(), _args(tmp_path, profile=profile), tmp_path / "out")
        assert "--accumulate-allreduce-grads-in-fp32" in argv
        assert "--attention-softmax-in-fp32" in argv
    argv = run_command(_cell(), _args(tmp_path, profile="paper", data_mode="real"), tmp_path / "out")
    for flag in ("--reset-position-ids", "--reset-attention-mask", "--eod-mask-loss"):
        assert flag in argv
    assert _flag_value(argv, "--moe-router-dtype") == "fp32"
    assert "--no-create-attention-mask-in-dataloader" not in argv
