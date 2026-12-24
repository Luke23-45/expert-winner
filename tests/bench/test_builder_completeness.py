"""Builder completeness freeze (Krishna, 24 Dec 2026): the newer
builder emits the full winner/paper config; no Megatron default
applies silently and no operator extra can override it."""

from __future__ import annotations

import dataclasses
import itertools

import pytest

from moe_bench.bench.launch_builder import (
    ALLOWED_EXTRA_ARGS,
    OWNED_FLAGS,
    LaunchConfig,
    build_run_command,
)
from moe_bench.bench.protocol import default_protocol, write_plan
from moe_bench.data.errors import BenchError

EXPECTED_PAIRS = {
    "--num-layers": "12", "--hidden-size": "768",
    "--num-attention-heads": "12", "--seq-length": "2048",
    "--max-position-embeddings": "2048", "--num-experts": "8",
    "--moe-router-topk": "2", "--moe-router-score-function": "sigmoid",
    "--ffn-hidden-size": "3072", "--moe-ffn-hidden-size": "3072",
    "--micro-batch-size": "1", "--global-batch-size": "64",
    "--train-iters": "100", "--transformer-impl": "local",
    "--weight-decay": "0.1", "--clip-grad": "1.0",
    "--hidden-dropout": "0.1", "--attention-dropout": "0.1",
    "--adam-beta1": "0.9", "--adam-beta2": "0.999",
    "--adam-eps": "1e-08", "--init-method-std": "0.02",
    "--position-embedding-type": "learned_absolute",
    "--moe-token-dispatcher-type": "allgather",
    "--moe-token-drop-policy": "probs", "--log-interval": "10",
}
EXPECTED_BOOLS = {
    "--log-throughput", "--deterministic-mode",
    "--no-gradient-accumulation-fusion", "--no-masked-softmax-fusion",
    "--no-persist-layer-norm", "--no-bias-dropout-fusion",
    "--no-bias-gelu-fusion",
}
NEVER_EMITTED = {
    "--train-samples", "--lr-decay-samples", "--lr-warmup-samples",
    "--lr-warmup-fraction", "--recompute-granularity",
    "--recompute-method", "--recompute-num-layers",
    "--calculate-per-token-loss", "--split", "--test-data-path",
}


_counter = itertools.count()


def _argv(tmp_path, **overrides):
    tmp_path = tmp_path / f"case{next(_counter)}"
    tmp_path.mkdir(parents=True, exist_ok=True)
    megatron = tmp_path / "Megatron-LM"; megatron.mkdir(exist_ok=True)
    (megatron / "pretrain_gpt.py").write_text("# entry\n")
    for name in ("train", "valid"):
        (tmp_path / f"data_{name}.bin").write_text("bin\n")
        (tmp_path / f"data_{name}.idx").write_text("idx\n")
    tokenizer = tmp_path / "tokenizer"; tokenizer.mkdir(exist_ok=True)
    sitecustomize = tmp_path / "sitecustomize"; sitecustomize.mkdir(exist_ok=True)
    (sitecustomize / "sitecustomize.py").write_text("# bootstrap\n")
    plan = write_plan(
        default_protocol(arm_ids=("M0", "M2", "M3"), token_budget=13107200,
                         data_manifest_sha256="a" * 64,
                         seed_provenance="power-calculated"),
        tmp_path / "plan.json")
    cell = next(c["cell_id"] for c in plan["cells"]
                if c["arm_id"] == "M3" and c["capacity_name"] == "stress_075")
    values = dict(megatron_root=megatron, megatron_script=None,
                  nproc_per_node=1, device_ids=None,
                  data_train_prefix=tmp_path / "data_train",
                  data_valid_prefix=tmp_path / "data_valid",
                  tokenizer_dir=tokenizer, sitecustomize_dir=sitecustomize)
    values.update(overrides)
    return build_run_command(plan, cell, LaunchConfig(**values))


def test_builder_emits_full_frozen_config(tmp_path):
    command = _argv(tmp_path)
    argv = command["argv"]
    pairs = dict(zip(argv, argv[1:]))
    for flag, value in EXPECTED_PAIRS.items():
        assert pairs.get(flag) == value, flag
        assert argv.count(flag) == 1, flag
    for flag in EXPECTED_BOOLS:
        assert argv.count(flag) == 1, flag
    for flag in NEVER_EMITTED:
        assert flag not in argv, flag
    assert command["env"]["MOE_SDPA"] == "1"


def test_allowlist_empty_and_overrides_refused(tmp_path):
    assert ALLOWED_EXTRA_ARGS == {}
    for flag in list(EXPECTED_PAIRS) + sorted(EXPECTED_BOOLS) + sorted(NEVER_EMITTED):
        assert flag in OWNED_FLAGS, flag
        with pytest.raises(BenchError, match="owned|denied"):
            _argv(tmp_path, extra_args=(f"{flag}=1",))


def test_protocol_fields_equality_frozen(tmp_path):
    protocol = default_protocol()
    for field, bad in (("micro_batch_size", 2), ("global_batch_size", 16),
                       ("train_iters", 400), ("num_attention_heads", 8),
                       ("transformer_impl", "transformer_engine"),
                       ("weight_decay", 0.0), ("adam_eps", 1e-6)):
        with pytest.raises(BenchError, match=field):
            dataclasses.replace(protocol, **{field: bad}).validate()
