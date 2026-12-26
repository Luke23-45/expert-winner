"""CPU integration tests for the Megatron adapter controller hooks.

Exercises ``moe_bench.bench.adapters.megatron_62c063f2.install`` against a
faithful mock of the pinned Megatron-Core ``62c063f2`` router, Float16Module
buffer marker, ``finalize_model_grads``, and optimizer step surface.
"""

from __future__ import annotations

import contextlib
import math
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch

import moe_bench.bench.adapters.megatron_62c063f2 as adapter
from moe_bench.bench.controllers.id_balancing import update_id_bias
from moe_bench.bench.telemetry import iter_telemetry
from moe_bench.data.errors import BenchError


@dataclass
class FakeRouterConfig:
    num_moe_experts: int = 4
    moe_router_topk: int = 2
    moe_router_load_balancing_type: str = "none"
    moe_router_score_function: str = "sigmoid"
    moe_router_enable_expert_bias: bool = False
    # Native bias update disabled by default; signed-bias arms
    # (admitted/requested) pass the frozen 0.001 explicitly.
    moe_router_bias_update_rate: float = 0.0
    moe_aux_loss_coeff: float = 0.0
    moe_expert_capacity_factor: float | None = None
    moe_token_drop_policy: str = "probs"
    moe_pad_expert_input_to_capacity: bool = False
    moe_router_fusion: bool = False
    moe_router_num_groups: int | None = None
    moe_router_group_topk: int | None = None
    moe_router_pre_softmax: bool = False
    moe_router_topk_scaling_factor: float | None = None
    moe_router_force_load_balancing: bool = False
    moe_router_force_biased: float | None = None
    sequence_parallel: bool = False


def _install_fake_megatron(monkeypatch, tmp_path: Path):
    """Build synthetic megatron.* modules matching pinned 62c063f2 signatures."""

    def get_capacity(num_tokens: int, num_experts: int, capacity_factor: float) -> int:
        return math.ceil((num_tokens / num_experts) * capacity_factor)

    def topk_routing_with_score_function(
        logits: torch.Tensor,
        topk: int,
        use_pre_softmax: bool = False,
        num_groups=None,
        group_topk=None,
        scaling_factor=None,
        score_function: str = "sigmoid",
        expert_bias: torch.Tensor | None = None,
        fused: bool = False,
        router_replay=None,
        dense_output: bool = False,
        precomputed_indices: torch.Tensor | None = None,
        topk_indices=None,
    ):
        assert not (fused and precomputed_indices is not None)
        scores = (
            torch.sigmoid(logits.float())
            if score_function == "sigmoid"
            else torch.softmax(logits, dim=-1, dtype=torch.float32)
        )
        if precomputed_indices is not None:
            top_indices = precomputed_indices
            selected_scores = torch.gather(scores, dim=1, index=top_indices)
        elif expert_bias is not None:
            _, top_indices = torch.topk(scores + expert_bias.float(), k=topk, dim=1)
            selected_scores = torch.gather(scores, dim=1, index=top_indices)
        else:
            selected_scores, top_indices = torch.topk(scores, k=topk, dim=1)
        probs = (
            selected_scores / (selected_scores.sum(dim=-1, keepdim=True) + 1e-20)
            if topk > 1
            else selected_scores
        )
        if scaling_factor:
            probs = probs * scaling_factor
        probs = probs.type_as(logits)
        routing_probs = torch.zeros_like(logits).scatter(1, top_indices, probs)
        routing_map = torch.zeros_like(logits).int().scatter(1, top_indices, 1).bool()
        return routing_probs, routing_map

    def apply_router_token_dropping(
        routing_probs: torch.Tensor,
        routing_map: torch.Tensor,
        router_topk: int,
        capacity_factor: float,
        drop_policy: str = "probs",
        pad_to_capacity: bool = False,
    ):
        num_tokens, num_experts = routing_probs.shape
        expert_capacity = get_capacity(
            num_tokens=num_tokens * router_topk,
            num_experts=num_experts,
            capacity_factor=capacity_factor,
        )
        if expert_capacity > num_tokens:
            capacity_mask = torch.ones_like(routing_probs, dtype=torch.bool)
        else:
            _, capacity_indices = torch.topk(
                routing_probs, k=expert_capacity, dim=0, sorted=False
            )
            capacity_mask = torch.zeros_like(routing_probs).scatter(0, capacity_indices, 1).bool()
        final_map = torch.logical_and(routing_map, capacity_mask)
        final_probs = routing_probs * final_map
        return final_probs, final_map

    class TopKRouter(torch.nn.Module):
        def __init__(self, config: FakeRouterConfig):
            super().__init__()
            self.config = config
            self.topk = config.moe_router_topk
            self.routing_type = config.moe_router_load_balancing_type
            self.score_function = config.moe_router_score_function
            self.is_hash_layer = False
            self.frozen_expert_bias = False
            self.router_replay = None
            # Pinned semantics: layer_number is 1-indexed (first
            # transformer layer); adapter emits layer_id 0 for it.
            self.layer_number = 1
            # A real parameter so D8 initial-weight capture has state to
            # checksum (buffers alone are excluded by design).
            self.gate_weight = torch.nn.Parameter(torch.zeros(2, 2))
            if config.moe_router_enable_expert_bias:
                self.register_buffer(
                    "local_tokens_per_expert",
                    torch.zeros(config.num_moe_experts, dtype=torch.int64),
                    persistent=False,
                )
                self.register_buffer(
                    "expert_bias",
                    torch.zeros(config.num_moe_experts, dtype=torch.float32),
                )
            else:
                self.local_tokens_per_expert = None
                self.expert_bias = None

        def _maintain_float32_expert_bias(self):
            if getattr(self, "expert_bias", None) is not None and self.expert_bias.dtype != torch.float32:
                self.expert_bias.data = self.expert_bias.data.to(torch.float32)

        def forward(self, logits: torch.Tensor, padding_mask=None, *args, **kwargs):
            self._maintain_float32_expert_bias()
            return self.routing(logits, padding_mask=padding_mask, *args, **kwargs)

        def _load_from_state_dict(self, *args, **kwargs):
            self._maintain_float32_expert_bias()
            return super()._load_from_state_dict(*args, **kwargs)

        def _save_to_state_dict(self, *args, **kwargs):
            self._maintain_float32_expert_bias()
            return super()._save_to_state_dict(*args, **kwargs)

        def _apply_expert_bias(self, routing_map: torch.Tensor, padding_mask=None):
            if self.config.moe_router_enable_expert_bias and torch.is_grad_enabled():
                selected = routing_map
                if padding_mask is not None:
                    selected = selected & (~padding_mask.reshape(-1)).unsqueeze(-1)
                self.local_tokens_per_expert += selected.sum(dim=0, dtype=torch.int64)

        def routing(self, logits: torch.Tensor, padding_mask=None, *args, **kwargs):
            flat = logits.view(-1, self.config.num_moe_experts)
            flat_mask = None if padding_mask is None else padding_mask.reshape(-1)
            probs, routing_map = router_mod.topk_routing_with_score_function(
                flat,
                self.topk,
                use_pre_softmax=self.config.moe_router_pre_softmax,
                num_groups=self.config.moe_router_num_groups,
                group_topk=self.config.moe_router_group_topk,
                scaling_factor=self.config.moe_router_topk_scaling_factor,
                score_function=self.score_function,
                expert_bias=self.expert_bias,
                fused=self.config.moe_router_fusion,
                router_replay=self.router_replay,
            )
            if self.config.moe_expert_capacity_factor is not None:
                probs, routing_map = router_mod.apply_router_token_dropping(
                    probs,
                    routing_map,
                    router_topk=self.topk,
                    capacity_factor=self.config.moe_expert_capacity_factor,
                    drop_policy=self.config.moe_token_drop_policy,
                    pad_to_capacity=self.config.moe_pad_expert_input_to_capacity,
                )
            self._apply_expert_bias(routing_map, padding_mask=flat_mask)
            return probs, routing_map

    def mark_keep_in_fp32(tensor: torch.Tensor) -> torch.Tensor:
        tensor.keep_in_fp32 = True
        return tensor

    def convert_module_to_dtype_except_fp32_marked(module: torch.nn.Module, dtype: torch.dtype):
        return module._apply(
            lambda t: t.to(dtype)
            if t.is_floating_point() and not getattr(t, "keep_in_fp32", False)
            else t
        )

    class ChainedOptimizer:
        def __init__(self, succeed: bool = True):
            self.succeed = succeed

        def step(self):
            return self.succeed, 1.0, 0

    class MixedPrecisionOptimizer:
        def __init__(self, succeed: bool = True):
            self.succeed = succeed

        def step(self):
            return self.succeed, 1.0, 0

    class FP32Optimizer:
        def step(self):
            return True, 1.0, 0

    def reset_model_temporary_tensors(config, model):
        for chunk in model:
            for mod in chunk.modules():
                if getattr(mod, "local_tokens_per_expert", None) is not None:
                    mod.local_tokens_per_expert.zero_()

    # Build module tree in sys.modules via monkeypatch.
    megatron_pkg = types.ModuleType("megatron")
    core_pkg = types.ModuleType("megatron.core")
    transformer_pkg = types.ModuleType("megatron.core.transformer")
    module_mod = types.ModuleType("megatron.core.transformer.module")
    module_mod.mark_keep_in_fp32 = mark_keep_in_fp32
    module_mod.convert_module_to_dtype_except_fp32_marked = convert_module_to_dtype_except_fp32_marked

    moe_pkg = types.ModuleType("megatron.core.transformer.moe")
    moe_utils_mod = types.ModuleType("megatron.core.transformer.moe.moe_utils")
    moe_utils_mod.get_capacity = get_capacity
    moe_utils_mod.topk_routing_with_score_function = topk_routing_with_score_function
    moe_utils_mod.apply_router_token_dropping = apply_router_token_dropping

    router_mod = types.ModuleType("megatron.core.transformer.moe.router")
    router_mod.TopKRouter = TopKRouter
    router_mod.topk_routing_with_score_function = topk_routing_with_score_function
    router_mod.apply_router_token_dropping = apply_router_token_dropping

    dist_pkg = types.ModuleType("megatron.core.distributed")
    finalize_mod = types.ModuleType("megatron.core.distributed.finalize_model_grads")
    finalize_mod._update_router_expert_bias = lambda *a, **kw: None
    finalize_mod.reset_model_temporary_tensors = reset_model_temporary_tensors

    opt_pkg = types.ModuleType("megatron.core.optimizer")
    opt_mod = types.ModuleType("megatron.core.optimizer.optimizer")
    opt_mod.ChainedOptimizer = ChainedOptimizer
    opt_mod.MixedPrecisionOptimizer = MixedPrecisionOptimizer
    opt_mod.FP32Optimizer = FP32Optimizer

    utils_mod = types.ModuleType("megatron.core.utils")
    utils_mod.get_attr_wrapped_model = lambda chunk, attr: getattr(chunk, attr)

    parallel_mod = types.ModuleType("megatron.core.parallel_state")
    parallel_mod.get_tensor_and_data_parallel_group = lambda with_context_parallel=True: None
    parallel_mod.get_model_parallel_group = lambda check_initialized=False: None

    dpa_mod = types.ModuleType("megatron.core.transformer.dot_product_attention")

    class FakeDotProductAttention:
        _moe_bench_sdpa_cache_installed = False

        def forward(self, *args, **kwargs):
            raise AssertionError("original forward should not run when MOE_SDPA=1")

    dpa_mod.DotProductAttention = FakeDotProductAttention

    training_pkg = types.ModuleType("megatron.training")
    training_mod = types.ModuleType("megatron.training.training")
    training_mod.evaluate_and_print_results = lambda *a, **kw: ("ran", a[0])

    for name, mod in (
        ("megatron", megatron_pkg),
        ("megatron.core", core_pkg),
        ("megatron.core.transformer", transformer_pkg),
        ("megatron.core.transformer.dot_product_attention", dpa_mod),
        ("megatron.core.transformer.module", module_mod),
        ("megatron.core.transformer.moe", moe_pkg),
        ("megatron.core.transformer.moe.moe_utils", moe_utils_mod),
        ("megatron.core.transformer.moe.router", router_mod),
        ("megatron.core.distributed", dist_pkg),
        ("megatron.core.distributed.finalize_model_grads", finalize_mod),
        ("megatron.core.optimizer", opt_pkg),
        ("megatron.core.optimizer.optimizer", opt_mod),
        ("megatron.core.utils", utils_mod),
        ("megatron.core.parallel_state", parallel_mod),
        ("megatron.training", training_pkg),
        ("megatron.training.training", training_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    fake_root = tmp_path / "Megatron-LM"
    fake_root.mkdir(exist_ok=True)
    monkeypatch.setattr(adapter, "verify_checkout", lambda root: "62c063f2")
    monkeypatch.setattr(adapter, "audit_pinned_source", lambda root: [])
    monkeypatch.setattr(adapter, "gate_audit", lambda results: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a, **kw: "FakeGPU")

    # Reset adapter module globals for isolated test execution.
    monkeypatch.setattr(adapter, "_INSTALLED", False)
    monkeypatch.setattr(adapter, "_CONFIG", None)
    monkeypatch.setattr(adapter, "_WRITER", None)
    monkeypatch.setattr(adapter, "_PENDING_RECORDS", [])
    monkeypatch.setattr(adapter, "_IN_OPTIMIZER_STEP", False)
    monkeypatch.setattr(adapter, "_UPDATE_COUNTER", {"step": 0})
    monkeypatch.setattr(adapter, "_FIRST_BATCH_HASH", None)
    monkeypatch.setattr(adapter, "_PAIRING_WRITTEN", False)
    monkeypatch.setattr(adapter, "_SDPA_MASK_CACHE", None)
    monkeypatch.setattr(adapter, "_EVALUATED_VALID_ITERS", set())
    monkeypatch.setattr(adapter.atexit, "register", lambda fn: None)

    return types.SimpleNamespace(
        root=fake_root,
        router_mod=router_mod,
        finalize_mod=finalize_mod,
        opt_mod=opt_mod,
        module_mod=module_mod,
        dpa_mod=dpa_mod,
        training_mod=training_mod,
    )


def _setup_env(monkeypatch, fake_root: Path, tel_dir: Path, arm: str, **extra: str):
    env = {
        "MOE_BENCH_EXPERIMENT": "1",
        "MOE_BENCH_ARM": arm,
        "MOE_BENCH_SCOPE": "global",
        "MOE_BENCH_TELEMETRY_DIR": str(tel_dir),
        "MOE_BENCH_RUN_ID": "cell-test",
        "MOE_BENCH_SEED": "17",
        "MEGATRON_ROOT": str(fake_root),
        "MOE_SDPA": "1",
    }
    env.update(extra)
    for key in (
        "MOE_BENCH_QB_HISTOGRAM_BINS",
        "MOE_BENCH_ID_INTEGRAL_GAIN",
        "MOE_BENCH_ID_DERIVATIVE_GAIN",
        "MOE_BENCH_PLAN_KIND",
        "MOE_BENCH_AUX_LOSS_COEFF",
    ):
        if key not in env:
            monkeypatch.delenv(key, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)


def test_m4_qb_adapter_unbiased_weights_microbatch_accumulation_and_no_drop(monkeypatch, tmp_path):
    tel_dir = tmp_path / "tel_qb"
    fake = _install_fake_megatron(monkeypatch, tmp_path)
    _setup_env(monkeypatch, fake.root, tel_dir, "qb", MOE_BENCH_QB_HISTOGRAM_BINS="1000")
    adapter.install()

    cfg = FakeRouterConfig(num_moe_experts=4, moe_router_topk=2, moe_expert_capacity_factor=None)
    router = fake.router_mod.TopKRouter(cfg)
    assert cfg.moe_router_enable_expert_bias is True
    assert cfg.moe_router_load_balancing_type == "none"

    # Give non-zero expert_bias so selection changes, and verify probs remain unbiased.
    with torch.no_grad():
        router.expert_bias.copy_(torch.tensor([1.0, -1.0, 0.0, 0.0]))

    logits1 = torch.tensor([[0.0, 1.5, 0.2, -0.5], [1.0, 0.2, 0.3, -0.1]], dtype=torch.float32)
    mask1 = torch.tensor([False, True], dtype=torch.bool)  # second token is padding
    probs1, rmap1 = router.routing(logits1, padding_mask=mask1)

    # First token: biased scores = sigmoid(logits[0]) + [1, -1, 0, 0] -> selects E0 & E2.
    s0 = torch.sigmoid(logits1[0])
    expected_w0 = s0[[0, 2]] / (s0[[0, 2]].sum() + 1e-20)
    assert torch.allclose(probs1[0, [0, 2]], expected_w0, atol=1e-6)
    assert probs1[0, [1, 3]].abs().max().item() == 0.0
    assert rmap1[0].tolist() == [True, False, True, False]
    assert int(router._moe_bench_qb_token_count.item()) == 1

    # Second microbatch (no mask, 3 valid tokens).
    logits2 = torch.randn(3, 4)
    router.routing(logits2)
    assert int(router._moe_bench_qb_token_count.item()) == 4

    opt = fake.opt_mod.ChainedOptimizer(succeed=True)
    fake.finalize_mod._update_router_expert_bias([router], cfg)
    fake.finalize_mod.reset_model_temporary_tensors(cfg, [router])
    opt.step()
    adapter.flush()

    assert int(router._moe_bench_qb_token_count.item()) == 0
    assert int(router._moe_bench_qb_histogram.sum().item()) == 0
    assert router.expert_bias.mean().item() == pytest.approx(0.0, abs=1e-6)

    rows = list(iter_telemetry(tel_dir / "rank00000.jsonl"))
    assert len(rows) == 1
    row = rows[0]
    assert row["schema_version"] == 3
    assert row["controller_input"] == "score_margin"
    assert row["requested_counts"] == row["admitted_counts"]
    assert row["dropped_total"] == 0
    assert row["controller_metrics"]["controller"] == "kimi_qb"
    assert row["controller_metrics"]["global_valid_tokens"] == 4
    assert row["controller_metrics"]["score_space"] == "sigmoid"
    assert row["controller_metrics"]["bias_space"] == (
        "sigmoid_score_plus_bias_selection_only"
    )
    assert row["controller_metrics"]["histogram_scope"] == (
        "pooled_global_batch_tp_dp_cp"
    )
    assert row["controller_metrics"]["optimizer_update_applied"] is True


def test_m4_qb_adapter_rejects_unsupported_modes(monkeypatch, tmp_path):
    tel_dir = tmp_path / "tel_qb_bad"
    fake = _install_fake_megatron(monkeypatch, tmp_path)
    _setup_env(monkeypatch, fake.root, tel_dir, "qb", MOE_BENCH_QB_HISTOGRAM_BINS="1000")
    adapter.install()

    logits = torch.zeros(2, 4)
    for bad_kwargs, match in (
        ({"moe_router_fusion": True}, "fusion"),
        ({"moe_router_num_groups": 2}, "group-limited"),
        ({"moe_router_score_function": "softmax"}, "sigmoid"),
        ({"moe_router_pre_softmax": True}, "pre-softmax"),
        ({"moe_router_force_load_balancing": True}, "forced"),
    ):
        cfg = FakeRouterConfig(**bad_kwargs)
        # Score-function drift is now caught at construction against the
        # actual config; other modes at routing. Either is fail-closed.
        with pytest.raises(RuntimeError, match=match):
            router = fake.router_mod.TopKRouter(cfg)
            router.routing(logits)


def test_m6_id_requested_uses_pre_drop_counts_keeps_fp32_and_skips_frozen_eval(monkeypatch, tmp_path):
    tel_dir = tmp_path / "tel_id"
    fake = _install_fake_megatron(monkeypatch, tmp_path)
    _setup_env(
        monkeypatch,
        fake.root,
        tel_dir,
        "id_requested",
        MOE_BENCH_ID_INTEGRAL_GAIN="0.006",
        MOE_BENCH_ID_DERIVATIVE_GAIN="0.006",
    )
    adapter.install()

    cfg = FakeRouterConfig(num_moe_experts=4, moe_router_topk=2, moe_expert_capacity_factor=0.75)
    router = fake.router_mod.TopKRouter(cfg)
    assert getattr(router._moe_bench_id_previous_error, "keep_in_fp32", False) is True
    # Worsening-gate state initializes to exactly zero and is checkpoint
    # state (persistent buffer) from construction.
    assert torch.equal(router._moe_bench_id_previous_error, torch.zeros(4))
    assert torch.equal(
        router.state_dict()["_moe_bench_id_previous_error"], torch.zeros(4)
    )

    # Simulate Float16Module conversion to fp16: _moe_bench_id_previous_error must stay float32.
    fake.module_mod.convert_module_to_dtype_except_fp32_marked(router, torch.half)
    assert router._moe_bench_id_previous_error.dtype == torch.float32

    # Frozen and eval routers must not be collected or updated.
    frozen_router = fake.router_mod.TopKRouter(cfg)
    frozen_router.frozen_expert_bias = True
    eval_router = fake.router_mod.TopKRouter(cfg)
    eval_router.eval()

    # Skewed logits: every token picks E0 & E1 -> R=[4,4,0,0], capacity=ceil(4*2/4*0.75)=2 -> A=[2,2,0,0].
    logits = torch.tensor([[5.0, 4.0, -5.0, -5.0]] * 4, dtype=torch.float32)
    router(logits)
    opt = fake.opt_mod.MixedPrecisionOptimizer(succeed=True)
    fake.finalize_mod._update_router_expert_bias([router, frozen_router, eval_router], cfg)
    fake.finalize_mod.reset_model_temporary_tensors(cfg, [router])
    opt.step()

    expected_r = update_id_bias(
        torch.tensor([4, 4, 0, 0], dtype=torch.int64),
        torch.zeros(4),
        torch.zeros(4),
        integral_gain=0.006,
        derivative_gain=0.006,
    )
    assert torch.allclose(router.expert_bias, expected_r.bias, atol=1e-6)
    assert torch.allclose(router._moe_bench_id_previous_error, expected_r.error, atol=1e-6)
    assert router._moe_bench_id_previous_error.dtype == torch.float32
    assert torch.equal(frozen_router.expert_bias, torch.zeros(4))
    assert torch.equal(eval_router.expert_bias, torch.zeros(4))

    # Checkpoint state_dict / load_state_dict round-trip preserves fp32 e_prev and bias.
    saved = router.state_dict()
    assert saved["_moe_bench_id_previous_error"].dtype == torch.float32
    restored = fake.router_mod.TopKRouter(cfg)
    fake.module_mod.convert_module_to_dtype_except_fp32_marked(restored, torch.half)
    restored.load_state_dict(saved)
    assert restored._moe_bench_id_previous_error.dtype == torch.float32
    assert torch.allclose(restored._moe_bench_id_previous_error, router._moe_bench_id_previous_error)

    # Empty observation (all-padded batch) preserves bias and e_prev.
    prev_bias_before = router.expert_bias.clone()
    prev_err_before = router._moe_bench_id_previous_error.clone()
    router(logits, padding_mask=torch.ones(4, dtype=torch.bool))
    fake.finalize_mod._update_router_expert_bias([router], cfg)
    fake.finalize_mod.reset_model_temporary_tensors(cfg, [router])
    opt.step()
    assert torch.equal(router.expert_bias, prev_bias_before)
    assert torch.equal(router._moe_bench_id_previous_error, prev_err_before)
    adapter.flush()

    rows = list(iter_telemetry(tel_dir / "rank00000.jsonl"))
    assert len(rows) == 2
    assert rows[0]["requested_counts"] == [4, 4, 0, 0]
    assert rows[0]["admitted_counts"] == [2, 2, 0, 0]
    assert rows[0]["controller_metrics"]["optimizer_update_applied"] is True
    assert rows[1]["controller_metrics"]["update_applied"] is False


def test_skipped_optimizer_step_preserves_telemetry_and_raises(monkeypatch, tmp_path):
    tel_dir = tmp_path / "tel_skip"
    fake = _install_fake_megatron(monkeypatch, tmp_path)
    _setup_env(
        monkeypatch,
        fake.root,
        tel_dir,
        "id_requested",
        MOE_BENCH_ID_INTEGRAL_GAIN="0.006",
        MOE_BENCH_ID_DERIVATIVE_GAIN="0.006",
    )
    adapter.install()

    cfg = FakeRouterConfig(num_moe_experts=4, moe_router_topk=2, moe_expert_capacity_factor=None)
    router = fake.router_mod.TopKRouter(cfg)
    logits = torch.tensor([[3.0, 2.0, -2.0, -3.0]] * 2, dtype=torch.float32)

    # Step 1 succeeds.
    router.routing(logits)
    fake.finalize_mod._update_router_expert_bias([router], cfg)
    fake.finalize_mod.reset_model_temporary_tensors(cfg, [router])
    fake.opt_mod.ChainedOptimizer(succeed=True).step()
    bias_after_step1 = router.expert_bias.detach().clone()
    prev_error_after_step1 = router._moe_bench_id_previous_error.detach().clone()

    # Step 2 skips (e.g. fp16 overflow): must preserve skip row in telemetry and fail closed.
    router.routing(logits)
    fake.finalize_mod._update_router_expert_bias([router], cfg)
    fake.finalize_mod.reset_model_temporary_tensors(cfg, [router])
    with pytest.raises(BenchError, match="optimizer step skipped"):
        fake.opt_mod.ChainedOptimizer(succeed=False).step()

    rows = list(iter_telemetry(tel_dir / "rank00000.jsonl"))
    assert len(rows) == 2
    assert rows[0]["step"] == 1
    assert rows[0]["controller_metrics"]["optimizer_update_applied"] is True
    assert rows[1]["step"] == 2
    assert rows[1]["controller_metrics"]["optimizer_update_applied"] is False
    # D0 rollback: controller state mutated in the finalizer is
    # restored to its pre-step-2 snapshot on the skipped step.
    assert torch.equal(router.expert_bias.detach(), bias_after_step1)
    assert torch.equal(
        router._moe_bench_id_previous_error.detach(), prev_error_after_step1
    )


def test_matched_m2_and_m3_arms_signal_contract(monkeypatch, tmp_path):
    results = {}
    for arm, cap in (("admitted", None), ("requested", None), ("admitted", 0.75), ("requested", 0.75)):
        tel_dir = tmp_path / f"tel_{arm}_{cap}"
        fake = _install_fake_megatron(monkeypatch, tmp_path)
        _setup_env(monkeypatch, fake.root, tel_dir, arm)
        adapter.install()

        cfg = FakeRouterConfig(
            num_moe_experts=4, moe_router_topk=2,
            moe_expert_capacity_factor=cap,
            moe_router_bias_update_rate=0.001,
        )
        router = fake.router_mod.TopKRouter(cfg)
        logits = torch.tensor([[5.0, 4.0, -5.0, -5.0]] * 4, dtype=torch.float32)
        router.routing(logits)
        fake.finalize_mod._update_router_expert_bias([router], cfg)
        fake.finalize_mod.reset_model_temporary_tensors(cfg, [router])
        fake.opt_mod.FP32Optimizer().step()
        adapter.flush()
        rows = list(iter_telemetry(tel_dir / "rank00000.jsonl"))
        results[(arm, cap)] = (router.expert_bias.clone(), rows[0])

    # No-drop negative control: M2 and M3 biases coincide identically.
    assert torch.equal(results[("admitted", None)][0], results[("requested", None)][0])
    # Step 1: requested counts recorded for MEASUREMENT on both arms.
    # Controller input separation is enforced in the adapter by
    # CONTROLLER_INPUT_ARMS; sign updates coincide on this fixture.
    assert results[("admitted", 0.75)][1]["requested_counts"] == [4, 4, 0, 0]
    assert results[("requested", 0.75)][1]["requested_counts"] == [4, 4, 0, 0]
    assert results[("requested", 0.75)][1]["admitted_counts"] == [2, 2, 0, 0]


def test_m2_controller_input_not_contaminated_by_requested_counts(monkeypatch, tmp_path):
    """Requested vs admitted sign updates DIFFER on this fixture.

    Top-1, 40 tokens, counts R=[18,9,9,4] (mean 10): requested signs
    (underloaded positive) = [-,+,+,+]. Capacity ceil(40/4*0.8)=8 gives
    A=[8,8,8,4] (mean 7): admitted signs = [-,-,-,+]. Experts 1,2 flip.
    M2 must follow admitted; M3 must follow requested. If measurement
    capture leaked into M2's controller, its bias would match M3's.
    """
    biases = {}
    for arm in ("admitted", "requested"):
        tel_dir = tmp_path / f"tel_contam_{arm}"
        fake = _install_fake_megatron(monkeypatch, tmp_path)
        _setup_env(monkeypatch, fake.root, tel_dir, arm)
        adapter.install()
        cfg = FakeRouterConfig(
            num_moe_experts=4, moe_router_topk=1, moe_expert_capacity_factor=0.8,
            moe_router_bias_update_rate=0.001,
        )
        router = fake.router_mod.TopKRouter(cfg)
        counts = [18, 9, 9, 4]
        logits = torch.full((40, 4), -5.0)
        row = 0
        for expert, count in enumerate(counts):
            logits[row:row + count, expert] = 5.0
            row += count
        router.routing(logits)
        fake.finalize_mod._update_router_expert_bias([router], cfg)
        fake.finalize_mod.reset_model_temporary_tensors(cfg, [router])
        fake.opt_mod.FP32Optimizer().step()
        adapter.flush()
        rows = list(iter_telemetry(tel_dir / "rank00000.jsonl"))
        assert rows[0]["requested_counts"] == counts
        assert rows[0]["admitted_counts"] == [8, 8, 8, 4]
        biases[arm] = router.expert_bias.clone()

    rate = 0.001  # frozen signed-bias rate passed to FakeRouterConfig
    assert torch.allclose(
        biases["admitted"], torch.tensor([-rate, -rate, -rate, rate]), atol=1e-6
    )
    assert torch.allclose(
        biases["requested"], torch.tensor([-rate, rate, rate, rate]), atol=1e-6
    )
    assert not torch.equal(biases["admitted"], biases["requested"])


def test_m0_m1_measurement_only_bias_never_mutates_and_routing_unmodified(
    monkeypatch, tmp_path
):
    """Step 3 bias decision: bias ON for telemetry, zero, never updated.

    Routing probs/map must equal the bias-free reference exactly, bias
    stays exactly zero across steps, and telemetry rows are recorded.
    """
    logits = torch.tensor(
        [[5.0, 4.0, -5.0, -5.0], [0.1, 0.4, 0.3, -0.2], [-1.0, 2.0, 0.0, 0.5]],
        dtype=torch.float32,
    )
    for arm, load_type, extra in (
        ("none", "none", {}),
        ("aux_loss", "aux_loss", {"MOE_BENCH_AUX_LOSS_COEFF": "0.01"}),
    ):
        tel_dir = tmp_path / f"tel_{arm}"
        fake = _install_fake_megatron(monkeypatch, tmp_path)
        _setup_env(monkeypatch, fake.root, tel_dir, arm, **extra)
        adapter.install()

        cfg = FakeRouterConfig(
            num_moe_experts=4,
            moe_router_topk=2,
            moe_router_load_balancing_type=load_type,
            moe_expert_capacity_factor=0.75,
            moe_aux_loss_coeff=0.01 if arm == "aux_loss" else 0.0,
        )
        router = fake.router_mod.TopKRouter(cfg)
        # Adapter provisions measurement-only bias state.
        assert cfg.moe_router_enable_expert_bias is True
        assert cfg.moe_router_load_balancing_type == load_type
        assert torch.equal(router.expert_bias, torch.zeros(4))

        # Exact core identity: zero bias in the pinned helper selects
        # and weights identically to no bias at all.
        zero_probs, zero_map = fake.router_mod.topk_routing_with_score_function(
            logits, 2, score_function="sigmoid", expert_bias=torch.zeros(4)
        )
        none_probs, none_map = fake.router_mod.topk_routing_with_score_function(
            logits, 2, score_function="sigmoid", expert_bias=None
        )
        assert torch.equal(zero_map, none_map)
        assert torch.equal(zero_probs, none_probs)

        for _ in range(2):
            probs, routing_map = router.routing(logits)
            # Bias-free reference: same pinned helper, expert_bias=None.
            ref_probs, ref_map = fake.router_mod.topk_routing_with_score_function(
                logits, 2, score_function="sigmoid", expert_bias=None
            )
            # Capacity dropping applies after selection in both paths;
            # compare selection via a no-capacity reference router call
            # is not needed: probs support must match the dropped map.
            assert torch.equal(routing_map, routing_map & ref_map)
            assert torch.allclose(
                probs[routing_map], ref_probs[routing_map], atol=1e-6
            )
            fake.finalize_mod._update_router_expert_bias([router], cfg)
            fake.finalize_mod.reset_model_temporary_tensors(cfg, [router])
            fake.opt_mod.FP32Optimizer().step()
            assert torch.equal(router.expert_bias, torch.zeros(4))
        adapter.flush()

        rows = list(iter_telemetry(tel_dir / "rank00000.jsonl"))
        assert len(rows) == 2
        for row in rows:
            assert row["controller_input"] == arm
            assert row["bias_before"] == [0.0] * 4
            assert row["bias_after"] == [0.0] * 4
            assert row["requested_counts"] is not None
        # D8 pairing record captured at first finalize.
        import json

        pairing = json.loads(
            (tel_dir / "pairing_rank00000.json").read_text(encoding="utf-8")
        )
        assert pairing["seed"] == 17
        assert len(pairing["first_batch_hash"]) == 64
        assert len(pairing["initial_weight_checksum"]) == 64


def test_measurement_only_arm_rejects_nonzero_bias_and_bias_off_collects_nothing(
    monkeypatch, tmp_path
):
    tel_dir = tmp_path / "tel_none_nonzero"
    fake = _install_fake_megatron(monkeypatch, tmp_path)
    _setup_env(monkeypatch, fake.root, tel_dir, "none")
    adapter.install()
    cfg = FakeRouterConfig(num_moe_experts=4, moe_router_topk=2)
    router = fake.router_mod.TopKRouter(cfg)
    logits = torch.randn(3, 4)
    router.routing(logits)
    with torch.no_grad():
        router.expert_bias.copy_(torch.tensor([0.1, 0.0, 0.0, 0.0]))
    with pytest.raises(RuntimeError, match="nonzero expert bias"):
        fake.finalize_mod._update_router_expert_bias([router], cfg)

    # Why bias cannot be OFF for M0/M1 telemetry: a bias-off router has
    # no expert_bias/count buffers and is never collected, so the update
    # hook would stage no telemetry rows at all.
    bias_off = fake.router_mod.TopKRouter(cfg)
    bias_off.expert_bias = None
    bias_off.local_tokens_per_expert = None
    collected = adapter.collect_router_modules(
        [bias_off], lambda chunk, attr: getattr(chunk, attr)
    )
    assert collected == []


def test_pairing_hashes_match_across_arms_and_differ_with_init(
    monkeypatch, tmp_path
):
    import json

    logits = torch.tensor([[1.0, 0.0, -1.0, 0.5], [0.0, 2.0, 0.5, -0.5]])
    records = {}
    for arm, extra in (
        ("none", {}),
        ("requested", {}),
        ("aux_loss", {"MOE_BENCH_AUX_LOSS_COEFF": "0.01"}),
    ):
        tel_dir = tmp_path / f"tel_pair_{arm}"
        fake = _install_fake_megatron(monkeypatch, tmp_path)
        _setup_env(monkeypatch, fake.root, tel_dir, arm, **extra)
        adapter.install()
        cfg = FakeRouterConfig(
            num_moe_experts=4,
            moe_router_topk=2,
            moe_router_load_balancing_type=(
                "aux_loss" if arm == "aux_loss" else "none"
            ),
            moe_aux_loss_coeff=0.01 if arm == "aux_loss" else 0.0,
            moe_router_bias_update_rate=(
                0.001 if arm in ("admitted", "requested") else 0.0
            ),
        )
        router = fake.router_mod.TopKRouter(cfg)
        router.routing(logits)
        fake.finalize_mod._update_router_expert_bias([router], cfg)
        fake.finalize_mod.reset_model_temporary_tensors(cfg, [router])
        fake.opt_mod.FP32Optimizer().step()
        adapter.flush()
        records[arm] = json.loads(
            (tel_dir / "pairing_rank00000.json").read_text(encoding="utf-8")
        )
    # Same seed/init/first batch: identical hashes in every arm.
    assert len({r["first_batch_hash"] for r in records.values()}) == 1
    assert len({r["initial_weight_checksum"] for r in records.values()}) == 1

    # Different initial weights change the checksum (and, through the
    # logits the adapter hashes, a different first batch changes too).
    tel_dir = tmp_path / "tel_pair_diff"
    fake = _install_fake_megatron(monkeypatch, tmp_path)
    _setup_env(monkeypatch, fake.root, tel_dir, "none")
    adapter.install()
    cfg = FakeRouterConfig(num_moe_experts=4, moe_router_topk=2)
    router = fake.router_mod.TopKRouter(cfg)
    with torch.no_grad():
        router.gate_weight.fill_(1.0)
    router.routing(logits + 1.0)
    fake.finalize_mod._update_router_expert_bias([router], cfg)
    fake.finalize_mod.reset_model_temporary_tensors(cfg, [router])
    fake.opt_mod.FP32Optimizer().step()
    adapter.flush()
    different = json.loads(
        (tel_dir / "pairing_rank00000.json").read_text(encoding="utf-8")
    )
    assert different["first_batch_hash"] != records["none"]["first_batch_hash"]
    assert (
        different["initial_weight_checksum"]
        != records["none"]["initial_weight_checksum"]
    )


def test_eval_forward_does_not_pollute_telemetry_or_bias(monkeypatch, tmp_path):
    # Step 4: eval/no-grad forwards must not accumulate requested or
    # admitted counts, batch tokens, or mutate expert bias.
    tel_dir = tmp_path / "tel_eval"
    fake = _install_fake_megatron(monkeypatch, tmp_path)
    _setup_env(monkeypatch, fake.root, tel_dir, "requested")
    adapter.install()
    cfg = FakeRouterConfig(
        num_moe_experts=4, moe_router_topk=2,
        moe_expert_capacity_factor=0.75, moe_router_bias_update_rate=0.001,
    )
    router = fake.router_mod.TopKRouter(cfg)
    logits = torch.tensor([[5.0, 4.0, -5.0, -5.0]] * 4, dtype=torch.float32)
    router(logits)  # one training microbatch accumulates
    requested_before = router._mb_requested_counts.clone()
    admitted_before = router.local_tokens_per_expert.clone()
    batch_before = router._mb_batch_tokens
    bias_before = router.expert_bias.clone()
    router.eval()
    with torch.no_grad():
        router(logits)
        router(logits)
    router.train()
    with torch.no_grad():  # train mode but no grad: still not capture
        router(logits)
    assert torch.equal(router._mb_requested_counts, requested_before)
    assert torch.equal(router.local_tokens_per_expert, admitted_before)
    assert router._mb_batch_tokens == batch_before
    assert torch.equal(router.expert_bias, bias_before)
