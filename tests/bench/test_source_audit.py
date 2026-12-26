"""Gate-1 source audit against fixture checkouts and the real pinned tree.

The passing fixture below is HAND-WRITTEN literal content transcribed
from the pinned Megatron revision — it is deliberately NOT generated
from SOURCE_ANCHORS, so a wrong anchor cannot pass by construction
(that is how the dataclass-generated CLI flags were once anchored in
the wrong file).
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from moe_bench.bench.adapters.patch import PINNED_MEGATRON_COMMIT
from moe_bench.bench.adapters.source_audit import (
    SourceAnchor,
    audit_pinned_source,
    gate_audit,
)
from moe_bench.data.errors import BenchError

# Literal pinned-revision content (excerpts), written independently of
# the anchor list.
PINNED_FIXTURE: dict[str, str] = {
    "megatron/core/transformer/moe/router.py": (
        "class TopKRouter(Router):\n"
        "    def routing(\n"
        "        self,\n"
        "        logits: torch.Tensor,\n"
        "        padding_mask: Optional[torch.Tensor] = None,\n"
        "        input_ids: Optional[torch.Tensor] = None,\n"
        "    ):\n"
        "        probs, routing_map = topk_routing_with_score_function(\n"
        "            logits, self.topk, score_function=self.score_function,\n"
        "            expert_bias=self.expert_bias,\n"
        "            precomputed_indices=indices,\n"
        "        )\n"
        "        routing_probs, routing_map = apply_router_token_dropping(\n"
        "            probs, routing_map, self.topk,\n"
        "            self.config.moe_expert_capacity_factor, 'probs')\n"
        "        probs = self.apply_z_loss(logits, padding_mask=padding_mask)\n"
        "        probs, routing_map = self.quantile_balancing(logits, dense_output=dense_output)\n"
        "        self.local_tokens_per_expert = None\n"
        "        self.layer_number = None\n"
        "        self.tp_dp_cp_group = pg_collection.tp_dp_cp\n"
        "    def set_layer_number(self, layer_number: int):\n"
        '        """Set the layer number for the router."""\n'
        "        self.layer_number = layer_number\n"
        '        if getattr(self, "router_replay", None) is not None:\n'
        "            self.router_replay.layer_number = layer_number\n"
        "        elif self.score_function == \"sigmoid\":\n"
        "            pass\n"
        "    def apply_z_loss(self, logits, padding_mask: Optional[torch.Tensor] = None):\n"
        "        return logits\n"
        "    def _apply_expert_bias(\n"
        "        self, routing_map: torch.Tensor, padding_mask: Optional[torch.Tensor] = None\n"
        "    ):\n"
        "        pass\n"
        "    def quantile_balancing(\n"
        "        self, logits: torch.Tensor, dense_output: bool = False\n"
        "    ) -> tuple[torch.Tensor, torch.Tensor]:\n"
        "        pass\n"
    ),
    "megatron/core/transformer/transformer_layer.py": (
        "        layer_number: int = 1,\n"
        "            if isinstance(config.cp_comm_type, list):\n"
        "                # layer_number is 1-indexed, so we need to subtract 1 to "
        "get the correct index\n"
        "                attention_optional_kwargs[\"cp_comm_type\"] = config.cp_comm_type[\n"
        "                    self.layer_number - 1\n"
        "                ]\n"
        "        if hasattr(self.mlp, 'set_layer_number'):\n"
        "            self.mlp.set_layer_number(self.layer_number)\n"
    ),
    "megatron/core/transformer/moe/moe_utils.py": (
        "def get_capacity(\n"
        "    num_tokens: int, num_experts: int, capacity_factor: float, "
        "min_capacity: Optional[int] = None\n"
        ") -> int:\n"
        "    capacity = math.ceil((num_tokens / num_experts) * capacity_factor)\n"
        "    return capacity\n"
        "def switch_load_balancing_loss_func(\n"
        "    probs: torch.Tensor,\n"
        "    tokens_per_expert: torch.Tensor,\n"
        "    total_num_tokens: int,\n"
        "    topk: int,\n"
        ") -> torch.Tensor:\n"
        "    return probs\n"
        "def topk_routing_with_score_function(\n"
        "    logits: torch.Tensor,\n"
        "    topk: int,\n"
        "    precomputed_indices: Optional[torch.Tensor] = None,\n"
        ") -> Tuple[torch.Tensor, torch.Tensor]:\n"
        "    pass\n"
        "def apply_router_token_dropping(\n"
        "    routing_probs: torch.Tensor,\n"
        "    routing_map: torch.Tensor,\n"
        "    router_topk: int,\n"
        "    capacity_factor: float,\n"
        "    drop_policy: str = \"probs\",\n"
        "    pad_to_capacity: bool = False,\n"
        ") -> Tuple[torch.Tensor, torch.Tensor]:\n"
        "    pass\n"
    ),
    "megatron/core/transformer/transformer_config.py": (
        '    moe_router_load_balancing_type: Union[str, List[str]] = "aux_loss"\n'
        "    moe_router_score_function: Literal['softmax', 'sigmoid',"
        ' \'sqrtsoftplus\'] = "softmax"\n'
        "    moe_router_enable_expert_bias: bool = False\n"
        "    moe_router_bias_update_rate: float = 1e-3\n"
        "    moe_aux_loss_coeff: Union[float, List[float]] = 0.0\n"
    ),
    "megatron/core/distributed/finalize_model_grads.py": (
        "def _update_router_expert_bias(\n"
        "    model: List[torch.nn.Module],\n"
        "    config: TransformerConfig,\n"
        "    tp_dp_cp_group: Optional[torch.distributed.ProcessGroup] = None,\n"
        "):\n"
        "    if config.moe_router_enable_expert_bias:\n"
        "        bias = module.expert_bias\n"
        "def reset_model_temporary_tensors(config: TransformerConfig, "
        "model: List[torch.nn.Module]):\n"
        "    pass\n"
    ),
    "megatron/core/transformer/module.py": (
        "def mark_keep_in_fp32(tensor: torch.Tensor) -> torch.Tensor:\n"
        "    tensor.keep_in_fp32 = True\n"
        "    return tensor\n"
        "def convert_module_to_dtype_except_fp32_marked(\n"
        "    module: torch.nn.Module, dtype: torch.dtype\n"
        ") -> torch.nn.Module:\n"
        "    return module\n"
    ),
    "megatron/core/optimizer/optimizer.py": (
        "class MixedPrecisionOptimizer(MegatronOptimizer):\n"
        "    def step(self):\n"
        "        pass\n"
        "class FP32Optimizer(MegatronOptimizer):\n"
        "    def step(self):\n"
        "        pass\n"
        "class ChainedOptimizer(MegatronOptimizer):\n"
        "    def step(self):\n"
        "        pass\n"
    ),
    "megatron/training/arguments.py": (
        "    transformer_factory = ArgumentGroupFactory(TransformerConfig,"
        " exclude=exclude)\n"
        "    exclude = [\n"
        '        "moe_router_load_balancing_type",\n'
        '        "moe_aux_loss_coeff",\n'
        "    ]\n"
        "    group.add_argument('--moe-router-load-balancing-type', nargs='+', type=str,\n"
        "                       default='aux_loss')\n"
        "    group.add_argument('--moe-aux-loss-coeff', type=float, nargs='+', default=0.0,\n"
        "                       help='Scaling coefficient')\n"
        # NOTE: --moe-router-score-function / --moe-router-enable-expert-bias
        # / --moe-router-bias-update-rate do NOT appear literally here at
        # the pinned revision; ArgumentGroupFactory generates them from
        # the TransformerConfig dataclass fields above.
    ),
    "megatron/core/transformer/dot_product_attention.py": (
        "class DotProductAttention(MegatronModule):\n"
        "        output_size = (query.size(1), query.size(2), query.size(0), key.size(0))\n"
    ),
    "megatron/core/transformer/mlp.py": (
        "        self, hidden_states: torch.Tensor, "
        "per_token_scale: torch.Tensor | None = None, **kwargs\n"
        "        output, output_bias = apply_module(self.linear_fc2)(\n"
        "            intermediate_parallel\n"
        "        )\n"
        "        if per_token_scale is not None and output_bias is not None:\n"
        "            output = output + output_bias.unsqueeze(0) * per_token_scale.unsqueeze(-1)\n"
    ),
}


def _write_fixture(root: Path, fixture: dict[str, str]) -> None:
    for relative_path, text in fixture.items():
        target = root / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")


def test_audit_passes_on_hand_written_pinned_fixture(tmp_path):
    _write_fixture(tmp_path, PINNED_FIXTURE)
    results = audit_pinned_source(tmp_path)
    gate_audit(results)  # must not raise
    assert all(result.passed for result in results)


def test_audit_fails_when_a_pinned_structure_moves(tmp_path):
    # Remove one literal structure per file (hand-picked, not derived
    # from the anchor list) and require that file's anchor to fail.
    removals = {
        "megatron/core/transformer/moe/router.py": "def _apply_expert_bias",
        "megatron/core/transformer/transformer_config.py": (
            "moe_router_bias_update_rate: float = 1e-3"
        ),
        "megatron/training/arguments.py": (
            "ArgumentGroupFactory(TransformerConfig, exclude=exclude)"
        ),
    }
    for relative_path, literal in removals.items():
        fixture = dict(PINNED_FIXTURE)
        assert literal in fixture[relative_path]
        fixture[relative_path] = fixture[relative_path].replace(literal, "REMOVED")
        root = tmp_path / relative_path.replace("/", "_")
        _write_fixture(root, fixture)
        results = audit_pinned_source(root)
        failed = [r for r in results if not r.passed]
        assert [r.relative_path for r in failed] == [relative_path]
        with pytest.raises(BenchError, match="audit failed"):
            gate_audit(results)


def test_audit_fails_on_a_missing_file(tmp_path):
    (tmp_path / "megatron").mkdir()
    results = audit_pinned_source(tmp_path)
    assert any("<file missing>" in result.missing for result in results)
    with pytest.raises(BenchError):
        gate_audit(results)


def test_audit_requires_the_checkout_root(tmp_path):
    with pytest.raises(BenchError, match="does not exist"):
        audit_pinned_source(tmp_path / "nowhere")


def test_custom_anchor_set(tmp_path):
    anchor = SourceAnchor(
        "custom.py", ("EXPECTED_MARKER",), "fixture-specific anchor"
    )
    (tmp_path / "custom.py").write_text("EXPECTED_MARKER = True\n", encoding="utf-8")
    results = audit_pinned_source(tmp_path, anchors=[anchor])
    gate_audit(results)


def _pinned_tree() -> Path | None:
    candidates = []
    env_root = os.environ.get("MOE_BENCH_PINNED_MEGATRON_ROOT")
    if env_root:
        candidates.append(Path(env_root))
    candidates.append(Path.home() / "workspace" / "megatron-cpu-probe")
    for candidate in candidates:
        if (candidate / "megatron" / "training" / "arguments.py").is_file():
            return candidate
    return None


def test_audit_passes_against_real_pinned_tree():
    """The anchors must pass on the actual pinned checkout, not a fixture."""
    root = _pinned_tree()
    if root is None:
        pytest.skip("pinned Megatron checkout not available on this machine")
    git_dir = root / ".git"
    if git_dir.exists():
        head = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        if head and head != PINNED_MEGATRON_COMMIT:
            pytest.skip(f"checkout at {head}, not the pinned revision")
        status = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        if not status:
            pytest.skip(
                "pinned Megatron checkout is present but the required "
                "compatibility patches are not applied"
            )
    results = audit_pinned_source(root)
    gate_audit(results)  # must not raise
    assert all(result.passed for result in results)
    # Document the generated-flag fact the anchors encode: these flag
    # spellings are absent from arguments.py and generated from the
    # TransformerConfig dataclass fields.
    arguments_text = (root / "megatron/training/arguments.py").read_text(
        encoding="utf-8", errors="replace"
    )
    for generated_flag in (
        "--moe-router-score-function",
        "--moe-router-enable-expert-bias",
        "--moe-router-bias-update-rate",
    ):
        assert generated_flag not in arguments_text
    config_text = (
        root / "megatron/core/transformer/transformer_config.py"
    ).read_text(encoding="utf-8", errors="replace")
    assert "moe_router_score_function:" in config_text
    assert "moe_router_enable_expert_bias: bool = False" in config_text
    assert "moe_router_bias_update_rate: float = 1e-3" in config_text
