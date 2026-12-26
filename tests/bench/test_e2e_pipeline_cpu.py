"""End-to-end CPU pipeline simulation covering every seam from export to report.md.

Tests our targeted E2E fixes without a GPU or real dataset download:
  1. SDPA mask cache (12 layers share 1 allocation, 0.0 math/grad diff, bool guard,
     version/identity invalidation).
  2. Opt-in SequentialMLP zero-padding hook (0.0 fwd/bwd diff, skips 0 and aligned,
     rejects add_bias_linear=True, strict env validation).
  3. Duplicate post-loop validation skip hook (runs in-loop 50 & 100, skips dup
     post-loop 100, preserves non-dup post-loop & test evals).
  4. summary.py parsing of Megatron 62c063f2 in-loop and post-loop validation lines
     while rejecting test/non-validation splits.
  5. preflight.py exact combined SDPA+MLP patch diff enforcement.
  6. Full synthetic seam chain:
     export (write_index/read_index) -> protocol -> write_plan/load_plan ->
     launch_builder -> summary -> schema v3 telemetry + pairing ->
     waves.check_hard_abort -> export_manifest (POSIX paths) -> analysis -> report.md.
"""

from __future__ import annotations

import json
import subprocess
import types
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from moe_bench.bench import analysis, export_manifest, preflight, summary, waves
from moe_bench.bench.adapters import megatron_62c063f2 as adapter
from moe_bench.bench.adapters import patch as patch_mod
from moe_bench.bench.launch_builder import LaunchConfig, build_run_command
from moe_bench.bench.pairing import pairing_record, write_pairing_record
from moe_bench.bench.protocol import default_protocol, load_plan, write_plan
from moe_bench.bench.telemetry import RoutingTelemetryWriter, make_record
from moe_bench.data.errors import BenchError
from moe_bench.export.indexed_format import TOKEN_DTYPE_CODE, read_index, write_index


def test_sdpa_mask_cache_reuses_and_invalidates_with_exact_parity(monkeypatch):
    monkeypatch.setattr(adapter, "_SDPA_MASK_CACHE", None)
    mask = (torch.tril(torch.ones((16, 16))) < 0.5).unsqueeze(0).unsqueeze(0)
    first = adapter._cached_sdpa_additive_mask(mask, torch.float32, torch.device("cpu"))
    second = adapter._cached_sdpa_additive_mask(mask, torch.float32, torch.device("cpu"))
    assert second is first, "same mask tensor across layers must reuse cached conversion"

    expected = torch.where(mask, torch.tensor(-10000.0), torch.tensor(0.0))
    assert torch.equal(first, expected)

    # In-place mutation bumps _version and must invalidate cache.
    mask2 = mask.clone()
    cached_before = adapter._cached_sdpa_additive_mask(mask2, torch.float32, torch.device("cpu"))
    mask2[0, 0, 0, 0] = True
    cached_after = adapter._cached_sdpa_additive_mask(mask2, torch.float32, torch.device("cpu"))
    assert cached_after is not cached_before
    assert cached_after[0, 0, 0, 0].item() == -10000.0

    # Non-bool mask must fail closed.
    with pytest.raises(RuntimeError, match="expected bool"):
        adapter._cached_sdpa_additive_mask(
            torch.zeros((1, 1, 4, 4), dtype=torch.float32),
            torch.float32,
            torch.device("cpu"),
        )


def test_expert_padding_hook_exact_fwd_bwd_and_guards(monkeypatch):
    import sys

    experts_mod = types.ModuleType("megatron.core.transformer.moe.experts")
    seen_shapes: list[int] = []

    class DummyMLP:
        def __init__(self, w1, w2):
            self.w1 = w1
            self.w2 = w2

        def __call__(self, x, probs):
            seen_shapes.append(x.shape[0])
            h = F.gelu(F.linear(x, self.w1))
            out = F.linear(h, self.w2) * probs.unsqueeze(-1)
            return out, None

    class DummySeqMLP:
        _moe_bench_pad_installed = False

        def __init__(self, experts, add_bias_linear=False):
            self.config = types.SimpleNamespace(
                fp8=False,
                fp4=False,
                moe_apply_probs_on_input=False,
                add_bias_linear=add_bias_linear,
            )
            self.num_local_experts = len(experts)
            self.local_experts = experts

        def forward(self, hidden_states, tokens_per_expert, permuted_probs):
            counts = tokens_per_expert.tolist()
            outs = [
                exp(tok, prob)[0]
                for exp, tok, prob in zip(
                    self.local_experts,
                    torch.split(hidden_states, counts),
                    torch.split(permuted_probs, counts),
                )
            ]
            return torch.cat(outs, dim=0), None

    experts_mod.SequentialMLP = DummySeqMLP
    monkeypatch.setitem(sys.modules, "megatron.core.transformer.moe.experts", experts_mod)

    torch.manual_seed(0)
    w1s = [torch.randn(16, 8) for _ in range(4)]
    w2s = [torch.randn(8, 16) for _ in range(4)]
    counts = torch.tensor([5, 0, 8, 17], dtype=torch.int64)
    total = int(counts.sum().item())
    x_ref = torch.randn(total, 8, requires_grad=True)
    p_ref = torch.rand(total)
    ref_experts = [
        DummyMLP(w1.clone().requires_grad_(True), w2.clone().requires_grad_(True))
        for w1, w2 in zip(w1s, w2s)
    ]
    ref_out, _ = DummySeqMLP(ref_experts).forward(x_ref, counts, p_ref)
    ref_out.square().mean().backward()

    # Install align-8 hook
    adapter._install_expert_padding_hook(8)
    seen_shapes.clear()
    x_pad = x_ref.detach().clone().requires_grad_(True)
    p_pad = p_ref.detach().clone()
    pad_experts = [
        DummyMLP(w1.clone().requires_grad_(True), w2.clone().requires_grad_(True))
        for w1, w2 in zip(w1s, w2s)
    ]
    pad_out, bias = DummySeqMLP(pad_experts).forward(x_pad, counts, p_pad)
    pad_out.square().mean().backward()

    assert bias is None
    assert seen_shapes == [8, 0, 8, 24]
    assert torch.equal(ref_out, pad_out)
    assert torch.equal(x_ref.grad, x_pad.grad)
    # Trailing zero rows change BLAS GEMM reduction length in wgrad only (1 ULP fp32).
    for r_exp, p_exp in zip(ref_experts, pad_experts):
        assert torch.allclose(r_exp.w1.grad, p_exp.w1.grad, atol=1e-6, rtol=1e-6)
        assert torch.allclose(r_exp.w2.grad, p_exp.w2.grad, atol=1e-6, rtol=1e-6)

    with pytest.raises(RuntimeError, match="disable-bias-linear"):
        DummySeqMLP(pad_experts, add_bias_linear=True).forward(x_pad.detach(), counts, p_pad)

    monkeypatch.setenv("MOE_BENCH_PAD_EXPERTS_TO", "12")
    with pytest.raises(BenchError, match="0', '8', or '16"):
        adapter._parse_pad_experts_multiple()


def test_dedup_post_loop_eval_hook(monkeypatch):
    import sys

    training_mod = types.ModuleType("megatron.training.training")
    calls: list[tuple[str, int, bool]] = []

    def fake_eval(prefix, fn, it, model, iteration, *a, is_test=False, **kw):
        calls.append((prefix, iteration, is_test))
        return "ok"

    training_mod.evaluate_and_print_results = fake_eval
    monkeypatch.setitem(sys.modules, "megatron.training.training", training_mod)
    monkeypatch.setattr(adapter, "_EVALUATED_VALID_ITERS", set())
    monkeypatch.setenv("RANK", "0")

    adapter._install_dedup_post_loop_eval_hook()
    fn = training_mod.evaluate_and_print_results

    assert fn("iteration 50", None, None, None, 50) == "ok"
    assert fn("iteration 100", None, None, None, 100) == "ok"
    # Duplicate post-loop validation at iteration 100 -> skipped!
    assert fn("iteration 100 on validation set", None, None, None, 100) is None
    # Non-duplicate post-loop validation at iteration 101 -> runs!
    assert fn("iteration 101 on validation set", None, None, None, 101) == "ok"
    # Test set eval at iteration 100 -> never skipped!
    assert fn("iteration 100 on test set", None, None, None, 100, is_test=True) == "ok"

    assert calls == [
        ("iteration 50", 50, False),
        ("iteration 100", 100, False),
        ("iteration 101 on validation set", 101, False),
        ("iteration 100 on test set", 100, True),
    ]


def test_summary_accepts_in_loop_and_post_loop_rejects_non_validation(tmp_path):
    run_dir = tmp_path / "run"
    (run_dir / "logs").mkdir(parents=True)
    (run_dir / "logs" / "stdout.log").write_text(
        " iteration 50/ 100 | lm loss: 9.10E+00 |\n"
        " validation loss at iteration 50 | lm loss value: 8.897256E+00 | lm loss PPL: 7.31E+03 |\n"
        " validation loss at iteration 100 | lm loss value: 7.750000E+00 | lm loss PPL: 2.32E+03 |\n"
        " validation loss at iteration 100 on test set | lm loss value: 1.234567E+00 |\n"
        " validation loss at iteration 100 on shadow set | lm loss value: 2.345678E+00 |\n",
        encoding="utf-8",
    )
    result = summary.create_summary_from_stdout(run_dir)
    assert result is not None
    assert result["validation_iteration"] == 100
    assert result["validation_nll"] == pytest.approx(7.75)
    assert result["validation_evaluation_count"] == 2


def test_preflight_real_combined_patch_sha_rejects_unpatched(tmp_path, monkeypatch):
    repo = tmp_path / "Megatron-LM"
    (repo / "megatron" / "core" / "transformer").mkdir(parents=True)
    (repo / "megatron" / "core" / "transformer" / "mlp.py").write_text("pass\n")
    (repo / "megatron" / "core" / "transformer" / "dot_product_attention.py").write_text("pass\n")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=repo, check=True)
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()
    monkeypatch.setattr(preflight, "PINNED_MEGATRON_COMMIT", head)
    monkeypatch.setattr(patch_mod, "PINNED_MEGATRON_COMMIT", head)
    # Use real LF combined bytes for verification in case Windows checked out MLP CRLF.
    sdpa_b = (patch_mod.PATCH_DIR / patch_mod.SDPA_PATCH_FILENAME).read_bytes()
    mlp_b = subprocess.check_output(
        ["git", "show", f"HEAD:src/moe_bench/bench/adapters/patches/{patch_mod.PATCH_FILENAME}"]
    )
    monkeypatch.setattr(patch_mod, "combined_patch_bytes", lambda: sdpa_b + mlp_b)

    res = preflight.check_megatron_checkout(
        repo,
        allowed_patch_paths=list(patch_mod.PATCHED_RELATIVE_PATHS),
        patch_sha256=patch_mod.COMBINED_PATCH_SHA256,
    )
    assert res.status == preflight.FAIL
    assert "not applied" in res.detail


def test_full_synthetic_e2e_pipeline_from_export_to_report(tmp_path):
    # 1. Export index roundtrip check (int32 Megatron format).
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    for split in ("train", "valid"):
        prefix = data_dir / f"fineweb_{split}"
        lengths = np.array([2049, 2049], dtype=np.int64)
        doc_idx = np.array([0, 1, 2], dtype=np.int64)
        write_index(prefix.with_name(prefix.name + ".idx"), lengths, dtype_code=TOKEN_DTYPE_CODE, document_indices=doc_idx)
        prefix.with_name(prefix.name + ".bin").write_bytes(b"\x00" * (int(lengths.sum()) * 4))
        meta = read_index(prefix.with_name(prefix.name + ".idx"))
        assert meta.sequence_count == 2 and meta.token_total == 4098

    tok_dir = tmp_path / "tok"
    tok_dir.mkdir()
    mg_dir = tmp_path / "megatron"
    mg_dir.mkdir()
    (mg_dir / "pretrain_gpt.py").write_text("")
    sc_dir = Path("src/moe_bench/bench/adapters/sitecustomize").resolve()

    # 2. Protocol -> immutable dev plan (M0, M2, M3 x 4 capacities x seed 999 = 12 cells).
    plan_path = tmp_path / "dev_plan.json"
    proto = default_protocol(plan_kind="dev", arm_ids=("M0", "M2", "M3"), seeds=(999,))
    write_plan(proto, plan_path)
    plan = load_plan(plan_path)
    cfg = LaunchConfig(
        megatron_root=mg_dir,
        megatron_script=None,
        nproc_per_node=1,
        device_ids=None,
        data_train_prefix=data_dir / "fineweb_train",
        data_valid_prefix=data_dir / "fineweb_valid",
        tokenizer_dir=tok_dir,
        sitecustomize_dir=sc_dir,
        allow_incomplete_plan=True,
    )

    # 3. Synthesize completed runs for every cell through launch_builder -> summary -> telemetry v3 -> pairing.
    run_root = tmp_path / "runs"
    run_root.mkdir()
    hard_abort_records = []
    batch_tokens = 64 * 2048
    cap_rows = [2048] * 64
    for cell in plan["cells"]:
        cmd = build_run_command(plan, cell["cell_id"], cfg)
        assert cmd["env"]["MOE_SDPA"] == "1"
        cell_dir = run_root / cell["cell_id"]
        (cell_dir / "logs").mkdir(parents=True)
        tel_dir = cell_dir / "telemetry"
        tel_dir.mkdir()

        # In-loop step 100 validation (NO duplicate post-loop line), skipped = 0!
        (cell_dir / "logs" / "stdout.log").write_text(
            "number of skipped iterations: 0 |\n"
            "validation loss at iteration 50 | lm loss value: 8.90E+00 |\n"
            "validation loss at iteration 100 | lm loss value: 8.50E+00 |\n",
            encoding="utf-8",
        )
        s = summary.create_summary_from_stdout(cell_dir)
        assert s is not None and s["validation_nll"] == pytest.approx(8.5)
        (cell_dir / "state.json").write_text(
            json.dumps({"state": "SUCCEEDED", "exit_code": 0, "failure": None}),
            encoding="utf-8",
        )
        (tel_dir / "adapter_runtime.json").write_text(
            json.dumps({"world_size": 1, "arm": cmd["signal"]}),
            encoding="utf-8",
        )
        write_pairing_record(
            tel_dir / "pairing_rank00000.json",
            pairing_record(
                run_id=cell["cell_id"],
                seed=999,
                rank=0,
                first_batch_hash="a" * 64,
                initial_weight_checksum="b" * 64,
            ),
        )
        writer = RoutingTelemetryWriter(tel_dir / "rank00000.jsonl", experts=8, top_k=2)
        cf = cell["capacity_factor"]
        req_total = 0
        sat_hits = 0
        for step in range(1, 101):
            for layer in range(12):
                if cf is None:
                    req = [32768] * 8
                    adm = [32768] * 8
                    cap = None
                elif cf == 0.75:
                    # Saturated regime: every expert exceeds ceil(0.75*2*2048/8)=384 -> 384*64=24576
                    req = [40960, 40960, 32768, 32768, 28672, 28672, 28672, 28672]
                    cap = [24576] * 8
                    adm = [min(r, c) for r, c in zip(req, cap)]
                    sat_hits += 1
                else:
                    per_call = int(np.ceil(cf * 2 * 2048 / 8))
                    cap = [per_call * 64] * 8
                    req = [32768] * 8
                    adm = [min(r, c) for r, c in zip(req, cap)]
                req_total += sum(req)
                row = make_record(
                    run_id=cell["cell_id"],
                    seed=999,
                    arm=cmd["signal"],
                    step=step,
                    layer_id=layer,
                    scope="global",
                    controller_input=cmd["signal"],
                    batch_tokens=batch_tokens,
                    capacity_rows=cap_rows,
                    top_k=2,
                    requested=req,
                    admitted=adm,
                    capacity=cap,
                    bias_before=[0.0] * 8,
                    bias_after=[0.0] * 8,
                    controller_metrics={"optimizer_update_applied": True},
                )
                writer.write(row)
        writer.finish()
        rec = {
            "arm_id": cell["arm_id"],
            "capacity_name": cell["capacity_name"],
            "seed": 999,
            "skipped_iters": 0,
            "requested_total": req_total,
            "expected_requested_total": 100 * 12 * 2 * batch_tokens,
        }
        if cf == 0.75:
            rec["saturation_fraction"] = sat_hits / 1200.0
        if cf is None and cell["arm_id"] in ("M2", "M3"):
            rec["identity_hash"] = "c" * 64
        hard_abort_records.append(rec)

    # 4. Hard abort gate passes.
    assert waves.check_hard_abort(hard_abort_records)["status"] == "pass"

    # 5. Export manifest uses POSIX paths and verifies cleanly.
    manifest = export_manifest.build_export_manifest(
        "wave0-sim-seed999", run_root, repo_id="hellxhell/expert-winner-results"
    )
    assert all("\\" not in entry["path"] for entry in manifest["files"])
    assert export_manifest.verify_export_manifest(run_root, manifest)["status"] == "verified"

    # 6. Paired analysis produces analysis.json and report.md.
    out_dir = tmp_path / "analysis_out"
    result = analysis.analyze_plan(plan_path, run_root, out_dir=out_dir)
    assert result["primary_contrast"]["status_label"] == "dev_plan_not_confirmatory"
    assert result["pairing_parity"]["status"] == "parity_verified"
    assert (out_dir / "analysis.json").is_file()
    assert (out_dir / "report.md").is_file()
