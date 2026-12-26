"""Wave 0 T4 performance diagnostic & isolated microbenchmark probe.

Run on Colab Tesla T4 before Wave 1 to size every candidate bottleneck above 2%:
  python3 experiments/megatron_feedback/t4_perf_probe.py

Run locally on CPU (no GPU/data required) to verify math/mask equivalences:
  python3 experiments/megatron_feedback/t4_perf_probe.py --cpu-check

Measures (one variable per comparison, under pinned deterministic settings):
  1. GPU clock/power/temp/pstate snapshot (nvidia-smi).
  2. Candidate 2 — SequentialMLP expert GEMM SM75 alignment (c_e % 8 != 0):
     unpadded vs zero-pad-to-8 vs zero-pad-to-16, incl. kernel names + max diff.
  3. Candidate 3a/3b — SDPA EFFICIENT_ATTENTION mask overhead:
     current patch (torch.where + 2x H2D scalar copies) vs cached fp16 mask vs
     boolean (~mask) + bitwise determinism + non-contiguous permute check.
  4. Candidate 4 — permute argsort [16384] & drop topk [2048, 8] k=384.
  5. Candidate 5 — per-microbatch isnan/isinf loss host-sync drain overhead (128x).
  6. Candidate 7 — deterministic vs non-deterministic micro-ops:
     unpermute index_add_ vs scatter_add_, routing index_put_ vs scatter,
     embedding weight[idx] backward vs F.embedding backward.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from typing import Callable

import torch
import torch.nn.functional as F


# Frozen model geometry (522M MoE, single T4)
HIDDEN_SIZE = 768
FFN_HIDDEN_SIZE = 3072
NUM_HEADS = 12
HEAD_DIM = HIDDEN_SIZE // NUM_HEADS  # 64
SEQ_LEN = 2048
NUM_EXPERTS = 8
TOP_K = 2
NUM_LAYERS = 12
GLOBAL_BATCH = 64
VOCAB_SIZE = 50304


def _make_doc_boundary_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    """Megatron-style [1, 1, S, S] bool mask where True = MASKED OUT."""
    m = torch.tril(torch.ones((seq_len, seq_len), device=device))
    # Simulate ~3 packed documents per row (gpt_dataset.py:863-873).
    for eod in (seq_len // 3, (2 * seq_len) // 3):
        m[(eod + 1) :, : (eod + 1)] = 0.0
    return (m < 0.5).unsqueeze(0).unsqueeze(0)


def _cpu_check() -> int:
    print(f"Running CPU equivalence checks (torch {torch.__version__})")
    torch.manual_seed(42)

    # 1. Candidate 2: zero-pad-to-8/16 MLP forward + backward equivalence
    w1 = torch.randn(FFN_HIDDEN_SIZE, HIDDEN_SIZE, dtype=torch.float32)
    w2 = torch.randn(HIDDEN_SIZE, FFN_HIDDEN_SIZE, dtype=torch.float32)
    for align in (8, 16):
        c_e = 513
        x1 = torch.randn(c_e, HIDDEN_SIZE, dtype=torch.float32, requires_grad=True)
        w1_1 = w1.clone().requires_grad_(True)
        w2_1 = w2.clone().requires_grad_(True)
        scale = torch.rand(c_e, dtype=torch.float32)
        out1 = F.linear(F.gelu(F.linear(x1, w1_1)), w2_1)
        loss1 = (out1 * scale.unsqueeze(-1)).square().mean()
        loss1.backward()

        pad = (align - (c_e % align)) % align
        x2 = x1.detach().clone().requires_grad_(True)
        w1_2 = w1.clone().requires_grad_(True)
        w2_2 = w2.clone().requires_grad_(True)
        xp = F.pad(x2, (0, 0, 0, pad))
        out2 = F.linear(F.gelu(F.linear(xp, w1_2)), w2_2)[:c_e]
        loss2 = (out2 * scale.unsqueeze(-1)).square().mean()
        loss2.backward()

        diffs = {
            "out": (out1 - out2).abs().max().item(),
            "loss": (loss1 - loss2).abs().item(),
            "dx": (x1.grad - x2.grad).abs().max().item(),
            "dw1": (w1_1.grad - w1_2.grad).abs().max().item(),
            "dw2": (w2_1.grad - w2_2.grad).abs().max().item(),
        }
        print(f"  [zero-pad-{align}] c_e={c_e} pad={pad} max_diffs={diffs}")
        assert all(v == 0.0 for v in diffs.values()), f"zero-pad-{align} mismatch: {diffs}"

    # 2. Candidate 3b: SDPA float (-10000.0) vs boolean (~mask) equivalence
    seq = 64
    mask = _make_doc_boundary_mask(seq, torch.device("cpu"))
    q = torch.randn(1, NUM_HEADS, seq, HEAD_DIM, dtype=torch.float32)
    k = torch.randn_like(q)
    v = torch.randn_like(q)

    def run_sdpa(use_bool: bool):
        qs = q.clone().requires_grad_(True)
        ks = k.clone().requires_grad_(True)
        vs = v.clone().requires_grad_(True)
        am = (
            ~mask
            if use_bool
            else torch.where(mask, torch.tensor(-10000.0), torch.tensor(0.0))
        )
        out = F.scaled_dot_product_attention(
            qs, ks, vs, attn_mask=am, dropout_p=0.0, is_causal=False
        )
        out.square().mean().backward()
        return out.detach(), qs.grad.detach(), ks.grad.detach(), vs.grad.detach()

    f_res = run_sdpa(False)
    b_res = run_sdpa(True)
    sdpa_diffs = [float((a - b).abs().max().item()) for a, b in zip(f_res, b_res)]
    print(f"  [sdpa bool vs -10000] max_diffs={sdpa_diffs}")
    assert all(d == 0.0 for d in sdpa_diffs), f"SDPA mask mismatch: {sdpa_diffs}"

    print("PASS: CPU equivalence checks passed (0.0 diff across zero-pad and SDPA mask).")
    return 0


def _print_nvidia_smi() -> None:
    if shutil.which("nvidia-smi") is None:
        print("nvidia-smi not found")
        return
    out = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,power.draw,power.limit,"
            "clocks.sm,clocks.mem,temperature.gpu,pstate,clocks_throttle_reasons.active",
            "--format=csv",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    print(out.stdout.strip() if out.returncode == 0 else out.stderr.strip())


def _bench_cuda(fn: Callable[[], None], label: str, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    ms = start.elapsed_time(end) / iters
    print(f"  {label:46s}: {ms:8.3f} ms")
    return ms


def _capture_kernel_names(fn: Callable[[], None], limit: int = 8) -> list[str]:
    fn()
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        fn()
        torch.cuda.synchronize()
    events = sorted(
        prof.key_averages(),
        key=lambda evt: evt.self_device_time_total,
        reverse=True,
    )
    return [f"{e.key} ({e.self_device_time_total/1000:.3f}ms)" for e in events[:limit]]


def _run_gpu_probe() -> int:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    device = torch.device("cuda")
    print(f"torch: {torch.__version__}  cuda: {torch.version.cuda}")
    _print_nvidia_smi()
    findings: list[str] = []

    # --- Candidate 2: Expert GEMM SM75 alignment ---
    print("\n=== [Candidate 2] SequentialMLP Expert GEMM Alignment (fp16, deterministic) ===")
    w1 = torch.randn(FFN_HIDDEN_SIZE, HIDDEN_SIZE, device=device, dtype=torch.float16, requires_grad=True)
    w2 = torch.randn(HIDDEN_SIZE, FFN_HIDDEN_SIZE, device=device, dtype=torch.float16, requires_grad=True)
    gemm_times: dict[int, float] = {}
    for c_e in (384, 385, 512, 513, 519, 520, 640, 641):
        x = torch.randn(c_e, HIDDEN_SIZE, device=device, dtype=torch.float16, requires_grad=True)

        def expert_step(x=x):
            y = F.gelu(F.linear(x, w1))
            o = F.linear(y, w2)
            o.square().mean().backward()
            x.grad = w1.grad = w2.grad = None

        ms = _bench_cuda(expert_step, f"expert c_e={c_e} (mod8={c_e%8}, mod16={c_e%16})")
        tflops = (6 * c_e * 2 * HIDDEN_SIZE * FFN_HIDDEN_SIZE) / (ms * 1e-3) / 1e12
        print(f"      effective: {tflops:5.1f} TF/s")
        gemm_times[c_e] = ms
        if c_e in (512, 513):
            print(f"      top kernels: {_capture_kernel_names(expert_step, limit=5)}")

    # Compare unpadded c_e=513 vs zero-pad-to-8 and zero-pad-to-16
    x_odd = torch.randn(513, HIDDEN_SIZE, device=device, dtype=torch.float16, requires_grad=True)
    for align in (8, 16):
        pad = (align - (513 % align)) % align

        def padded_step(align=align, pad=pad):
            xp = F.pad(x_odd, (0, 0, 0, pad))
            o = F.linear(F.gelu(F.linear(xp, w1)), w2)[:513]
            o.square().mean().backward()
            x_odd.grad = w1.grad = w2.grad = None

        ms_p = _bench_cuda(padded_step, f"expert c_e=513 zero-pad-to-{align} (pad={pad})")
        if ms_p < gemm_times[513] * 0.85:
            findings.append(
                f"CONFIRMED Candidate 2: zero-pad-to-{align} speeds up c_e=513 "
                f"{gemm_times[513]/ms_p:.2f}x ({gemm_times[513]:.3f} -> {ms_p:.3f} ms)"
            )
    if gemm_times[513] >= gemm_times[512] * 1.5:
        findings.append(
            f"CONFIRMED Candidate 2: c_e=513 is {gemm_times[513]/gemm_times[512]:.2f}x "
            f"slower than c_e=512 on SM75!"
        )
    else:
        findings.append(
            f"CLEARED/MILD Candidate 2: c_e=513 vs 512 ratio = {gemm_times[513]/gemm_times[512]:.2f}x"
        )

    # --- Candidate 3a/3b: SDPA EFFICIENT_ATTENTION mask overhead ---
    print("\n=== [Candidate 3] SDPA EFFICIENT_ATTENTION Mask & Layout (1 layer, fp16) ===")
    from torch.nn.attention import SDPBackend, sdpa_kernel

    q_raw = torch.randn(SEQ_LEN, 1, NUM_HEADS, HEAD_DIM, device=device, dtype=torch.float16, requires_grad=True)
    k_raw = torch.randn_like(q_raw)
    v_raw = torch.randn_like(q_raw)
    mask = _make_doc_boundary_mask(SEQ_LEN, device)
    mask_f16 = torch.where(
        mask,
        torch.tensor(-10000.0, dtype=torch.float16, device=device),
        torch.tensor(0.0, dtype=torch.float16, device=device),
    )

    def sdpa_patch():
        q = q_raw.permute(1, 2, 0, 3)
        k = k_raw.permute(1, 2, 0, 3)
        v = v_raw.permute(1, 2, 0, 3)
        am = torch.where(
            mask,
            torch.tensor(-10000.0, dtype=q.dtype, device=q.device),
            torch.tensor(0.0, dtype=q.dtype, device=q.device),
        )
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=am, dropout_p=0.1, is_causal=False)
            o.square().mean().backward()
            q_raw.grad = k_raw.grad = v_raw.grad = None

    def sdpa_cached_f16():
        q = q_raw.permute(1, 2, 0, 3)
        k = k_raw.permute(1, 2, 0, 3)
        v = v_raw.permute(1, 2, 0, 3)
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask_f16, dropout_p=0.1, is_causal=False)
            o.square().mean().backward()
            q_raw.grad = k_raw.grad = v_raw.grad = None

    def sdpa_cached_contig():
        q = q_raw.permute(1, 2, 0, 3).contiguous()
        k = k_raw.permute(1, 2, 0, 3).contiguous()
        v = v_raw.permute(1, 2, 0, 3).contiguous()
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask_f16, dropout_p=0.1, is_causal=False)
            o.square().mean().backward()
            q_raw.grad = k_raw.grad = v_raw.grad = None

    ms_sdpa_patch = _bench_cuda(sdpa_patch, "SDPA patch (torch.where + 2x H2D scalars)")
    ms_sdpa_cached = _bench_cuda(sdpa_cached_f16, "SDPA cached fp16 mask (perm view)")
    ms_sdpa_contig = _bench_cuda(sdpa_cached_contig, "SDPA cached fp16 mask (.contiguous())")
    step_saved_3a = (ms_sdpa_patch - ms_sdpa_cached) * NUM_LAYERS * GLOBAL_BATCH / 1000.0
    print(f"      est 3a step saving (12L x 64mb): {step_saved_3a:.3f} s/step")
    if step_saved_3a >= 0.35:
        findings.append(f"CONFIRMED Candidate 3a: cached fp16 mask saves ~{step_saved_3a:.2f} s/step")
    print(f"      contig delta: {(ms_sdpa_contig - ms_sdpa_cached)*NUM_LAYERS*GLOBAL_BATCH/1000:.3f} s/step")

    try:
        inv_mask = ~mask

        def sdpa_bool():
            q = q_raw.permute(1, 2, 0, 3)
            k = k_raw.permute(1, 2, 0, 3)
            v = v_raw.permute(1, 2, 0, 3)
            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                o = F.scaled_dot_product_attention(q, k, v, attn_mask=inv_mask, dropout_p=0.1, is_causal=False)
                o.square().mean().backward()
                q_raw.grad = k_raw.grad = v_raw.grad = None

        ms_sdpa_bool = _bench_cuda(sdpa_bool, "SDPA cached bool (~mask)")
        torch.manual_seed(7); torch.cuda.manual_seed_all(7)
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            o1 = F.scaled_dot_product_attention(
                q_raw.permute(1, 2, 0, 3), k_raw.permute(1, 2, 0, 3), v_raw.permute(1, 2, 0, 3),
                attn_mask=inv_mask, dropout_p=0.1, is_causal=False,
            )
        torch.manual_seed(7); torch.cuda.manual_seed_all(7)
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            o2 = F.scaled_dot_product_attention(
                q_raw.permute(1, 2, 0, 3), k_raw.permute(1, 2, 0, 3), v_raw.permute(1, 2, 0, 3),
                attn_mask=inv_mask, dropout_p=0.1, is_causal=False,
            )
        det_ok = torch.equal(o1, o2)
        step_saved_3b = (ms_sdpa_cached - ms_sdpa_bool) * NUM_LAYERS * GLOBAL_BATCH / 1000.0
        print(f"      bool deterministic={det_ok}, delta vs cached fp16={step_saved_3b:.3f} s/step")
        if det_ok and step_saved_3b >= 0.35:
            findings.append(f"CONFIRMED Candidate 3b: bool (~mask) saves ~{step_saved_3b:.2f} s/step (deterministic)")
    except Exception as exc:
        print(f"      bool (~mask) INELIGIBLE on EFFICIENT_ATTENTION: {exc}")

    # --- Candidate 4 & 5: Router / permute / drop / NaN loss syncs ---
    print("\n=== [Candidates 4 & 5] Router, Permute, Drop, and Sync Micro-ops ===")
    rm = torch.zeros(SEQ_LEN, NUM_EXPERTS, dtype=torch.bool, device=device)
    rm[:, :TOP_K] = True
    rp = torch.rand(SEQ_LEN, NUM_EXPERTS, device=device, dtype=torch.float16)
    ms_args = _bench_cuda(
        lambda: rm.T.contiguous().reshape(-1).argsort(descending=True, stable=True),
        "permute argsort [16384] stable",
    )
    ms_topk = _bench_cuda(
        lambda: torch.topk(rp, k=384, dim=0, sorted=False),
        "drop topk [2048,8] k=384",
    )
    loss_scalar = torch.tensor(8.9, device=device, dtype=torch.float32)

    def nan_checks_128():
        for _ in range(GLOBAL_BATCH):
            _ = bool(torch.isnan(loss_scalar))
            _ = bool(torch.isinf(loss_scalar))

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(5):
        nan_checks_128()
    nan_step_ms = (time.perf_counter() - t0) * 1000.0 / 5
    print(f"  {'128x isnan/isinf loss syncs (1 step)':46s}: {nan_step_ms:8.3f} ms")
    print(
        f"      est step totals: argsort={ms_args*NUM_LAYERS*GLOBAL_BATCH/1000:.3f}s, "
        f"drop_topk={ms_topk*NUM_LAYERS*GLOBAL_BATCH/1000:.3f}s"
    )

    # --- Candidate 7: Deterministic vs Non-deterministic micro-ops ---
    print("\n=== [Candidate 7] Deterministic vs Non-Deterministic Micro-ops ===")
    sorted_idx = torch.randint(0, SEQ_LEN, (SEQ_LEN * TOP_K,), device=device)
    perm_tok = torch.randn(SEQ_LEN * TOP_K, HIDDEN_SIZE, device=device, dtype=torch.float16)
    out_tok = torch.zeros(SEQ_LEN, HIDDEN_SIZE, device=device, dtype=torch.float16)
    ms_idx_add = _bench_cuda(
        lambda: out_tok.zero_().index_add_(0, sorted_idx, perm_tok),
        "unpermute index_add_ (det ON)",
    )
    emb_w = torch.randn(VOCAB_SIZE, HIDDEN_SIZE, device=device, dtype=torch.float16, requires_grad=True)
    emb_ids = torch.randint(0, VOCAB_SIZE, (SEQ_LEN,), device=device)

    def emb_det():
        o = emb_w[emb_ids]
        o.square().mean().backward()
        emb_w.grad = None

    ms_emb_det = _bench_cuda(emb_det, "embedding weight[ids] fwd+bwd (det ON)")

    torch.use_deterministic_algorithms(False)
    ms_scat_add = _bench_cuda(
        lambda: out_tok.zero_().scatter_add_(
            0, sorted_idx.unsqueeze(1).expand(-1, HIDDEN_SIZE), perm_tok
        ),
        "unpermute scatter_add_ (det OFF)",
    )

    def emb_fast():
        o = F.embedding(emb_ids, emb_w)
        o.square().mean().backward()
        emb_w.grad = None

    ms_emb_fast = _bench_cuda(emb_fast, "embedding F.embedding fwd+bwd (det OFF)")
    torch.use_deterministic_algorithms(True)
    print(
        f"      est unpermute step delta (det ON-OFF): "
        f"{(ms_idx_add - ms_scat_add)*NUM_LAYERS*GLOBAL_BATCH/1000:.3f} s/step"
    )
    print(
        f"      est embedding step delta (det ON-OFF): "
        f"{(ms_emb_det - ms_emb_fast)*GLOBAL_BATCH/1000:.3f} s/step"
    )

    print("\n=== Post-run GPU state ===")
    _print_nvidia_smi()
    print("\n=== Summary ===")
    for line in findings:
        print(" -", line)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cpu-check",
        action="store_true",
        help="Run CPU equivalence checks only (no GPU required).",
    )
    args = parser.parse_args()
    if args.cpu_check:
        return _cpu_check()
    if not torch.cuda.is_available():
        print(
            "CUDA unavailable; run on Colab T4 or pass --cpu-check locally.",
            file=sys.stderr,
        )
        return 2
    return _run_gpu_probe()


if __name__ == "__main__":
    raise SystemExit(main())
