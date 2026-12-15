"""Stage 3 SDPA eligibility + determinism probe (run on the Colab T4).

Strictly forces SDPBackend.EFFICIENT_ATTENTION: silent fallback to MATH
would fake a pass. Probes exact paper shape fp16 [1, 12, 2048, 64],
causal, dropout_p=0.1, deterministic algorithms on, forward+backward
twice with fixed seed. Any ineligibility, NaN, or bitwise mismatch exits
nonzero: stop I-02, never lower dropout to qualify.
"""

from __future__ import annotations

import sys

import torch
import torch.nn.functional as F


def main() -> int:
    if not torch.cuda.is_available():
        print("FAIL: CUDA unavailable; run on the T4 runtime", file=sys.stderr)
        return 2
    print("device:", torch.cuda.get_device_name(0))
    print("torch:", torch.__version__, "cuda:", torch.version.cuda)
    torch.use_deterministic_algorithms(True)

    from torch.backends.cuda import SDPAParams, can_use_efficient_attention
    from torch.nn.attention import SDPBackend, sdpa_kernel

    q = torch.randn(1, 12, 2048, 64, device="cuda", dtype=torch.float16,
                    requires_grad=True)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    try:
        params = SDPAParams(q, k, v, None, 0.1, True, False)
    except TypeError:
        params = SDPAParams(q, k, v, None, 0.1, True)
    if not can_use_efficient_attention(params, debug=True):
        print("FAIL: efficient attention ineligible at dropout 0.1", file=sys.stderr)
        return 1

    def run_once(seed: int = 1234):
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        qs, ks, vs = [t.detach().clone().requires_grad_(True) for t in (q, k, v)]
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            out = F.scaled_dot_product_attention(
                qs, ks, vs, attn_mask=None, dropout_p=0.1, is_causal=True
            )
            out.float().square().mean().backward()
        return out.detach(), qs.grad.detach(), ks.grad.detach(), vs.grad.detach()

    first = run_once()
    second = run_once()
    if not all(torch.isfinite(t).all() for t in first):
        print("FAIL: NaN/Inf in SDPA output or gradients", file=sys.stderr)
        return 1
    if not all(torch.equal(a, b) for a, b in zip(first, second)):
        print("FAIL: efficient attention not bitwise deterministic", file=sys.stderr)
        return 1
    print("PASS: efficient attention eligible, finite, bitwise deterministic")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
