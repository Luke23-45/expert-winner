"""SDPA patch integration tests (2026-12-15 GPU validated)."""
import pathlib
import torch
import torch.nn.functional as F

PATCHES = pathlib.Path(__file__).parent.parent / "experiments" / "megatron_feedback" / "patches"

def test_sdpa_patch_file_env_gated():
    text = (PATCHES / "megatron-sdpa-attention.patch").read_text()
    assert 'MOE_SDPA' in text
    assert 'EFFICIENT_ATTENTION' in text
    assert 'dot_product_attention.py' in text

def test_sdpa_branch_math_matches_manual_masked_softmax():
    torch.manual_seed(17)
    q = torch.randn(1, 4, 64, 16, dtype=torch.float64, requires_grad=True)
    k = torch.randn(1, 4, 64, 16, dtype=torch.float64, requires_grad=True)
    v = torch.randn(1, 4, 64, 16, dtype=torch.float64, requires_grad=True)
    pos = torch.arange(64)
    doc = (pos >= 30).long()
    allow = (doc[:, None] == doc[None, :]) & (pos[:, None] >= pos[None, :])
    mask = torch.where(allow, 0.0, -10000.0).double().view(1, 1, 64, 64)
    scale = 1.0 / 4.0
    out_sdpa = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                              dropout_p=0.0, is_causal=False, scale=scale)
    scores = q @ k.transpose(-1, -2) * scale + mask
    out_manual = torch.softmax(scores, dim=-1) @ v
    assert torch.allclose(out_sdpa, out_manual, atol=1e-12)
