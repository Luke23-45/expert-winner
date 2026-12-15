# GPU Validation Run Report — 2026-12-15

Optimization loop 1 + loop 2 deep audit, validated on Colab Tesla T4.
Purpose: freeze a correct, fast training configuration before treatment
runs. No treatment outcomes were observed; all runs are baseline/no-feedback
or configuration A/B at 10–20 steps.

## Environment

- GPU: Tesla T4, 15360 MiB, SM75. Torch 2.14.1+cu130, Python 3.13, 2 vCPU.
- Megatron-LM pinned `62c063f2b731b57b1c2031b2b4f4c6a769271ccb`.
- expert-winner at `434de6c` during runs; SDPA integration `4d40ebf` after.
- Data: FineWeb 500M subset, HF `hellxhell/fineweb-500m-subset` revision
  `3c3a679d0fc5f5668cdcc840a21bba1dbdb6b4ed`, per-split Megatron exports,
  GPT-2 tokenizer. Downloaded `megatron/` + `tokenizer/` only (1.9 GB),
  local SSD, never Drive FUSE.
- Model: 12 layers, hidden 768, 12 heads, seq 2048, 8 experts Top-2,
  sigmoid router, FFN 3072, GELU, learned absolute positions, tied
  embeddings, vocab padded 50304, 521,614,848 params, no linear biases.
- Global batch 64 (131,072 tokens/step), seed 17, deterministic mode on.

## Frozen configuration (quality first, no compromise)

- fp16, initial loss scale 65536 (Megatron default 2**32 overflowed the
  11 Dec pilot: 10 skipped iterations, expert-bias drift).
- `--disable-bias-linear` (default True diverges pilot by 405,504 params).
- `--transformer-impl local` (default `transformer_engine`, absent on T4).
- Fusions off: gradient-accumulation, masked-softmax, persist-layer-norm,
  bias-dropout, bias-gelu. Legacy `store_false` flags default these ON
  despite dataclass False; first two require Apex/CUDA extensions.
- `--accumulate-allreduce-grads-in-fp32`: bf16 auto-enables fp32 grad
  accumulation, fp16 does not; without it 64 micro-batches sum into an
  fp16 `main_grad` buffer.
- `--attention-softmax-in-fp32`: legacy flag defaults False despite
  dataclass True; also aligns baseline arithmetic with SDPA, which
  computes softmax statistics in fp32 internally.
- `--moe-router-dtype fp32`: default None routes in fp16, near-tie Top-2
  flips.
- Document boundaries ON: `--reset-position-ids --reset-attention-mask
  --eod-mask-loss`. Packed rows hold ~2.94 documents; defaults leak
  attention across documents, never reset positions, and train EOD labels
  on next-document prediction (0.143% of labels).
- Explicit protocol freezes: dropout 0.1/0.1, init std 0.02, Adam
  0.9/0.999/1e-8, lr-decay-iters = train-iters, dispatcher allgather,
  aux-loss coeff 0 for feedback arms (early return, zero compute).

## Probes

SDPA `EFFICIENT_ATTENTION`, exact shape [1,12,2048,64], fp16, dropout 0.1,
deterministic algorithms on, forward+backward twice:
causal variant PASS and boundary-mask variant PASS — eligible, finite,
bitwise deterministic output and gradients. Script:
`experiments/megatron_feedback/sdpa_probe.py`.

## Results

| Stage | Config | Steps | Iter time | TFLOP/s | Skipped | Val loss |
|---|---|---:|---:|---:|---:|---:|
| 0 | full recompute, manual attn | 20 | 42.9s | 3.6 | 0 | 7.995 @20 |
| 2a | selective `core_attn`, manual | 10 | 38.3s | 4.1 | 0 | 8.897 @10 |
| 2b | no recompute, manual | — | OOM | — | — | — |
| 3 | selective + SDPA | 10 | 30.7s | — | 0 | 8.897 @10 |
| 4 | no recompute + SDPA | 10 | 27.7s | 5.7 | 0 | 8.897 @10 |
| 5 | mb2, SDPA, no recompute | — | OOM | — | — | — |

- Stage 0 test loss 7.998 @20. Loss scale 65536 stable, skipped = 0 gate
  passed from step 1.
- Selective memory: max reserved 11.6 GB. SDPA stages: 11.1 GB.
- Stage 2b OOM: 192 MiB allocation, 71.75 MiB free, in fp32 softmax.
- Stage 5 OOM: 786 MiB fp32 logits allocation, 25.75 MiB free.
- Validation loss identical selective vs no-recompute under SDPA
  (8.897256 both); manual selective 8.897376.

## Winner

**SDPA + no recompute + micro-batch 1: 27.7s/iter, 4,740 tok/s.**
35% faster than Stage 0 baseline, quality freezes intact.
Micro-batch 2 is frozen out by hardware (fp32 logits OOM), which also
settles the capacity-pool protocol question: mb1 for all arms.
Token-budget arithmetic at 4,740 tok/s: 10M tokens/cell ≈ 0.59h,
100M ≈ 5.9h, 500M ≈ 29.3h; primary pair 10 cells: 10M ≈ 5.9h,
20M ≈ 11.7h. Budget freeze pending.

## Failures encountered and fixes (future sessions)

1. HF download needs `--repo-type dataset`, else repo-not-found.
2. Tokenizer `tokenizer_config.json` in HF copy has no `eos_token`;
   Megatron crashes on EOS lookup. Local fix each session: set
   `eos_token`/`bos_token` to `<|endoftext|>` (id 50256), assert before run.
3. `helpers_cpp` not built in fresh clone: install `pybind11` + `ninja`,
   symlink `python3.13-config` to `python3-config`, `make` in
   `megatron/core/datasets`.
4. Colab can hand a CPU runtime despite T4 selected: GPU gate first cell
   (`nvidia-smi`, torch CUDA true, version not `+cpu`), delete/reconnect
   immediately if CPU.
5. Setup waste controls: shallow clones at pinned SHA, install missing
   deps only (`pip --no-deps` for local package, never reinstall torch),
   copy results out after every stage, disconnect runtime when done.

## SDPA integration

Patch: `experiments/megatron_feedback/patches/megatron-sdpa-attention.patch`,
env-gated `MOE_SDPA=1`, applied by launcher with exact combined-diff guard
(MLP compat patch + SDPA patch, nothing else), adapter guard accepts
exactly those two. Tests: `tests/test_sdpa_patch.py` (patch gate, CPU math
equivalence vs manual masked softmax at 1e-12). Commit `4d40ebf`.
Local DotProductAttention honors the supplied boundary mask
(`attn_mask_type` unused in that path); the silent-ignore trap is the
fused-softmax path, which stays disabled.

## Audit trail

Loop 1 issue register I-01..I-13, loop 2 exonerations (adapter, router,
host/IO, optimizer, LayerNorm, dropout, embedding, grad buffer all
<0.5% of step), deep defaults/data/Colab audit, triple-check decisions:
workspace `expert-winner-optimization/` (`SYNTHESIS.md`,
`loop2/DEEP-AUDIT.md`, `GPU-VALIDATION-PLAN.md`, `GPU-RESULTS-2026-12-15.md`).
Stage 1 fusions skipped permanently. Remaining: token-budget freeze,
treatment smoke, profiler check of SequentialMLP `tolist()` sync
(768/step, decision rule >5% of step before grouped-GEMM work).
