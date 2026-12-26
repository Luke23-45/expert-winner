# Expert-Winner Training Guide

This is the complete operator guide for running the 120-run sweep yourself.
It covers what was agreed, where the code lives, every command, in order,
from a fresh Colab session to final analysis.

Read this first, fully, before touching a GPU. Then work section by section.

**Honesty box — read before anything else.** The specification is frozen and
the code enforces it fail-closed. But four things are NOT finished and this
guide says so plainly where they appear:

1. **No GPU run of the new bench path has happened yet.** Wave 0 (Section 7)
   is the first real test. Expect to find wiring problems there. That is its job.
2. **A `complete=true` plan cannot be made from the CLI alone** (missing
   `--seed-provenance` flag). Section 6 gives the exact Python workaround.
3. **SDPA (wired into the bench patch verifier; pending Wave 0 GPU run):**
   The bench launcher sets `MOE_SDPA=1`, and the bench adapter now
   requires and verifies **both** `megatron-sdpa-attention.patch`
   (`dot_product_attention.py`) and `megatron-mlp-view-safe-output-bias.patch`
   (`mlp.py`) in `src/moe_bench/bench/adapters/patches/`. Running without
   `MOE_SDPA=1` or without both patches fails closed at worker start
   (the unpatched manual fp32 softmax path OOMs without recompute on
   T4 15 GB, measured Stage 2b). The 27.65 s/step winner number was
   measured WITH SDPA; Wave 0 also runs `t4_perf_probe.py` to size
   unaligned expert GEMMs, mask overhead, and sync gaps before Wave 1.
4. **Export to Hugging Face and the hard-abort check have no CLI.** Exact
   Python snippets are given in Sections 10 and 9. The actual HF upload is
   manual (Section 10).

---

## 1. What was agreed (the frozen design)

### The question

What does capacity clipping destroy in MoE routing-controller feedback?
If the controller sees admitted counts (after drops) instead of requested
counts (before drops), what relative-load information is lost, and what
does it cost? The theory (saturation-freeze) says: when every expert is
saturated, admitted feedback is common-mode — it carries zero relative
signal, so the bias controller cannot correct relative imbalance.

### The design, frozen 24 Dec 2026 (Steps 1–7)

| Item | Frozen value |
|---|---|
| Arms | M0, M1, M2, M3, M4, M6 (6 arms) |
| Capacities | disabled (no drop), 1.25, 1.0, 0.75 |
| Seeds | 17, 23, 42, 101, 202 (5 confirmatory) |
| Dev seed | 999 — sanity/gate smokes only, never confirmatory, never tune on confirmatory seeds |
| Steps per run | 100 optimizer steps |
| Batch | global batch 64 sequences, micro-batch 1 (mb2 OOMs on T4) |
| Tokens per run | 64 × 2048 × 100 = 13,107,200 (13.1M) |
| Total runs | 6 × 4 × 5 = **120 runs** |
| Execution unit | 1 arm × 1 seed × 4 capacities = 4 runs = one Colab session |
| Model | 12 layers, hidden 768, 12 heads, seq 2048, 8 experts, Top-2, sigmoid router, MoE FFN 3072, ~522M params |

### The arms

| Arm | Name | What it does | Gate? |
|---|---|---|---|
| M0 | no_balancing | No balancing. Control. Bias exists zero-init, measurement only, never updates. | No |
| M1 | switch_stmoe_aux_loss | Auxiliary loss, coeff 0.01, per-microbatch scope. | **Yes** |
| M2 | admitted_count_signed_bias | Signed bias update ±0.001/step from **admitted** (post-drop) counts. The censored controller. | No |
| M3 | requested_count_signed_bias | Same controller, from **requested** (pre-drop) counts. The uncensored controller. | No |
| M4 | kimi_quantile_balancing | Quantile Balancing, 1000-bin histogram adaptation (not exact QB — label it honestly in the paper). | **Yes** |
| M6 | id_balancing | Integral-derivative balancing on requested counts, Ki = Kd = 0.006. | **Yes** |

M5 (EQB), M7 (φ-Balancing), M8 (LEI) exist in the protocol catalog but are
**not wired** in the launcher and are in no wave. Do not try to run them.

M2 vs M3 is the core contrast: same controller, only the signal source
differs. M0/M1 are context. M4/M6 test whether stronger controllers beat
the fixed sign update once censoring is fixed.

**Gated arms (M1, M4, M6)** cannot enter a confirmatory plan until their
gate evidence is recorded: a seed-999 GPU smoke at all 4 capacities, all
passed, with distinct evidence references. That is Wave 0's job (Section 7).

### Primary outcome (the one confirmatory test)

- **Metric:** requested-count total variation (TV) distance from uniform
  expert load, averaged over 12 MoE layers and steps **51–100**.
- **Contrast:** per seed, `d = TV(M2) − TV(M3)` at capacity factor **0.75**.
- **Hypothesis:** mean d > 0 (M3 balances better than M2). One-sided.
- **Alpha:** 0.05, single confirmatory test, unadjusted.
- **Tests:** paired t-test (df=4), exact sign/permutation over 32 sign
  flips, paired bootstrap CI.
- TV is computed on **requested counts for every arm**, never admitted.
  At cf 0.75 saturation artificially flattens admitted load; measuring
  admitted TV would hide exactly the effect under study.

Co-logged in the same window, requested counts: MaxVio, MinVio, CV, UTR
(fraction of layer-experts below 25% of fair share), DER (below 1%).
Supporting: drop rate, saturation fraction, bias activity, bias divergence
M2 vs M3.

### Secondary outcome

Validation NLL/perplexity at end of run: a **preservation /
non-inferiority check only**. At 13.1M tokens nobody claims quality
improves. Other arm comparisons are Holm-Bonferroni adjusted or explicitly
exploratory. No unadjusted best-of-6 leaderboard.

### Training configuration (all frozen in code, no operator flags)

- LR 3e-4, min LR 3e-5, warmup 10 steps, cosine decay over 100 steps.
  (Warmup matters: an old pilot had LR still 0 at step 10. Frozen now.)
- Eval every 50 steps, 10 eval iters, **validation split only**.
  The test split is untouched for all 120 runs. Confirmatory launches
  reject any test prefix in code.
- D0: fp16, initial loss scale 65536 (default 2^32 overflows ~10 steps),
  disable-bias-linear, skipped-step bias rollback in the adapter.
- D6: document boundaries ON (reset position ids, reset attention mask,
  mask EOD loss).
- D7: fp32 attention softmax, fp32 gradient accumulation, fp32 router.
- Deterministic mode ON, transformer-impl local, all fusions OFF.
- Weight decay 0.1, clip-grad 1.0, dropout 0.1/0.1, Adam 0.9/0.999/1e-8.
- The extra-arg allowlist is **empty**: every `--extra-arg` is refused.
  If you think you need a flag, that is a code change with a test, not an
  operator override.

### Two decisions still open (Wave 0 answers them)

1. **gb64/100 steps vs gb16/400 steps.** Bias moves at most ±0.001/step,
   so 100 steps = max travel 0.100. If that barely moves TV in the Wave 0
   check, gb16 gives 400 steps (travel 0.400) for the same 13.1M tokens.
   **Warning:** gb16 is NOT a flag flip. Batch size is equality-frozen in
   the protocol; changing it means a code change + re-freeze + new plan,
   and it invalidates the throughput validation. Decide in Wave 0, before
   Wave 1, never mid-sweep.
2. **D4 per-token loss** (`--calculate-per-token-loss`): currently never
   emitted and refused as an extra. Wave 0 checks whether loss-mask token
   counts vary per row. Same rule: decide before Wave 1.

### Storage agreement

- Dataset: private HF `hellxhell/fineweb-500m-subset`, pinned revision
  `3c3a679d0fc5f5668cdcc840a21bba1dbdb6b4ed`. Download fresh every Colab
  session (it is fast, ~1.9 GB for megatron/ + tokenizer/ only). Local SSD
  only, never Drive FUSE.
- Results: private HF repo (test fixtures use
  `hellxhell/expert-winner-results`), one folder per unit, hash manifest,
  **never overwrite a completed unit**. Colab wipes the machine; export
  after every unit, before the session ends.

### Stopping rules (frozen, in every plan)

Anti-peeking: once Wave 1 passes the technical gates, all 5 confirmatory
seeds run to completion. Never stop early because early seeds look good
or bad. Only hard technical aborts stop the sweep:

- M2 ≠ M3 under disabled capacity, same seed (identity must hold).
- `skipped_iters > 0` in any run.
- Requested-count sum mismatch vs expected.
- No saturation at cf 0.75.


---

## 2. Repo map (where everything lives)

```
src/moe_bench/
  cli.py                  All commands. Entry point: moe-bench
  bench/
    protocol.py           THE frozen design. Arms, seeds, capacities,
                          outcomes, LR/eval/batch freezes, plan writing
                          and loading, gate-evidence validation.
    benchmark_protocol.json  Versioned mirror of the frozen design.
                          Cross-validated against protocol.py at import;
                          editing it cannot weaken the freezes.
    launch_builder.py     Builds the exact torchrun + Megatron argv and
                          adapter env for one cell. Emits the full frozen
                          config. Empty extra-arg allowlist.
    sweep.py              Runs selected cells sequentially, with resume,
                          attempt tracking, lock, manifest.
    launcher.py           Runs one cell subprocess, writes state.json,
                          logs/stdout.log, logs/stderr.log.
    preflight.py          Gates before launch: python/torch, CUDA,
                          pinned Megatron checkout, data prefixes, plan.
    waves.py              Wave 0-3 definitions, execution units,
                          hard-abort check. NO CLI (Python only).
    telemetry.py          Telemetry schema v3, writer/reader validation.
    metrics.py            TV, MaxVio, MinVio, CV, UTR, DER, drop rate,
                          saturation, paired t / permutation / bootstrap.
    analysis.py           Paired-seed analysis -> analysis.json + report.md.
    pairing.py            First-batch hash + initial-weight checksum,
                          parity check across arms within a seed.
    export_manifest.py    Hash manifest for a finished unit, HF upload
                          plan. NO CLI (Python only). Never uploads itself.
    summary.py            Parses validation NLL out of stdout.log.
    adapters/
      megatron_62c063f2.py  The adapter injected into Megatron. Captures
                          requested/admitted counts, runs the controller,
                          writes telemetry, rolls back bias on skipped step.
      patch.py            Compatibility patch handling for pinned Megatron.
      source_audit.py     Verifies pinned Megatron source shape.
      patches/megatron-sdpa-attention.patch
      patches/megatron-mlp-view-safe-output-bias.patch
                          The two patches the bench path requires. Apply
                          both to the pinned Megatron checkout (Sec. 5).
      sitecustomize/      Bootstrap that installs the adapter in workers.
  data/  export/  replay/  Dataset build, Megatron export, Track A replay.
                           Not needed for the sweep (data is on HF).
experiments/megatron_feedback/
  run_matrix.py           OLDER launcher (smoke + paper profile). Not the
                          confirmatory path. Its paper profile still uses
                          micro-batch 2, which OOMs. Do not template
                          confirmatory runs from it.
docs/
  training_guide/         This guide + research/implementation notes.
  guides/colab-run-sheet.md   Smoke-era Colab cells. Partly obsolete
                          (fp16 sed cell is a no-op now). This guide wins.
  results/gpu-validation-2026-12-15/  T4 validation report (SDPA winner).
tests/bench/, tests/cli/  Targeted test suites.
```

Key ideas in plain terms:

- A **cell** is one run: one arm × one capacity × one seed.
  `cell_id` is 16 hex chars, a hash. It is not readable. Always look cells
  up in `plan.json` by (arm, capacity, seed).
- Capacity names in plans/commands: `disabled`, `slack_125`,
  `nominal_100`, `stress_075`. Use these names, not 1.25/1.0/0.75.
- A **plan** (`plan.json`) is immutable once written. It contains the full
  protocol, its hash, and every cell. Loading re-derives everything and
  rejects tampering. Wrong plan? Write a new file, never edit one.
- A **unit** is 1 arm × 1 seed × 4 capacities = one Colab session.
- **Dev plan** = seed 999 only, never complete, gate smokes only.
  **Confirmatory plan** = the real design. One plan cannot be both.

---

## 3. Local setup (your machine / this VM, CPU is fine)

```bash
git clone https://github.com/Luke23-45/expert-winner.git
cd expert-winner
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/moe-bench --help
```

Expected: subcommands `data, replay, export, bench`.

Targeted tests (the ones that matter for training; ~2.5 min):

```bash
.venv/bin/python -m pytest tests/bench tests/cli -q
```

Last verified state: 574 passed (bench + CLI) at merge commit `6bec453`.
If tests fail on a fresh clone, stop and fix that first. Do not train on a
red tree.

Help for every bench subcommand (all verified working):

```bash
.venv/bin/moe-bench bench --help
.venv/bin/moe-bench bench plan --help
.venv/bin/moe-bench bench preflight --help
.venv/bin/moe-bench bench sweep --help
.venv/bin/moe-bench bench build-command --help
.venv/bin/moe-bench bench launch-megatron --help
.venv/bin/moe-bench bench timing --help
.venv/bin/moe-bench bench timing-summary --help
.venv/bin/moe-bench bench analyze --help
```

---

## 4. The command surface (what exists, what does not)

| Command | Purpose |
|---|---|
| `moe-bench bench plan` | Write an immutable plan.json |
| `moe-bench bench preflight` | Run gates against a plan |
| `moe-bench bench sweep` | Run selected cells sequentially, resume-safe. `--dry-run` prints commands, creates nothing |
| `moe-bench bench build-command` | Print torchrun argv + env for ONE cell (review only) |
| `moe-bench bench launch-megatron` | Build + launch ONE cell |
| `moe-bench bench launch` | Launch one cell with an argv you supply after `--` |
| `moe-bench bench timing` | Run non-evidence timing-only mini-runs for session scheduling |
| `moe-bench bench timing-summary` | Aggregate timing roots into scheduling bounds |
| `moe-bench bench analyze` | Paired-seed analysis over finished runs |

**No CLI exists for:** wave listing/order, hard-abort check, export
manifest, HF upload, gate-evidence file creation, complete-plan creation
(seed_provenance). Sections 6–10 give exact Python for each. Do not go
looking for flags that are not there.

Selection filters on `sweep` (`--arms`, `--capacities`, `--seeds`) are
ANDed, and cells run in **plan order (sorted cell_id), not wave order**.
Wave order is enforced by YOU choosing which unit to run each session
(Section 8), not by the sweep. Within one unit (1 arm, 1 seed, 4
capacities) order does not matter scientifically.

Always pass `--expect-cells 4` for a unit. It fails closed if your
selection is wrong, before anything launches.


---

## 5. Colab session setup (every session, from zero)

Colab is non-persistent. Every session: redo this section top to bottom.
Rules: new cells only, one cell at a time, read the full output, stop at
the first failure. Runtime must be **T4 GPU**.

### Cell 1 — GPU check (must be a real T4, not CPU)

```python
!nvidia-smi
!python3 -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Expect: Tesla T4, 15360 MiB, torch version NOT ending `+cpu`, `True`.
Colab sometimes hands you a CPU runtime even with T4 selected. If so:
Runtime → Disconnect and delete runtime, reconnect, recheck. Do not
proceed on CPU.

### Cell 2 — Clone both repos, pin Megatron

```python
!git clone https://github.com/Luke23-45/expert-winner.git /content/expert-winner
!git clone https://github.com/NVIDIA/Megatron-LM.git /content/Megatron-LM
%cd /content/Megatron-LM
!git checkout 62c063f2b731b57b1c2031b2b4f4c6a769271ccb
!git rev-parse HEAD
%cd /content/expert-winner
!git log --oneline -1
```

Expect Megatron HEAD exactly `62c063f2b731b57b1c2031b2b4f4c6a769271ccb`.
Never use latest main. The adapter refuses any other commit. Record the
expert-winner HEAD in your session notes; resume checks compare it.

### Cell 3 — Install (never reinstall torch)

```python
%cd /content/expert-winner
!pip install --no-deps -e . -q
!pip install pybind11 ninja -q
!moe-bench --help
```

`--no-deps` is deliberate: `pip install -e .` resolves unpinned `torch`
and can replace Colab's CUDA torch. Install missing deps only, by name,
if an import error names one.

### Cell 4 — Apply BOTH required patches to Megatron (manual, required)

The bench adapter requires exactly two patches on the pinned checkout:
`megatron-sdpa-attention.patch` (`dot_product_attention.py`) and
`megatron-mlp-view-safe-output-bias.patch` (`mlp.py`). Nothing applies
them automatically; use `apply_patch` or `git apply` both, and verify
exactly two modified files are listed.

```python
%cd /content/Megatron-LM
!git apply /content/expert-winner/src/moe_bench/bench/adapters/patches/megatron-sdpa-attention.patch
!git apply /content/expert-winner/src/moe_bench/bench/adapters/patches/megatron-mlp-view-safe-output-bias.patch
!git status --short
```

Expect exactly two modified files:
`megatron/core/transformer/dot_product_attention.py` and
`megatron/core/transformer/mlp.py`.

### Cell 4b — Wave 0 T4 performance diagnostic (~90 s, once per T4 environment)

```python
%cd /content/expert-winner
!python3 experiments/megatron_feedback/t4_perf_probe.py
```

Sizes unaligned expert GEMMs (`c_e % 8 != 0`), SDPA mask alloc/H2D
scalar copies (`bool ~mask` vs cached fp16 vs current patch), router
`argsort`/`topk`, NaN-check sync drains, deterministic micro-ops, and
GPU clocks/power before burning Wave 1 time.

*(Adapter performance hooks already active: SDPA mask conversion cache
eliminating 11/12 allocations and 1,536 pageable H2D scalar copies/step;
duplicate post-loop step-100 validation skipped automatically — `summary.py`
parses the in-loop step-100 validation line; `preflight` now checks the
exact combined SDPA+MLP patch diff hash. If Cell 4b confirms SM75 unaligned
GEMM slowdown, test opt-in `MOE_BENCH_PAD_EXPERTS_TO=8` or `16`.)*

### Cell 5 — Build helpers_cpp

```python
!apt-get update -qq
!apt-get install -y build-essential python3-dev
!ln -sf /usr/bin/python3.13-config /usr/bin/python3-config
!python3-config --extension-suffix
%cd /content/Megatron-LM/megatron/core/datasets
!make
!ls -la helpers_cpp*
!python3 -c "import helpers_cpp; print('helpers ok')"
```

Notes: `apt-get update` first or installs 404. The symlink fixes
`python3-config` pointing at the wrong Python (3.12 vs 3.13 in Dec 2026
sessions; if Colab's Python changed, match the symlink to
`python3 --version`). The `.so` suffix must match the training Python.
Never `rm *.so` first.

### Cell 6 — Download data fresh from HF (every session)

Set the HF token as a Colab secret named `HF_TOKEN` first
(left sidebar key icon). Never paste the token into a cell or chat.

```python
import os
from google.colab import userdata
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")

from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="hellxhell/fineweb-500m-subset",
    repo_type="dataset",
    revision="3c3a679d0fc5f5668cdcc840a21bba1dbdb6b4ed",
    allow_patterns=["megatron/*", "tokenizer/*"],
    local_dir="/content/expert-winner-data",
)
!find /content/expert-winner-data -maxdepth 3 -type f | sort
```

`repo_type="dataset"` is required or you get repo-not-found. Expect
~1.9 GB. From the find output, identify:

- train prefix, e.g. `/content/expert-winner-data/megatron/fineweb_500m_train`
  (prefix = path without `.bin`/`.idx`; both files must exist)
- validation prefix, same pattern with `validation`
- tokenizer dir, e.g. `/content/expert-winner-data/tokenizer/gpt2`

**Verify the exact names from the find output. Do not trust the examples
blindly.** Set variables for the rest of the session:

```python
TRAIN = "/content/expert-winner-data/megatron/fineweb_500m_train"
VALID = "/content/expert-winner-data/megatron/fineweb_500m_validation"
TOKENIZER = "/content/expert-winner-data/tokenizer/gpt2"
!ls -la {TRAIN}.bin {TRAIN}.idx {VALID}.bin {VALID}.idx {TOKENIZER}
```

Do not download or reference the test split. It stays untouched.

### Cell 7 — Tokenizer EOS fix (every session)

The HF tokenizer copy has no `eos_token`; Megatron crashes on EOS lookup.

```python
import json, pathlib
p = pathlib.Path(TOKENIZER) / "tokenizer_config.json"
cfg = json.loads(p.read_text())
cfg["eos_token"] = "<|endoftext|>"
cfg["bos_token"] = "<|endoftext|>"
p.write_text(json.dumps(cfg, indent=2))
print(json.loads(p.read_text())["eos_token"])  # expect <|endoftext|> (id 50256)
```

### Cell 8 — Restore previous results (sessions after the first)

Download your results repo so sweep resume can skip finished cells, or
start each unit in its own run root and rely on HF as the record.
Simplest reliable pattern: **one run root per unit**, named by unit id,
exported to HF after the unit (Section 10). Resume within a session
works; across sessions, the HF copy is the truth.


---

## 6. Plans: dev plan, gate evidence, confirmatory plan

### 6.1 Dev plan (Wave 0)

```bash
cd /content/expert-winner
moe-bench bench plan --plan-kind dev --arms M0,M1,M2,M3,M4,M6 \
  --out /content/plans/dev-plan.json
```

Expect: `plan written: 24 cells (dev plan, INCOMPLETE ...)`.
24 = 6 arms × 4 capacities × seed 999. INCOMPLETE is correct for dev.
Plans are immutable: if the file exists, the command refuses. Use a new
filename, never edit a plan.

### 6.2 Preflight

```bash
moe-bench bench preflight --plan /content/plans/dev-plan.json \
  --megatron-root /content/Megatron-LM --nproc 1 \
  --export-prefix "$TRAIN" --export-prefix "$VALID" --allow-skipped
```

Gates: python_and_torch, cuda_topology, megatron_checkout_pinned,
exported_prefix per prefix, plan_ready. Each prints `[PASS]/[FAIL]/[SKIP]`.
Note: `--require-cuda` is a no-op in current code; `--nproc 1` is what
requires the GPU. For confirmatory sweeps, preflight runs inside sweep
and any skip fails the sweep.

### 6.3 Dry-run before any real launch (always)

```bash
moe-bench bench sweep --plan /content/plans/dev-plan.json \
  --out-root /content/runs/wave0-M3-seed999 \
  --megatron-root /content/Megatron-LM --nproc-per-node 1 \
  --data-train "$TRAIN" --data-valid "$VALID" \
  --tokenizer-dir "$TOKENIZER" \
  --arms M3 --seeds 999 --expect-cells 4 --allow-incomplete \
  --dry-run > /content/dryrun-wave0-M3.json
echo "exit: $?"
tail -1 /content/dryrun-wave0-M3.json
```

Expect exit 0 and `dry-run: 4 cells; no run outputs created`.
Dry-run validates plan, selection, paths (Megatron root, train/valid
`.bin`/`.idx`, tokenizer must exist). It does NOT check GPU, patch state,
or data contents. Read the argv in the JSON once per arm type; confirm
the frozen flags (Section 1) are present and `--test-data-path` is absent.

`--allow-incomplete` is required for dev plans. Never use it for
confirmatory units.

### 6.4 Gate evidence files (after Wave 0 smokes pass)

One JSON per gated arm (M1, M4, M6). Exact shape; no extra keys;
`capacity_factor` must be a JSON float (`1.0`, not `1`); evidence refs
distinct across all arms and capacities. Point each ref at the real
run directory/artifact from Wave 0.

```json
{
  "status": "passed",
  "gpu_smoke_checklist": [
    {"seed": 999, "capacity_name": "stress_075",  "capacity_factor": 0.75, "status": "passed", "evidence_ref": "wave0/M1/stress_075/<cell_id>"},
    {"seed": 999, "capacity_name": "disabled",    "capacity_factor": null, "status": "passed", "evidence_ref": "wave0/M1/disabled/<cell_id>"},
    {"seed": 999, "capacity_name": "nominal_100", "capacity_factor": 1.0,  "status": "passed", "evidence_ref": "wave0/M1/nominal_100/<cell_id>"},
    {"seed": 999, "capacity_name": "slack_125",   "capacity_factor": 1.25, "status": "passed", "evidence_ref": "wave0/M1/slack_125/<cell_id>"}
  ]
}
```

Save as `gate_m1.json`, `gate_m4.json`, `gate_m6.json`. Writing these
files is manual; consuming them is CLI/Python below. Never write
`"passed"` for a smoke that did not actually pass. That is fabrication
and it poisons the whole sweep.

### 6.5 Confirmatory plan (complete, 120 cells) — Python workaround

The CLI has no `--seed-provenance` flag, so a CLI plan is always
`complete=false`, and confirmatory sweep refuses incomplete plans.
Use Python. You need two values first:

- `token_budget`: 13107200 (13.1M tokens/run, frozen design).
- `data_manifest_sha256`: sha256 of the dataset manifest/identity file
  from the HF download. Compute it, do not invent it:

```bash
sha256sum /content/expert-winner-data/manifests/* 2>/dev/null || \
  find /content/expert-winner-data -name "*manifest*" -exec sha256sum {} \;
```

Use the manifest that identifies the exact data build. Record which file
you hashed in your session notes. Then:

```python
import json
from pathlib import Path
from moe_bench.bench.protocol import default_protocol, write_plan

gate = {arm: json.loads(Path(f"gate_{arm.lower()}.json").read_text())
        for arm in ("M1", "M4", "M6")}

protocol = default_protocol(
    arm_ids=("M0", "M1", "M2", "M3", "M4", "M6"),
    gated_arms=("M1", "M4", "M6"),
    gate_evidence=gate,
    token_budget=13107200,
    data_manifest_sha256="<64 lowercase hex from sha256sum above>",
    seed_provenance="power-calculated",
)
plan = write_plan(protocol, Path("/content/plans/confirmatory-plan.json"))
print(plan["cell_count"], plan["complete"])
assert plan["cell_count"] == 120 and plan["complete"] is True
```

Expect `120 True`. If the assert fails, stop: something in the freeze
does not match. Do not edit the plan file to force it.

Keep `confirmatory-plan.json` identical for all 30 units. Upload it to
the results repo once; download it fresh each session. A different plan
file = different cell_ids = resume and analysis break.

### 6.6 Timing-only mini-runs (scheduling only, never evidence)

Use timing runs before committing a full unit to a Colab session. They
derive every command from the seed-999 dev plan and change only the recorded
timing overrides: fewer steps, `--log-interval 1`, evaluation disabled, and
seed 998/1000 for sentinel runs. Model, batch, data, tokenizer, arm wiring,
capacity, deterministic settings, SDPA, and adapter hooks stay frozen.
Expert padding is pinned off. Every artifact is labelled
`non_evidence_timing_only`: timing runs cannot pass M1/M4/M6 gates, cannot
enter confirmatory analysis, and must not tune the scientific design.

Run phases in order and stop at the first failure. Pilot is M0/disabled and
M4/stress_075, 15 steps each. Matrix is all 6 arms x 4 capacities, 10 steps
each, plus M3/stress_075 drift references at both ends (26 runs). Sentinel
is M0/disabled, M3/stress_075, and M4/stress_075 on seeds 998 and 1000,
10 steps each. Primary step statistics discard the first 2 steps; the
summary also reports warmup sensitivity, overhead, drift, seed sensitivity,
and predicted 100-step/unit process time. Evaluation, session setup, export,
and steps 51-100 horizon drift remain excluded unless explicit allowances
are supplied to `timing-summary`.

Dry-run first. It creates nothing and prints the exact argv/env diffs:

```bash
cd /content/expert-winner
moe-bench bench timing --plan /content/plans/dev-plan.json \
  --out-root /content/timing/pilot \
  --megatron-root /content/Megatron-LM \
  --data-train "$TRAIN" --data-valid "$VALID" \
  --tokenizer-dir "$TOKENIZER" \
  --phase pilot --dry-run > /content/timing-pilot-dryrun.json
echo "exit: $?"
tail -1 /content/timing-pilot-dryrun.json
```

Then run pilot, inspect `timing_summary.json`, and only then matrix and
sentinel with `--phase matrix --out-root /content/timing/matrix` and
`--phase sentinel --out-root /content/timing/sentinel`. Real timing runs
preflight the pinned Megatron patch diff, CUDA, and train/validation exports;
require exactly one visible GPU; sample `nvidia-smi` before/during/after;
stop at the first failed run; and resume succeeded runs when the same
command is rerun. Aggregate phases with:

```bash
moe-bench bench timing-summary \
  --out-root /content/timing/pilot \
  --out-root /content/timing/matrix \
  --out-root /content/timing/sentinel
```

Do not call a unit session-safe from early-step timing alone. Schedule it
only when the p90-based bound plus measured evaluation/setup/export
allowances leaves at least 30 minutes spare; otherwise split by capacity.

Measured pilot result and current scheduling bound:
[Timing known so far](execution/timing_known_so_far.md).


---

## 7. Wave 0 — dev seed 999 gates (do this first, before any confirmatory run)

Purpose: prove the whole bench path works on GPU, pass M1/M4/M6 gates,
and answer the gb64-vs-gb16 and D4 questions. Nothing here is evidence
for the paper. Seed 999 only.

Wave 0 checklist (from `waves.py`): gpu_validation_winner_config,
skipped_iters_zero, loss_mask_checked, config_dump_d0_d8,
m1_aux_loss_wiring_smoke, m4_qb_capacity_gate_smoke,
m6_signal_gain_calibration, pairing_hash_checksum_parity,
eval_zero_bias_update_zero_telemetry_pollution.

### 7.1 Run the smokes, one arm-unit at a time

Order: M2, M3 first (core path), then M0, M1, M4, M6. Each unit is
4 capacities × 100 steps. At SDPA speed that is ~3.1h training per unit;
at manual-attention speed it can be ~4.5–5.7h. **Measure the first cell's
s/step from its log before committing to a session plan.** If a full
100-step cell is too slow for gate purposes, that is a design
conversation, not a silent shortcut: gate evidence requires the smoke
as specified. Do not shorten steps by editing code mid-gate.

Per unit (example M2; repeat per arm):

```bash
cd /content/expert-winner
# dry-run first (Section 6.3 pattern, --arms M2)
moe-bench bench sweep --plan /content/plans/dev-plan.json \
  --out-root /content/runs/wave0-M2-seed999 \
  --megatron-root /content/Megatron-LM --nproc-per-node 1 \
  --data-train "$TRAIN" --data-valid "$VALID" \
  --tokenizer-dir "$TOKENIZER" \
  --arms M2 --seeds 999 --expect-cells 4 --allow-incomplete \
  --timeout-s 21600
echo "exit: $?"
```

`--timeout-s` is per cell, default none. 21600 = 6h ceiling per cell so a
hung cell cannot eat the session silently. Default failure behavior:
first failed cell stops the sweep (later cells not attempted). That is
what you want in Wave 0. Do not add `--continue-on-error` here.

There is no live progress output. Monitor in another cell:

```bash
tail -f /content/runs/wave0-M2-seed999/*/logs/stdout.log
cat /content/runs/wave0-M2-seed999/_runner/state.json
```

### 7.2 Verify each finished cell (Section 9 checklist)

For every cell: state SUCCEEDED, summary.json exists with validation NLL,
telemetry has 100 steps × 12 layers = 1200 rows, pairing file exists,
skipped iters 0 in log, saturation present at stress_075, requested sum
correct. Exact commands in Section 9.

### 7.3 The two open decisions

**Bias travel (gb64 vs gb16):** from M3 stress_075 telemetry, look at
`bias_after` at step 100 vs step 1: how far did bias actually travel
(max 0.100 possible)? And did requested TV fall over steps 51–100 vs
early steps? If bias saturates at the travel limit and TV is still
falling at step 100, the horizon is binding and gb16/400 steps deserves
a serious look. If TV flattens well before step 100, gb64 is fine.
Record the numbers. Decide once, before Wave 1. Changing batch size
after Wave 1 invalidates pairing across the sweep.

**D4 loss mask:** check whether valid-token counts vary per row
(telemetry `batch_tokens` per step: constant 64×2048=131072, or varying?).
Constant → per-token loss changes nothing, keep it off. Varying → decide
explicitly and record why, before Wave 1.

### 7.4 Pairing parity

Analysis checks pairing automatically, but verify in Wave 0: for seed 999,
`telemetry/pairing_rank00000.json` first-batch hash and initial-weight
checksum must match across all arms/capacities. Mismatch = pairing is
broken = stop, do not proceed to Wave 1.

```bash
grep -h "first_batch_hash\|initial_weight_checksum" \
  /content/runs/wave0-*-seed999/*/telemetry/pairing_rank00000.json | sort | uniq -c
```

Expect one unique hash and one unique checksum across all Wave 0 cells.

### 7.5 Eval guard

Eval runs at steps 50 and 100. Telemetry must contain training steps
only: exactly steps 1–100, no extra rows, and M0/M1 bias stays zero.
Row count 1200 per cell (Section 9) proves no eval pollution.

### 7.6 Exit criteria for Wave 0

- [ ] All 6 arms × 4 capacities SUCCEEDED on seed 999, verified per Section 9.
- [ ] skipped_iters = 0 everywhere.
- [ ] Pairing parity holds.
- [ ] Bias-travel numbers recorded; gb64/gb16 decision made and written down.
- [ ] D4 decision made and written down.
- [ ] Real s/step on bench path measured; session budget updated honestly.
- [ ] gate_m1.json, gate_m4.json, gate_m6.json written with real refs.
- [ ] Confirmatory plan written, `120 True` (Section 6.5).

Only then Wave 1.

---

## 8. Waves 1–3 — the 120 confirmatory runs

### Unit order (30 sessions)

Execution unit = 1 arm × 1 seed × 4 capacities. Wave order is yours to
enforce by choosing units in this order:

**Wave 1 — mechanism gate (4 units, seed 17):**
M2, then M3, then M0, then M1.
After M2+M3: verify disabled M2=M3 identity and cf 0.75 saturation +
bias divergence (Section 9) BEFORE running M0/M1 or anything else.
If identity fails, hard abort: stop the sweep, debug, do not burn GPU.

**Wave 2 — Phase 1 core (16 units):**
M0, M1, M2, M3 × seeds 23, 42, 101, 202.
(Arm outer, seed inner: all M0 seeds, then M1, etc. Within-wave order
is scheduling, not science; keep it anyway for clean bookkeeping.)

**Wave 3 — Phase 2 extension (10 units):**
M4, M6 × seeds 17, 23, 42, 101, 202.

Total: 4 + 16 + 10 = 30 units = 120 cells.

Anti-peeking: after Wave 1 technical gates pass, all 5 seeds run.
Do not analyze the primary contrast mid-sweep to decide whether to
continue. Technical verification (Section 9) yes; outcome peeking no.

### Per-session commands (example: Wave 1, M2, seed 17)

Session setup = Section 5, complete. Then:

```bash
cd /content/expert-winner
# confirmatory plan downloaded from results repo to /content/plans/
moe-bench bench preflight --plan /content/plans/confirmatory-plan.json \
  --megatron-root /content/Megatron-LM --nproc 1 \
  --export-prefix "$TRAIN" --export-prefix "$VALID" \
  --require-complete-plan

# dry-run
moe-bench bench sweep --plan /content/plans/confirmatory-plan.json \
  --out-root /content/runs/wave1-M2-seed17 \
  --megatron-root /content/Megatron-LM --nproc-per-node 1 \
  --data-train "$TRAIN" --data-valid "$VALID" \
  --tokenizer-dir "$TOKENIZER" \
  --arms M2 --seeds 17 --expect-cells 4 \
  --dry-run > /content/dryrun-wave1-M2-seed17.json
tail -1 /content/dryrun-wave1-M2-seed17.json   # dry-run: 4 cells

# real run (no --allow-incomplete, no --data-test, ever, confirmatory)
moe-bench bench sweep --plan /content/plans/confirmatory-plan.json \
  --out-root /content/runs/wave1-M2-seed17 \
  --megatron-root /content/Megatron-LM --nproc-per-node 1 \
  --data-train "$TRAIN" --data-valid "$VALID" \
  --tokenizer-dir "$TOKENIZER" \
  --arms M2 --seeds 17 --expect-cells 4 \
  --timeout-s 21600
echo "exit: $?"
```

Session budget at SDPA speed: 3.07h training + 0.20h eval + ~0.75h
setup/export ≈ 4.02h, fits a ~5h session. At manual-attention speed it
may not fit. Wave 0's measured s/step decides. If a unit cannot finish
in one session: sweep resume skips SUCCEEDED cells, but resume requires
identical env/selection/paths/timeout and the same run root restored —
so export the partial run root to HF and restore it next session
(Section 10), or split the unit by capacity with `--capacities`
(e.g. two sessions of 2 cells, `--expect-cells 2`, same run root
restored). Never start a unit you cannot export before the session dies.

Resume rules (strict by design): same plan, same selection, same paths,
same shell env, same timeout/continue flags. Any drift → error → restore
exact conditions or use a new run root (loses skip state). A stale
`_runner/sweep.lock` after a kill must be removed manually after
checking the pid inside is dead. Failed cells retry from step 0 as a
new attempt directory (`<cell_id>__attempt_0002`); there is no
checkpoint resume. Failed attempts are kept, never deleted.


---

## 9. Per-run verification and hard aborts

Sweep success means only: exit 0 + parseable validation NLL in the log.
It does NOT verify telemetry. You verify, every cell, every unit.
No exceptions. A SUCCEEDED cell with broken telemetry will be skipped
on resume and poison analysis later.

### Output layout per unit

```
<out_root>/
  sweep_manifest.json        commands, env hash, preflight results
  _runner/state.json         registry: cells -> attempts
  <cell_id>/                 attempt 1 (retries: <cell_id>__attempt_0002)
    plan_snapshot.json
    invocation.json          exact argv + env used
    state.json               RUNNING -> SUCCEEDED/FAILED, exit code
    summary.json             validation NLL parsed from log
    artifact_manifest.json   hash of every file in the run dir
    logs/stdout.log  logs/stderr.log
    telemetry/rank00000.jsonl        1200 rows: 100 steps x 12 layers
    telemetry/pairing_rank00000.json first-batch + weight hashes
    telemetry/adapter_runtime.json
```

### Verification commands (per unit, example wave1-M2-seed17)

```bash
cd /content/runs/wave1-M2-seed17
grep -h '"state"' */state.json                 # 4x SUCCEEDED
ls */summary.json                              # 4 files
wc -l */telemetry/rank00000.jsonl              # 1200 each
ls */telemetry/pairing_rank00000.json */telemetry/adapter_runtime.json
grep -i "skipped" */logs/stdout.log | tail -5  # skipped iterations: 0
grep -h "validation loss" */logs/stdout.log    # steps 50 and 100, per cell
```

Telemetry row fields include `requested_counts`, `admitted_counts`,
`capacity_counts`, `bias_before`, `bias_after`, `dropped_total`,
`all_experts_saturated`, `controller_metrics.optimizer_update_applied`.
Invariants enforced at write time: sum(requested) = 2 × batch_tokens;
admitted ≤ capacity; disabled rows have requested == admitted, dropped 0.

### Hard-abort check (Python, no CLI)

Assemble one record per finished cell and run `check_hard_abort`.
It raises on: disabled M2≠M3 identity (per seed), skipped_iters > 0,
requested sum mismatch, zero saturation at stress_075. Missing or
malformed evidence raises too — it never passes silently.

```python
import json
from pathlib import Path
from moe_bench.bench.waves import check_hard_abort

# Build records from telemetry + logs. identity_hash: hash of the
# disabled cell's telemetry bias/count trajectory — use the same
# computation for M2 and M3; they must match exactly.
records = []
for cell_dir in sorted(Path("/content/runs/wave1-M2-seed17").glob("*")):
    if not (cell_dir / "state.json").exists():
        continue
    rows = [json.loads(l) for l in
            (cell_dir / "telemetry/rank00000.jsonl").read_text().splitlines()]
    # fill arm_id/capacity_name/seed from plan.json cells[] by cell_id,
    # skipped_iters from logs/stdout.log, requested_total =
    # sum over rows of sum(requested_counts), expected = 100 steps x
    # 12 layers x 64 x 2048 x 2 (minus padding if batch_tokens varies),
    # saturation_fraction for stress_075 = mean(all_experts_saturated),
    # identity_hash for disabled M2/M3.
    records.append({...})  # <-- assemble explicitly, no defaults

print(check_hard_abort(records))  # {'status': 'pass', ...} or raises
```

The record assembly is deliberately manual: you look at the numbers.
If it raises HARD ABORT, the sweep stops. Debug before any more GPU.

Wave 1 extra check after M2+M3 seed 17: bias divergence at stress_075
(M2 bias trajectory vs M3) must be nonzero and saturation present.
Zero divergence + saturation = the mechanism is not engaging; stop.

---

## 10. Export to Hugging Face (after every unit)

No CLI. Python manifest + manual upload. Never overwrite a completed unit.

```python
from pathlib import Path
from moe_bench.bench.export_manifest import (
    build_export_manifest, write_export_manifest,
    verify_export_manifest, plan_hf_upload)

unit_dir = Path("/content/runs/wave1-M2-seed17")
manifest = build_export_manifest(
    "wave1-M2-seed17", unit_dir, repo_id="hellxhell/expert-winner-results")
write_export_manifest(unit_dir, manifest)      # refuses overwrite
print(verify_export_manifest(unit_dir, manifest))
upload = plan_hf_upload(manifest)              # describes only
print(upload["never_overwrite"], len(upload["uploads"]))
```

Then upload manually with the HF API (token from Colab secret, as in
Section 5 Cell 6). Upload every file in `upload["uploads"]` to its
`path_in_repo` (`units/<unit_id>/...`), plus `export_manifest.json`.
Before uploading, check the destination does not already exist in the
repo; if it does, STOP — that unit was already exported; investigate,
do not overwrite.

```python
from huggingface_hub import HfApi
api = HfApi()  # uses HF_TOKEN env
# check first: list repo files, confirm units/wave1-M2-seed17/ absent
api.upload_folder(
    folder_path=str(unit_dir),
    path_in_repo="units/wave1-M2-seed17",
    repo_id="hellxhell/expert-winner-results",
    repo_type="dataset",
)
```

Create the private results repo once, before Wave 1, and upload
`confirmatory-plan.json` + gate evidence files to it. Each session:
download plan fresh; after the unit: manifest, verify, upload, then
disconnect. Results out before session end, every time. No exceptions.

Per unit size is small (logs + telemetry + configs, no checkpoints —
the builder emits no save/load flags). If a run dir is gigabytes,
something wrote checkpoints by Megatron default; investigate before
uploading.

---

## 11. Analysis (after all 120, or per-wave technical checks)

```bash
moe-bench bench analyze --plan /content/plans/confirmatory-plan.json \
  --run-root /content/runs-all \
  --out-dir /content/analysis-final
cat /content/analysis-final/report.md
```

`--run-root` must contain the cell run dirs (registry layout). If units
were exported per-session, download all units from HF and assemble one
run root with the cell dirs + `_runner/state.json` structure the sweep
wrote, or analyze per unit root for technical checks. `analysis.json`
is immutable: if it exists, analyze refuses. Use a fresh `--out-dir`
per analysis.

Reading output:

- `report.md`: human summary — pairing parity, run counts, primary
  ΔTV + 95% bootstrap interval, Holm table. It does NOT print primary
  p-values.
- `analysis.json` → `primary_contrast`: definition, `alpha 0.05`,
  `hypothesis mean_d_greater_than_zero`, `multiplicity
  single_confirmatory_unadjusted`, and `status_label`. Only
  `confirmatory_complete` (complete plan + full 120 matrix + pairing
  verified) supports the confirmatory claim. Anything else is partial
  or exploratory — label it that way.
- `primary_contrast.effect.inference`: paired t (one/two-sided p, CI),
  exact permutation, bootstrap CI, `reject_h0_*` flags.
- `secondary_nll_contrast`: `exploratory_non_inferiority_check`,
  confirmatory false. Preservation check only.
- `secondary_comparisons`: M3 vs other arms ΔNLL, Holm-adjusted
  (`p_value_holm`), confirmatory false.
- `run_metrics`: per arm|capacity|seed window metrics (TV, MaxVio,
  MinVio, CV, UTR, DER, drop rate, saturation, bias activity).
- `bias_divergence_m2_vs_m3`, `pairing_parity`, `run_inventory`:
  check inventory first — missing/failed cells change what any
  number means.

Paper honesty reminders: MaxVio here is the per-batch variant averaged
over steps 51–100 and 12 layers — label it. UTR/DER window is 50 steps
vs literature 2000 — declare it. M4 is a histogram adaptation of QB,
not exact QB. Mechanism study at 13.1M tokens/run, not a quality result.
Hou & Yurtsever must be cited; feedback-control framing is theirs.

---

## 12. Failure table

| Symptom | Likely cause | Exact fix |
|---|---|---|
| CPU runtime, torch `+cpu` | Colab gave CPU despite T4 selected | Disconnect + delete runtime, reconnect, recheck Cell 1 |
| Adapter crash at worker start, patch/checkout error | Compatibility patch not applied, or wrong Megatron commit | Section 5 Cell 4; verify HEAD = pinned SHA, one modified file |
| Preflight passes, workers crash | Check `adapter_runtime.json`/stderr: verify `MOE_SDPA=1`, `MEGATRON_ROOT`, and `helpers_cpp` | Preflight now hashes the exact SDPA+MLP patch diff; inspect `logs/stderr.log` |
| `helpers_cpp` import error | Wrong Python ABI / not built | Rebuild Section 5 Cell 5; suffix must match `python3 --version` |
| HF repo-not-found | Missing `repo_type="dataset"` | Add it (Section 5 Cell 6) |
| EOS / tokenizer crash | tokenizer_config missing eos_token | Section 5 Cell 7, every session |
| Plan INCOMPLETE, sweep refuses | CLI plan (seed_provenance) or missing token budget / data sha / gates | Section 6.5 Python plan; assert `120 True` |
| `plan already exists` | Plans immutable | New filename; never edit a plan |
| Selection error / expect-cells mismatch | Wrong arm/capacity/seed names | Capacity names are `disabled,slack_125,nominal_100,stress_075`; check plan cells |
| Test prefix rejected | `--data-test` on confirmatory | Remove it. Test split untouched, always |
| Extra-arg refused | Allowlist empty by design | No operator flags. Code change + test, or nothing |
| OOM | Micro-batch raised, or seq/batch changed | mb1/gb64 frozen. If OOM at frozen config, stop and debug; do not shrink silently |
| Skipped iters > 0 | fp16 overflow | Hard abort. Check loss scale 65536 in argv; run is invalid, bias rolled back, cell failed by design |
| SUCCEEDED but telemetry missing/short | Sweep success ≠ telemetry verified | Section 9 checks. Treat cell as failed; new attempt via re-invoking sweep after removing nothing — failed dirs are kept |
| Resume refuses: manifest/env drift | Different env, paths, timeout, selection | Restore exact conditions or new run root |
| Stale sweep.lock | Kill/power loss | Check pid in lock is dead, then remove lock file manually |
| Cell timeout | `--timeout-s` exceeded; process group killed | Cell FAILED, retry from step 0 on re-invoke. Raise timeout deliberately if cell was healthy |
| `/tmp` full, pytest/weird failures | tmpfs filled with temp dirs | Clean `/tmp`, set `TMPDIR` to workspace disk |
| Auth/token errors | HF_TOKEN secret missing/expired | Reset Colab secret; never paste token in cells/chat |
| Slow steps (~40 s/step) | Check `t4_perf_probe.py`: thermal throttle, unaligned expert GEMMs, or SDPA mask fallback | Run Cell 4b; test `MOE_BENCH_PAD_EXPERTS_TO=8` or `16` if SM75 unaligned GEMMs dominate |

---

## 13. Per-session checklist (copy-paste)

```text
[ ] T4 confirmed: nvidia-smi + torch CUDA True, not +cpu
[ ] Cloned expert-winner + Megatron; Megatron HEAD = 62c063f...
[ ] expert-winner HEAD recorded: __________
[ ] pip install --no-deps -e . ; pybind11 ninja; moe-bench --help ok
[ ] Both SDPA + MLP patches applied; git status = 2 modified files
[ ] helpers_cpp built; import ok
[ ] Data downloaded fresh (pinned revision); TRAIN/VALID/TOKENIZER verified by ls
[ ] Tokenizer EOS fix applied and printed
[ ] Plan downloaded (confirmatory) or dev plan written; cell count checked
[ ] Preflight passed
[ ] Dry-run: 4 cells, argv read, no test path
[ ] Unit: wave___ arm___ seed___ ; start time _____
[ ] Sweep exit 0; 4x SUCCEEDED; 4x summary.json
[ ] Telemetry 1200 rows x4; pairing + adapter_runtime present
[ ] Skipped iters 0; validation loss at 50 and 100
[ ] Hard-abort check passed (Wave 1 M2+M3: identity + divergence checked)
[ ] Export manifest built + verified; uploaded to HF; no overwrite
[ ] Session notes updated; runtime disconnected
```

---

## Appendix: commands verified while writing this guide

Run on CPU in this repo at `6bec453`, all behaved as documented:
`moe-bench --help`, `bench --help`, and `--help` for plan, preflight,
sweep, build-command, launch-megatron, analyze;
`bench plan` default (60 cells, M0/M2/M3 ungated, INCOMPLETE);
`bench plan --plan-kind dev --arms M0,M1,M2,M3,M4,M6` (24 cells);
`bench preflight --allow-skipped` on dev plan (passed with skips);
`bench sweep --dry-run` with dummy data prefixes (refused without
`--allow-incomplete`, then exit 0, 4 cells, full frozen argv emitted).

Not verified here (needs GPU / your session): any real training cell,
Wave 0 gates, HF upload, complete-plan Python against real gate
evidence. Those are exactly what Wave 0 exists to prove.
