# Smoke bench + training how-to

How to take the smoke dataset from a verified build to a reviewable
bench matrix and a GPU smoke training run. The original design is kept
in the [archived smoke datamodule plan](../research_history/superseded_plans/smoke_datamodule_plan.md);
this guide and the [architecture guide](moe_bench_architecture.md)
describe the current implementation.

## 1. Build the smoke dataset (recap)

```sh
moe-bench data seed-smoke --dataset smoke --data-root ./data
moe-bench data build-documents --dataset smoke --data-root ./data
moe-bench data assign-splits --dataset smoke --data-root ./data
moe-bench data tokenize --dataset smoke --data-root ./data
moe-bench data build-order --dataset smoke --data-root ./data --seed 17
moe-bench data pack --dataset smoke --data-root ./data --seed 17
moe-bench data verify --dataset smoke --data-root ./data --allow-incomplete
```

`--allow-incomplete` is expected: the smoke token budget is null by
design, so the plan is INCOMPLETE (see section 3). Expected
numbers for the committed corpus: 48 documents, splits 37/6/5,
3353 tokens.

## 2. Export the three splits (conventional layout)

```sh
moe-bench export megatron --dataset smoke --data-root ./data \
  --split train --out-prefix ./data/exports/smoke_train
moe-bench export megatron --dataset smoke --data-root ./data \
  --split validation --out-prefix ./data/exports/smoke_validation
moe-bench export megatron --dataset smoke --data-root ./data \
  --split test --out-prefix ./data/exports/smoke_test
moe-bench export verify --prefix ./data/exports/smoke_train
moe-bench export verify --prefix ./data/exports/smoke_validation
moe-bench export verify --prefix ./data/exports/smoke_test
```

These exact prefix names are the convention `run_matrix --dataset
smoke` fills from (section 4). Exports elsewhere work for bench
launch (explicit prefixes) but are NOT found by `--dataset`
filling — pass explicit `--megatron-arg` values instead.

## 3. Bench plan and preflight (no stress cell)

```sh
moe-bench bench plan --dataset smoke --data-root ./data \
  --out plan-smoke.json --seeds 17 \
  --capacities disabled,slack_125,nominal_100
moe-bench bench preflight --plan plan-smoke.json \
  --export-prefix ./data/exports/smoke_train \
  --export-prefix ./data/exports/smoke_validation \
  --export-prefix ./data/exports/smoke_test \
  --allow-skipped
```

Rules that are guardrails, not gaps:

- **No `stress_075` in a smoke matrix.** The smoke plan is
  INCOMPLETE (token budget null), and `launch_builder` refuses the
  primary stress cell from an incomplete plan even with
  `--allow-incomplete`. The stress cell stays a full-data
  treatment. Do not work around this.
- **`--dataset` binds the plan** to one build's identity hash
  (`data_manifest_sha256`). With several builds, pass
  `--data-manifest-sha` explicitly.
- **Bench launch passes the tokenizer correctly:** `--tokenizer-type
  HuggingFaceTokenizer --tokenizer-model <tokenizer dir>`, so a
  smoke bench run trains on smoke token ids by construction.

Review a cell's command without launching (needs a Megatron
checkout for the script-path check; on a box without one, a
review-only placeholder script satisfies only the existence check
and must never be launched):

```sh
moe-bench bench build-command --plan plan-smoke.json --cell-id <cell> \
  --megatron-root <root> --nproc-per-node 1 \
  --data-train ./data/exports/smoke_train \
  --data-valid ./data/exports/smoke_validation \
  --data-test ./data/exports/smoke_test \
  --tokenizer-dir ./data/smoke/tokenizer/smoke-wordlevel \
  --allow-incomplete
```

## 4. GPU smoke training via run_matrix

Dry-run first (prints commands, runs nothing):

```sh
python experiments/megatron_feedback/run_matrix.py \
  --megatron-root /content/Megatron-LM \
  --output-root ./runs/smoke_gpu1 \
  --profile smoke --data-mode real --dataset smoke
```

Then the real run (adds `--execute`; GPU auto-detection applies):

```sh
python experiments/megatron_feedback/run_matrix.py \
  --megatron-root /content/Megatron-LM \
  --output-root ./runs/smoke_gpu1 \
  --profile smoke --data-mode real --dataset smoke --execute
```

What `--dataset smoke` fills (only when `--data-mode real`):

- `--train-data-path ./data/exports/smoke_train`,
  `--valid-data-path ./data/exports/smoke_validation`,
  `--test-data-path ./data/exports/smoke_test`
- No `--split`: per-split files ARE their splits (80/10/10 fixed
  when the data was built). Megatron forbids `--split` together
  with per-split paths, and the filling refuses an explicit
  `--split` without a blended `--data-path`.
- `--tokenizer-type HuggingFaceTokenizer`,
  `--tokenizer-model ./data/smoke/tokenizer/smoke-wordlevel`
- `--data-fingerprint`: SHA-256 over the three export manifests +
  the tokenizer manifest, recorded in the run manifests. It is
  provenance (naming the exact inputs), not a verification.

Rules:

- **Explicit wins:** any flag already in `--megatron-arg` keeps
  the user's value; only the remaining defaults are filled.
  `--data-root` overrides the `./data` default (resolved to an
  absolute path so the torchrun working directory cannot redirect
  it). Missing conventional files fail closed before any paid time.
- **`--dataset smoke` requires `--data-mode real`.** Mock mode
  generates synthetic data and takes no dataset; combining them is
  refused.
- **Paper + smoke is refused.** The paper profile must never run
  on smoke data: smoke exports are a wiring check, not paper
  evidence. `--profile paper --dataset smoke` exits with that
  refusal before any checkout check.
- **`--dataset fineweb` fills nothing** (fineweb exports have no
  conventional location); paper runs keep their explicit arguments
  and fingerprint, as before.
- **Model dims stay the smoke profile's** (2 layers, hidden 128,
  seq 128, matching smoke.yaml). Smoke vocab is 850, not a paper
  vocab; paper dims with smoke data are not offered.

## 5. Full Colab run, start to finish (the training run itself)

This box has no GPU hardware (no NVIDIA device, no driver), so
the training step cannot run here — Megatron itself refuses with
"Megatron requires CUDA." The training step runs in Colab, on a
GPU runtime, with the exact commands below. The smoke code
(Phases 1–4 + the `--train-data-path` fix + the audit fixes) is
on origin main (`73ed4cd`, pushed 2026-11-04), so the Colab
clone needs no patch file.

```sh
# Runtime > Change runtime type > T4 GPU.
git clone https://github.com/Luke23-45/expert-winner.git
cd expert-winner
pip install -e . -q
git clone https://github.com/NVIDIA/Megatron-LM.git
cd Megatron-LM && git checkout 62c063f2b731b57b1c2031b2b4f4c6a769271ccb && cd ..
# One-command CPU gate inside Colab (same as §1–§2, proves the
# data path before any GPU time):
python -m moe_bench.cli data smoke-run --data-root ./data
# Build Megatron's dataset helper extension (helpers.py imports
# helpers_cpp with no fallback; without this the run dies at
# dataset build with an ImportError):
pip install pybind11 -q
apt-get update -qq && apt-get install -y build-essential python3-dev
(cd ../Megatron-LM/megatron/core/datasets && c++ -O3 -Wall -shared -std=c++17 -fPIC $(python3 -m pybind11 --includes) helpers.cpp -o helpers_cpp$(python3-config --extension-suffix))
# The training run (GPU auto-detection: 1 GPU -> nproc 1).
# --execute applies the Megatron compat patch itself; the checkout
# must be clean at the pinned SHA first, which the clone above is.
python experiments/megatron_feedback/run_matrix.py \
  --megatron-root ./Megatron-LM \
  --output-root ./runs/smoke_gpu1 \
  --profile smoke --data-mode real --dataset smoke \
  --data-root ./data --execute
# Analyze the completed runs (validation loss + violations):
python experiments/megatron_feedback/analyze.py ./runs/smoke_gpu1
```

What "training" looks like: torchrun prints iteration lines and
`validation loss at iteration N on validation set ... lm loss
value: X` lines (those are what `analyze.py` parses; exit 0 with
no violations is the wiring pass). `--steps` defaults to the
smoke profile's 20; pass `--steps 2` for a first quick proof.
This run trains on smoke token ids (WordLevel vocab 850) — it
proves the smoke prefix + tokenizer dir actually train under
Megatron. It is not paper evidence and must never be quoted as a
routing result.

Two Colab gotchas, found by the CPU audit before any GPU time:

- **Check the GPU first (`nvidia-smi`).** `--bf16` is hardcoded
  in the run command, and bf16 matmuls need Ampere or newer. On a
  pre-Ampere GPU (free-tier T4), the run will fail at the first
  matmul, and `--megatron-arg --fp16` cannot fix it (Megatron
  refuses both flags together). On T4, replace `--bf16` with
  `--fp16` in the local `run_matrix.py` copy before executing —
  a wiring-only change, since both arms use the same flag.
- **Reruns need a fresh `--output-root`.** Execute refuses a
  non-empty output directory; delete `./runs/smoke_gpu1` or pick
  a new path before rerunning.
