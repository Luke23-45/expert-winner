# Smoke bench + training how-to

How to take the smoke dataset from a verified build to a reviewable
bench matrix and a GPU smoke training run. This is the Phase 3
surface of the smoke datamodule; the design lives in
`docs/implementation_plan/smoke_datamodule_plan.md`.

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
- `--split 80,10,10` (matching smoke.yaml)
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
