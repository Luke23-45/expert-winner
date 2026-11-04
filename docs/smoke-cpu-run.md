# CPU smoke run: what runs, what does not, and how to switch to full data

## The one command that must pass before any paid GPU run

```bash
python scripts/smoke_cpu_run.py
```

It runs, on an ordinary CPU with zero downloads and zero GPU, the whole
bench path the GPU run depends on:

```
seed (if needed) -> documents -> splits -> tokenize -> order (seed 17)
-> pack -> Megatron export -> export verification -> protocol checks
-> analyzer wiring check
```

Observed on this VM (2026-11-04, 4 CPUs, torch CPU-only venv):

| stage | observed result |
|---|---|
| smoke documents | 12 (891 words, 388 word types, vocab 390) |
| splits | train 12, validation 0, test 0 (98/1/1 hash split of 12 docs) |
| export train | 12 sequences, 1030 tokens; `.idx` read-back agrees (12/1030) |
| protocol checks | 8 passed, 0 failed, 1 skipped |
| analyzer wiring | rc 0, 0 violations, 1 no-drop pair |

The one skipped check is `token_budget_supplied`: the smoke settings
leave `data.token_budget` null on purpose. The budget is frozen after
the baseline-only pilot (dataset protocol section 2/5); inventing a
number for smoke would be gaming the check. `moe-bench data verify`
on a full build still requires it.

Reruns work: a second run reuses the existing build and export, and
`--rebuild` deletes `builds/` + `exports/` under the dataset and reruns
everything. The seeded source/tokenizer tree is never rebuilt unless
`seed_smoke_data.py --force` is used.

## The switch: smoke data vs full data

The switch is deliberately boring. Same stages, same export code, same
analysis code; only the data root and the pinned revisions change.

| | smoke (CPU) | full (GPU path) |
|---|---|---|
| data root | `./data-smoke` (git-ignored) | `./data` |
| dataset | `smoke-2page`, repo `local/smoke-2page` | `fineweb_10bt`, `HuggingFaceFW/fineweb` |
| revision | SHA-256 of `scripts/smoke_text.md` (first 40 hex) | pinned FineWeb commit from `resolve-source` |
| tokenizer | offline word-level, repo `local/smoke-wordlevel` | GPT-2, pinned Hub revision |
| sequence length | 128 (smoke override) | 2048 (protocol) |
| entry point | `scripts/smoke_cpu_run.py` | `moe-bench data ... --data-root ./data` |

Full-data commands (unchanged, still the real path):

```bash
moe-bench data resolve-source --data-root ./data
moe-bench data acquire --data-root ./data --shards N
moe-bench data acquire-tokenizer --data-root ./data
moe-bench data build-documents --data-root ./data
moe-bench data assign-splits --data-root ./data
moe-bench data tokenize --data-root ./data
moe-bench data build-order --data-root ./data --seed 17
moe-bench data pack --data-root ./data --seed 17
moe-bench export megatron --data-root ./data --split train ...
moe-bench data verify --data-root ./data
```

GPU adapter wiring needs no data at all (mock data), and is a separate
check from this pipeline run:

```bash
python experiments/megatron_feedback/run_matrix.py \
  --megatron-root /path/to/Megatron-LM \
  --output-root "$PWD/experiments/megatron_feedback/runs/smoke_gpu1" \
  --profile smoke --steps 20 --execute
```

## What this does NOT prove (read before quoting it)

1. **Megatron-LM cannot run on this CPU box.** There is no Megatron
   checkout here, no CUDA device, and Megatron requires CUDA. A literal
   "run Megatron on CPU" is not achievable here, and pretending the
   pipeline run is a training run would be dishonest. The pipeline run
   de-risks everything around training; the GPU smoke command above
   de-risks the adapter itself.
2. **Smoke token ids are not GPT-2 ids.** The smoke tokenizer is
   word-level (vocab 390); the paper run uses GPT-2 BPE (vocab 50,257).
   The smoke export proves the indexed format and the export code, not
   that a GPU run can consume the smoke prefix. Never feed the smoke
   prefix to a GPU run expecting GPT-2 tokens.
3. **Smoke results are not research results.** The analyzer stage in
   the runner completes 4 *synthetic* run directories and checks the
   analyzer accepts them (rc 0, no violations). Those loss lines are
   invented for wiring purposes and must never be quoted as training
   outcomes.
4. **One schema deviation, documented.** `TokenizerManifest.validate`
   requires `library == "transformers"`. The smoke manifest therefore
   records `library="transformers"` with
   `library_version="smoke-wordlevel-substitute (not transformers)"`,
   following the test suite's own convention (its injected fake
   tokenizer ships with `library_version="test-fixture"`). The repo id
   (`local/smoke-wordlevel`), the vocab file, the tokenizer config,
   and this document all say it is a substitute. Product validation
   was deliberately NOT weakened to accommodate smoke tooling.
5. **Revisions are content fingerprints, not Hub commits.** The smoke
   data revision is SHA-256 of the smoke text; the tokenizer revision
   is SHA-256 of the vocab file. They pin the smoke inputs exactly,
   but they are not FineWeb or GPT-2 commits and must never be cited
   as such.

## Files

- `scripts/smoke_text.md` — two pages of authored prose (the corpus).
- `scripts/smoke_common.py` — document splitting, revision digests,
  smoke settings overrides.
- `scripts/smoke_tokenizer.py` — offline word-level tokenizer.
- `scripts/seed_smoke_data.py` — builds the `data-smoke/` tree.
- `scripts/smoke_cpu_run.py` — the end-to-end CPU runner.
- `tests/test_smoke_cpu_pipeline.py` — regression test (seed + stages
  + export + checks in a temp dir).
