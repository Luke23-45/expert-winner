# CPU smoke run: what runs, what does not, and how to switch to full data

## The one command that must pass before any paid GPU run

```bash
.venv/bin/python -m moe_bench.cli data smoke-run --data-root ./data
```

It runs, on an ordinary CPU with zero downloads and zero GPU, the
whole bench data path the GPU run depends on. It always rebuilds
from scratch (the dataset is tiny), so rerunning it is safe: it
reseeds, rebuilds, re-exports, and re-verifies instead of failing
on existing stages.

## What it runs, in order

1. **Seed** the smoke dataset from the committed corpus
   (`smoke_data/pages/`, 12 pages → 48 documents, vocab 850) into
   `<data-root>/smoke/`, with the committed HuggingFace WordLevel
   tokenizer (`smoke_data/tokenizer/`) copied in and re-verified.
2. **Build** documents, assign splits, tokenize with the
   production tokenizer loader (no injection), order and pack
   with seed 17.
3. **Verify** the protocol checks.
4. **Export** all non-empty splits to `<data-root>/exports/` and
   verify each export, then print the bench plan / preflight /
   training commands (it does not run them; those live in
   `docs/guides/smoke-bench-howto.md`).

## Expected output (pinned corpus)

| Step | Expected |
| --- | --- |
| Documents | 48 (12 pages, paragraphs-per-page) |
| Splits | train 37 / validation 6 / test 5 (all non-empty) |
| Tokens | 3353 total; exports train 2545 / validation 435 / test 373 |
| Packed rows | 19 (seed 17) |
| Checks | 8 passed / 0 failed / 1 skipped (token budget null by design) |

If any step fails, the run fails closed with the failing artifact
named. Do not work around a failure by editing the corpus without
re-pinning (see the datamodule plan §3).

## What this proves, and what it does not

- **Proves:** the bench data pipeline (documents → splits →
  tokenize → order → pack → verify → export) works end to end on
  CPU, and the smoke exports are well-formed Megatron prefixes.
- **Does not prove:** that Megatron trains on them (vocab padding,
  dataloader split handling under Megatron are GPU-side; that is
  Phase 5, costed separately), that the analyzer wiring works (that
  is covered by the suite's smoke-wiring tests, which run the real
  analyzer on synthetic completed runs — it is not part of
  `smoke-run`), or anything about routing quality (no model is
  trained here).
- **Never quote as outcomes:** the analyzer wiring test's synthetic
  loss lines are invented for wiring, and the smoke corpus is
  authored prose, not benchmark data.

## Smoke ids and the GPU run (supersedes the prototype doc)

The prototype-era rule "never feed a smoke prefix to a GPU run"
no longer applies. Smoke token ids are now real HuggingFace
WordLevel ids for the smoke tokenizer (vocab 850), and the smoke
exports are meant to go to a GPU **smoke** run:
`run_matrix --profile smoke --data-mode real --dataset smoke`
(or bench launch with the smoke prefixes + smoke tokenizer dir).
What is still forbidden is a **paper** run on smoke data
(vocab/seq mismatch; `run_matrix` refuses paper + smoke outright).

## Switching to full data

Smoke and full data differ only in the dataset selection; the
stages are shared. Every command takes `--dataset fineweb|smoke`
(defaults differ per leaf; `smoke-run` only runs smoke and refuses
fineweb).

| | Smoke | Full (FineWeb) |
| --- | --- | --- |
| Source | `smoke_data/` (committed) | HuggingFaceFW/fineweb, sample-10BT (pinned commit) |
| Derived tree | `<data-root>/smoke/` | `<data-root>/fineweb_10bt/` |
| Tokenizer | `smoke-wordlevel` (WordLevel, 850) | `gpt2` |
| Splits | 80/10/10 | 98/1/1 |
| Sequence length | 128 | 2048 |
| Seed | `moe-bench data seed-smoke --data-root ./data` (or the one-command `smoke-run`, which seeds internally) | `resolve-source` / `acquire` / `acquire-tokenizer`, then the individual stage leaves |

Bench plan and training selection for both datasets is documented
in `docs/guides/smoke-bench-howto.md`.
