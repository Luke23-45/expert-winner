# Smoke data card

Local authored prose for CPU smoke runs and smoke-datamodule
development ONLY. This is NOT FineWeb, NOT a research corpus, and
NOT training evidence. It exists so the bench pipeline (documents,
splits, tokenization, ordering, packing, export, verification) can
run end to end without downloading anything, and so the benchmark
can select a tiny dataset with the same command surface as the
full dataset.

Source layout: `smoke_data/pages/*.md`, one file per page. Each
page starts with a Markdown title line (skipped by the parser);
every blank-line-separated paragraph after it is one document, with
id `<page>-<para>` (for example `01-routing-03`).

License: smoke-local (authored for this repository).
Pinning: the dataset revision is SHA-256 of the pages tree (sorted
file names + bytes), first 40 hex chars, pinned in
`src/moe_bench/config/data/smoke.yaml` by
`moe-bench data seed-smoke --repin` and verified by every seed.
The tokenizer revision is SHA-256 of `vocab.json`, pinned the same
way in `src/moe_bench/config/tokenizer/smoke-wordlevel.yaml`.
A change to any page without a re-pin fails closed.

See `docs/implementation_plan/smoke_datamodule_plan.md` for the
full design, including what the smoke run does and does not prove.
