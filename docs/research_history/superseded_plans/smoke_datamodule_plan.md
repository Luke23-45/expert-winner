# Smoke datamodule: end-to-end implementation plan

**Archive status:** Historical design plan. The smoke data workflow is now implemented in `src/moe_bench/data/`; use the [smoke training guide](../../guides/smoke-bench-howto.md) and [architecture guide](../../guides/moe_bench_architecture.md) for current instructions. The plan text below is retained as design history, not current implementation status.

## 0. What "datamodule" means here

There is no datamodule in the codebase today. The word appears only in an
archived, superseded plan (`docs/research_history/superseded_plans/
architecture_implementation_plan.md`, a Lightning idea that was never
built). In this plan, "datamodule" means:

> A dataset's source + tokenizer + build configuration and its
> acquisition entry points, producing the shared build layout that the
> rest of the benchmark already consumes.

It is NOT a Lightning module and NOT training code. Training is Megatron,
invoked by `bench launch-megatron` / `experiments/megatron_feedback/
run_matrix.py`. The datamodule's job ends at verified Megatron export
prefixes (`.bin` / `.idx` + manifest) and a tokenizer directory. That
boundary is what makes "mirror the FineWeb datamodule" achievable
without duplicating the pipeline: the two datamodules differ only at
the source and tokenizer; everything downstream is shared.

## 1. Current state (researched 2026-11-04)

### 1.1 The FineWeb datamodule (the thing to mirror)

One dataset, hard-selected by config defaults, with no named choice:

- Config groups (`src/moe_bench/config/`): `main.yaml` defaults to
  `data: fineweb_10bt`, `tokenizer: gpt2`, `build: default`.
  `data/fineweb_10bt.yaml` pins repo `HuggingFaceFW/fineweb`,
  config `sample-10BT`, prefix `sample/10BT/`, 98/1/1 splits,
  sequence length 2048, EOD on, exact-normalized-text dedup.
  `tokenizer/gpt2.yaml` pins `openai-community/gpt2` and its files.
- Settings (`src/moe_bench/settings.py`) are strict: exact keys,
  revision must be null or a full 40-hex SHA, `card_url` must be
  http(s), `source_prefix` relative ending in `/`, salts distinct,
  `train_max < validation_max`, `eod_appended` must be true, dedup
  policy must be exactly `exact-normalized-text-before-split`,
  tokenizer files relative without `..`, build dtype must be `int32`.
  A smoke config must satisfy every one of these; that strictness is
  what makes smoke a first-class dataset instead of a hack.
- Stages (`src/moe_bench/data/`): `source.py` (Gate 0: resolve Hub
  commit + listing), `acquire.py` (download + verify shards),
  `tokenizer.py` (acquire + load pinned tokenizer),
  `documents.py` (ids, canonical text, dedup from parquet shards),
  `splits.py` (salted document-hash split), `packing.py`
  (tokenize + order + pack), `pipeline.py` (build identity, stage
  gates, immutable manifests), `checks.py` (protocol acceptance),
  `paths.py` (the layout grammar — see §2).
- Layout grammar (`paths.py`): everything under a data root:
  `<root>/<dataset>/source/resolved_source.json`,
  `<root>/<dataset>/raw/<shards>.parquet` + `source_files.*`,
  `<root>/<dataset>/tokenizer/<name>/` + manifest,
  `<root>/<dataset>/builds/<build_id>/` (immutable, identity-bound).
  The dataset directory is `dataset_dir(root, settings.data.name)`.
- Export (`src/moe_bench/export/megatron.py`): `export_split(settings,
  dataset, build, split, out_prefix, max_documents=None)` writes one
  split as a Megatron MMap prefix; outputs are immutable;
  `verify_export` re-checks hashes, index agreement, and
  `.bin` size == `token_total * 4`. Note the existing smoke concept:
  `max_documents` truncates an export and the manifest records
  `smoke_truncated` — truncation is NOT what the smoke datamodule
  does (smoke is a full build of a tiny dataset, not a truncated
  FineWeb build; the two must never be confused).
- Tokenizer loading (`tokenizer.py`): production loading is
  `AutoTokenizer.from_pretrained(dir, local_files_only=True,
  use_fast=True)`, then the manifest is built from the loaded
  tokenizer (EOS id, vocab size, `library="transformers"`).
  Consequence: any tokenizer directory holding a valid fast
  `tokenizer.json` loads through the production path with no code
  change. This is the key to Phase 2 (§5).

### 1.2 Selection today: implicit, not named

- `moe-bench data ...` leaves take `--data-root` and `--set` only
  (`cli.py::_add_common_args`). There is no `--dataset` flag anywhere.
  Selection today = config default (`fineweb_10bt`) + `--data-root` +
  `--set` overrides. Verified by probe: Hydra group overrides work —
  `load_settings(overrides=["data=fineweb_10bt",
  "tokenizer=gpt2"])` composes, and a bad group fails closed listing
  available options. So adding config groups is sufficient to make
  selection real for the data stages; no new config machinery is
  needed.
- `moe-bench bench plan` explicitly REJECTS `--set` (`cli.py`:
  "bench plan does not consume Hydra overrides"). Dataset selection
  for bench therefore cannot ride `--set`; it needs its own flag.
- `moe-bench bench build-command` / `launch-megatron` take explicit
  `--data-train`, `--data-valid`, `--data-test`, `--tokenizer-dir`.
  `LaunchConfig.validate` checks those paths exist;
  `bench preflight --export-prefix` re-verifies prefixes
  (`verify_export`, fast). Benchmark-side selection is therefore by
  explicit prefix paths today; the plan adds a named shortcut on top
  of it, not a replacement for it.
- `bench protocol`: plan completeness = `token_budget` AND
  `data_manifest_sha256` both non-null (`protocol.py`). The sha field
  is recorded provenance only — nothing validates it against a build.
  This plan pins its meaning for both datasets (§6).
- `bench launch_builder`: refuses the primary stress cell
  (`capacity_factor == 0.75`) from an incomplete plan, even with
  `--allow-incomplete`. Any smoke bench matrix must respect this (§6).
- `experiments/megatron_feedback/run_matrix.py`: `--data-mode mock`
  (NullTokenizer, no data) vs `real` (extra args from `--megatron-arg`:
  `--data-path`, `--split`, `--tokenizer-type`, `--tokenizer-model`).
  Only the paper profile requires real mode + `--data-fingerprint`;
  the smoke profile allows real mode too. So a GPU smoke training run
  is `--profile smoke --data-mode real` + those four args — no
  `run_matrix` redesign is needed, only an arg-filling shortcut (§6).
- Track A replay consumes router-score directories only; dataset
  selection does not touch it. No replay work in this plan.

### 1.3 The prototype (what this plan replaces)

Commit `2af3d75` added a scripts-level smoke harness: an authored
two-page corpus, a custom word-level encoder, a seeder writing
manifests directly into a separate smoke root with `--set`
overrides, and a runner calling pipeline stages with an injected
tokenizer. It proved the pipeline runs on CPU (12 docs, export
12 sequences / 1030 tokens, checks 8 passed / 0 failed / 1
skipped), but it is not a datamodule: selection is a script +
overrides, tokenization bypasses the production tokenizer loader,
and the corpus is not a committed dataset. **Phase 4 retired it:**
the harness files and the separate smoke root are deleted, and
the one-command CPU gate is now `moe-bench data smoke-run`
(§7); the prototype's test file was rewritten to the new runner.

## 2. Design principles

1. **Mirror = same contract, not duplicated code.** The smoke
   datamodule reuses `documents`, `splits`, `packing`, `pipeline`,
   `checks`, `paths`, and `export` unchanged. Only source
   acquisition and tokenizer construction are smoke-specific.
   Any plan that duplicates a downstream stage is rejected.
2. **Selection is a name, not a path.** The user selects `fineweb`
   or `smoke`; the tooling resolves groups, revisions, prefixes,
   and tokenizer dirs. Raw `--data-root` / `--set` / explicit
   prefixes remain as escape hatches, never the primary UX.
3. **Pairing is enforced.** A dataset implies its tokenizer
   (smoke data + smoke tokenizer, FineWeb + GPT-2). Mismatched pairs
   are possible only through explicit low-level flags, never through
   the `--dataset` selector.
4. **Smoke is a full build of a tiny dataset.** Never a truncated
   FineWeb export (`smoke_truncated` is a different thing), never
   mock data (mock data is the adapter-wiring path, not a dataset).
5. **Fail closed, same as FineWeb.** Pinned revisions, content
   hashes, immutable builds/exports, and the existing checks apply
   to smoke unchanged. A smoke build that fails a check fails the
   same way a FineWeb build would.
6. **No FineWeb behavior changes.** FineWeb stages, protocol, and
   defaults are untouched; smoke is additive (new config groups,
   new subpackage, new flags). Existing tests must stay green.

## 3. Layout

### 3.1 Committed source vs built artifacts (the key distinction)

- `smoke_data/pages/` — COMMITTED source. One file per page
  (Markdown, prose). This is the dir the user asked for. It holds
  source only: no builds, no exports, no manifests.
- `<data-root>/smoke/` — IGNORED build tree, in the exact FineWeb
  layout grammar (`source/`, `raw/`, `tokenizer/`, `builds/`).
  Same root as FineWeb (`./data` by default), different dataset
  name: `./data/fineweb_10bt` vs `./data/smoke`, side by side.
  (The prototype's separate smoke root is retired; one root
  with dataset-name selection is the mirror.)
- Why not build inside `smoke_data/`? The shared stages assume the
  `paths.py` grammar rooted at a dataset directory. Building inside
  the source dir would fork the pipeline — the opposite of mirroring.
  `smoke_data/` = source of truth; `<data-root>/smoke/` = derived,
  rebuildable, ignored.

### 3.2 Code: a dedicated subdir

```
src/moe_bench/data/smoke/
    __init__.py
    source.py      # pages -> parquet shard + source/acquisition manifests
    tokenizer.py   # vocab + tokenizer.json generation + tokenizer manifest
    registry.py    # dataset-name -> (data group, tokenizer group) mapping
                   # (or live in settings.py; decide at implementation: the
                   # registry must be importable by cli.py without Hydra)
src/moe_bench/config/data/smoke.yaml
src/moe_bench/config/tokenizer/smoke-wordlevel.yaml
smoke_data/pages/*.md
smoke_data/README.md
```

Rationale for `data/smoke/`: it sits inside the data package so it
reuses `paths`, `manifest`, `hashing`, `jsonlio` directly, but it is
isolated — no FineWeb module is edited to add smoke. The registry is
deliberately tiny (a name-to-groups map); it must not grow into a
second config system.

### 3.3 Documents, splits, and the launch constraint

- **Document rule (recommended): one page file contains several
  paragraphs; each paragraph is one document.** Provenance per
  document: page filename + paragraph index (parquet `id` =
  `<page>-<para>`, e.g. `routing-03`). Rationale: pages are the unit
  the user asked for; paragraphs are the unit the pipeline already
  handles (the prototype's 12-paragraph corpus becomes ~10–14 pages
  × ~4 paragraphs ≈ 40–56 documents). One file = one document was
  considered and rejected: with ~12 documents, the 98/1/1-style
  splits leave validation/test empty, and `bench launch-megatron`
  REQUIRES `--data-valid` and `--data-test` prefixes — a smoke bench
  run would be impossible, not just small.
- **Smoke split fractions: 0.80 / 0.90 (80 train / 10 validation /
  10 test), declared in `smoke.yaml`.** Smoke is a different dataset
  with its own protocol constants; using FineWeb's 98/1/1 on 40–56
  documents would still risk empty eval splits. Fractions are
  pinned in config, not tuned per run.
- **Checked invariant (not a hope):** the smoke build asserts every
  split is non-empty; if a hash draw ever empties one, seeding fails
  loudly and the fix is more pages, never silently adjusted
  fractions. With ~48 documents at 80/10/10, the chance of an empty
  eval split is ~0.6% per split; the assertion converts the residual
  risk into a loud, one-time failure.
- **Sequence length: 128** in `smoke.yaml` (matches the existing
  `smoke_model` sequence length in `protocol.yaml`). Smoke exports
  are therefore not token-comparable to paper exports (2048) — same
  caveat as the prototype, now declared in config instead of a
  script override.
- **Token budget: null** in `smoke.yaml`, same as FineWeb today.
  Consequence (by design, §6): smoke bench plans are INCOMPLETE and
  smoke bench matrices exclude the primary stress cell. Freezing a
  fake smoke budget just to unlock the stress cell is prohibited.
- **Salts: smoke-specific** (`moe-feedback-smoke-shard-v1`,
  `-split-v1`, `-order-v1`). The revision already separates digests,
  but distinct salts make build identity self-describing and remove
  any cross-dataset digest confusion.
- **Build group: default.** Smoke uses `build: default` (int32,
  large flush windows). The implementation test must prove small-data
  final flush works; only if it does not, add a smoke build group —
  never fork packing code for smoke.
- **`token_count` column: word count** per paragraph (planning
  metadata only, exactly as the prototype; authoritative counts
  always come from the tokenizer at tokenize time).

## 4. Config groups (the selection mechanism)

`config/data/smoke.yaml` — every strict settings key, filled:

```yaml
name: smoke
repo_id: local/smoke
dataset_config: smoke
source_prefix: smoke/
revision: <40-hex content hash of the pages tree>  # pinned, see §4.1
license: smoke-local
card_url: https://github.com/Luke23-45/expert-winner/blob/main/smoke_data/README.md
text_field: text
id_field: id
token_count_field: token_count
salts: {shard: moe-feedback-smoke-shard-v1, split: moe-feedback-smoke-split-v1,
        order: moe-feedback-smoke-order-v1}
split_fractions: {train_max: 0.80, validation_max: 0.90}
sequence_length: 128
token_budget: null
eod_appended: true
dedup: {policy: exact-normalized-text-before-split}
```

`config/tokenizer/smoke-wordlevel.yaml`:

```yaml
name: smoke-wordlevel
repo_id: local/smoke-wordlevel
revision: <40-hex content hash of tokenizer.json>  # pinned, see §4.1
files: [tokenizer.json, tokenizer_config.json, vocab.json]
```

### 4.1 Pinning without a Hub (the FineWeb pattern, adapted)

FineWeb pins a Hub commit; smoke pins content hashes. The rule is
identical in spirit: the config value is the pin, the builder
verifies, it never silently re-pins.

- `data seed-smoke` (new CLI leaf, §5) computes the pages-tree hash
  (SHA-256 over sorted page files, names + bytes) and the
  tokenizer.json hash.
- Default mode `--check`: fail closed unless the computed hashes
  equal the pinned `revision` values in the two yaml files. Pages
  changed without re-pinning → loud failure naming the new hashes.
- `--repin` mode: rewrite the two `revision:` lines in the yaml
  files, print the diff, and exit WITHOUT building. Repinning is a
  reviewed commit (pages + yaml change together), never a side
  effect of a build. This is the smoke equivalent of
  `resolve-source` recording a new commit.
- The tokenizer manifest's `revision` is the tokenizer.json hash;
  the source manifest's `revision` is the pages-tree hash. Both are
  content fingerprints, labeled `local/` in `repo_id`, and the
  `smoke_data/README.md` + this plan say so. They must never be
  cited as Hub commits.

## 5. The smoke datamodule in detail

### 5.1 `data/smoke/source.py` — pages to FineWeb-shaped inputs

Inputs: `smoke_data/pages/*.md` (sorted by filename; deterministic
order is part of the pin — the tree hash covers names + bytes).
Steps:

1. Read pages, split into paragraphs (blank-line separated, same
   rule as the prototype), drop empty blocks, assign ids
   `<page>-<para:02d>`.
2. Assert: no duplicate normalized texts (dedup policy would drop
   them downstream; for authored smoke pages, a duplicate is an
   authoring error and fails at seed time, not silently at build
   time), no empty documents, document count ≥ 40 (the split
   invariant budget, §3.3).
3. Write ONE parquet shard `<raw>/smoke/000_00000.parquet` with
   columns `id` / `text` / `token_count` (word count), reusing the
   exact pyarrow schema the documents stage reads.
4. Write `source/resolved_source.json` (`SourceManifest`: split
   `train`, card = `smoke_data/README.md` copy, `card_sha256` of
   that copy, `files` = the one shard with byte size + SHA-256),
   `raw/source_files.jsonl` + `raw/source_files_manifest.json`
   (entries `verified`, local == hub digest — same construction as
   the test fixture and the prototype).
5. Idempotency: refuse to overwrite an existing dataset tree unless
   `--force` (same rule as the prototype seeder); `--force` deletes
   the tree, never patches it (builds are immutable downstream).

What it does NOT do: no network, no Hub client, no shard selection
(`--shards`/`--all` are FineWeb concepts; smoke has one shard —
`data acquire` for smoke fails closed directing the user to
`data seed-smoke`; see §5.3).

### 5.2 `data/smoke/tokenizer.py` — two phases, one end state

**Phase 1 (interim, keeps momentum):** move the prototype's
word-level encoder into the module (regex stream: words +
single punctuation; ids 0=`<eod>`, 1=`<unk>`, words from 2 in
first-seen order). The CLI `tokenize` leaf still cannot use it
(it loads the pinned tokenizer), so Phase 1 stages run through a
documented injection call — exactly the prototype's mechanism, now
owned by the module instead of a script. The manifest deviation
(`library="transformers"` required by schema, version string naming
the substitute) persists in Phase 1 and is documented as interim.

**Phase 2 (end state, required for true mirroring):** generate a
real HuggingFace fast tokenizer:

- Artifact: `tokenizer.json` (WordLevel model with the smoke vocab
  + a pre-tokenizer reproducing the prototype's regex stream) plus
  `tokenizer_config.json` and `vocab.json`, written into
  `<dataset>/tokenizer/smoke-wordlevel/` by the smoke tokenizer
  builder (dev-time generation with the `tokenizers` library; the
  generated files are committed inputs to the build, not runtime
  dependencies — `transformers` is already a declared runtime
  dependency and is what loads them).
- Then the production path works unchanged: CLI `tokenize` loads
  via `AutoTokenizer.from_pretrained(..., local_files_only=True,
  use_fast=True)`, the manifest records `library="transformers"`
  TRUTHFULLY with the real transformers version, and the injection
  point is no longer used by smoke at all.
- **Arbitrating test (the invariant, not the API call):** the
  tokenizer.json token stream must equal the Phase 1 regex stream
  on every smoke document, id for id. If the pre-tokenizer cannot
  reproduce it exactly, Phase 2 does not ship and Phase 1 stays
  (documented), rather than shipping a subtly different tokenizer.
- Megatron side effect (the payoff): the same tokenizer directory
  is passed to Megatron as `--tokenizer-type HuggingFaceTokenizer
  --tokenizer-model <dir>`, so pipeline ids and training ids agree
  by construction. This is what "mirror for model training" means
  concretely, and it is impossible with the Phase 1 custom encoder.

### 5.3 CLI surface (one selector, explicit leaves)

Add `--dataset` to `_add_common_args` (so every data/export leaf
gets it) and to `bench plan`:

```
--dataset {fineweb, smoke}   (default: fineweb)
```

Resolution (new helper, e.g. `settings.load_dataset_settings(args)`):

1. Registry maps the name to config groups:
   `fineweb -> (data=fineweb_10bt, tokenizer=gpt2)`,
   `smoke -> (data=smoke, tokenizer=smoke-wordlevel)`.
2. Groups are applied as Hydra overrides FIRST, user `--set`
   overrides SECOND (later wins), so explicit pins still work and
   `--dataset` can never silently override a user's explicit `--set`.
3. Unknown names fail closed (Hydra already lists available groups
   — verified by probe).

Leaf behavior by dataset:

| leaf | fineweb (unchanged) | smoke |
|---|---|---|
| `resolve-source` | Hub resolution | Fail closed: "smoke has no Hub commit; use `data seed-smoke`" |
| `acquire` | Hub download + verify | Fail closed: same message |
| `acquire-tokenizer` | Hub download + hash | Fail closed: same message |
| `seed-smoke` (new) | Fail closed: "fineweb has no local seed; use resolve-source/acquire" | §5.1 + §5.2 builders; `--check` default, `--repin`, `--force` |
| `plan`, `build-documents`, `assign-splits`, `tokenize`, `build-order`, `pack`, `verify` | Unchanged | Unchanged code; settings resolve to smoke groups (Phase 2: `tokenize` via CLI with no injection) |
| `export megatron` / `export verify` | Unchanged | Unchanged; `--build-id` required when several builds exist (same rule) |

`bench plan --dataset smoke` resolves the dataset to
`data_manifest_sha256` = SHA-256 of that dataset's current
`build_identity.json` (the build's pinned identity: source +
tokenizer + rules). If no build exists, it fails closed naming the
missing build — it never invents a sha. (This also pins the
currently under-specified meaning of that field for fineweb: same
rule, same helper, documented in the plan output.)
`bench plan` still rejects `--set` — `--dataset` is a real flag,
not an override smuggled through, so that rule is respected.

Deliberately NOT added: `--dataset` on `bench build-command` /
`launch-megatron` in the first cut. Those take explicit prefixes,
and exports have no registry (free-form `--out-prefix`), so a
shortcut would need an export-location convention first. The
how-to documents the explicit smoke prefix paths; preflight
verifies them. If the shortcut is wanted later, it is a follow-up
that first fixes the export convention — not smuggled into this
plan. (Same reasoning as §6 for `run_matrix`: shortcut only where
the inputs are convention-addressable.)

## 6. Training-side wiring (benchmark + Megatron)

### 6.1 `moe-bench bench` with smoke

```
moe-bench data seed-smoke --dataset smoke
moe-bench data build-documents --dataset smoke
moe-bench data assign-splits --dataset smoke
moe-bench data tokenize --dataset smoke
moe-bench data build-order --dataset smoke --seed 17
moe-bench data pack --dataset smoke --seed 17
moe-bench data verify --dataset smoke --allow-incomplete   # budget null, by design
moe-bench export megatron --dataset smoke --split train --out-prefix ./data/exports/smoke_train
moe-bench export megatron --dataset smoke --split validation --out-prefix ./data/exports/smoke_valid
moe-bench export megatron --dataset smoke --split test --out-prefix ./data/exports/smoke_test
moe-bench bench plan --dataset smoke --out plan-smoke.json --seeds 17 \
    --capacities disabled,slack_125,nominal_100   # NOTE: no stress_075, see below
moe-bench bench preflight --plan plan-smoke.json --export-prefix ./data/exports/smoke_train \
    --export-prefix ./data/exports/smoke_valid --export-prefix ./data/exports/smoke_test \
    --allow-skipped
moe-bench bench build-command --plan plan-smoke.json --cell-id <cell> \
    --megatron-root <root> --nproc-per-node 1 \
    --data-train ./data/exports/smoke_train --data-valid ./data/exports/smoke_valid \
    --data-test ./data/exports/smoke_test --tokenizer-dir ./data/smoke/tokenizer/smoke-wordlevel
```

- Smoke bench matrices EXCLUDE the primary stress cell
  (`stress_075`): the plan is incomplete (budget null) and
  `launch_builder` refuses that cell from incomplete plans even
  with `--allow-incomplete`. This is a guardrail, not a gap to
  work around. The stress cell stays a full-data treatment.
- `bench launch-megatron` with smoke uses `--allow-incomplete`
  (its documented "dev smoke" allowance) for non-stress cells only.
- Preflight is mandatory before any launch (same as fineweb).

### 6.2 `run_matrix.py` with smoke (GPU smoke training)

Add an optional `--dataset {fineweb, smoke}` flag that ONLY
fills in real-mode arguments from convention + the bench outputs:

- smoke: `--train-data-path ./data/exports/smoke_train`
  (+ `--valid-data-path` / `--test-data-path`), no `--split`
  (per-split files ARE their splits; Megatron forbids `--split`
  with per-split paths),
  `--tokenizer-type HuggingFaceTokenizer`,
  `--tokenizer-model ./data/smoke/tokenizer/smoke-wordlevel`,
  `--data-fingerprint <sha of export manifests + tokenizer
  manifest>` (computed by the helper; required for paper, supplied
  for smoke too so the run manifest carries provenance).
- Explicit `--megatron-arg` values win on conflict (documented
  precedence: explicit > dataset default).
- `--profile smoke --data-mode real --dataset smoke` is the GPU
  smoke training command. `--profile paper --dataset smoke` is
  REFUSED (paper requires the full-data protocol; smoke data must
  never enter a paper-profile run manifest — enforced in
  `run_matrix.main` next to the existing paper guards).
- Model dims stay the smoke profile's (2 layers, hidden 128,
  seq 128 — consistent with `smoke.yaml`'s 128). Paper dims with
  the 850-word smoke vocab are not offered.

## 7. Testing plan (no new product behavior without a test)

- **Source builder:** pages → parquet schema/rows; ids
  `<page>-<para>`; tree hash stable under re-run; `--check`
  fails on a changed page; `--repin` updates exactly the two
  revision lines; duplicate/empty/short-corpus (< 40 docs) fails.
- **Tokenizer:** Phase 1: stream determinism + no `<unk>` on smoke
  docs. Phase 2: tokenizer.json stream == Phase 1 stream on every
  smoke document, id for id; `AutoTokenizer.from_pretrained`
  loads the smoke dir offline; manifest `library` truthful.
- **Registry/CLI:** `--dataset smoke` composes smoke settings
  (name, repo, fractions, seq len); `--dataset bogus` fails
  closed; `--set` after `--dataset` still wins; `bench plan`
  `--dataset smoke` records the build-identity sha and fails
  with no build; `resolve-source`/`acquire` under smoke fail
  closed with the seed-smoke pointer.
- **End-to-end (CPU, tmp dir, pages fixture):** full CLI chain
  from §6.1 through `export verify` + `data verify
  --allow-incomplete` + `bench build-command` for one smoke cell
  (review-only argv, no launch): asserts splits all non-empty,
  export hashes verify, preflight passes on smoke prefixes.
  Phase 2's version of this test uses the CLI `tokenize` leaf
  with NO injection — that is the test that proves mirroring.
- **Regression:** full existing suite stays green (446 + smoke
  tests at time of writing); fineweb paths untouched (existing
  data/bench/export tests cover them).
- **No GPU in tests.** GPU smoke training (Phase 5) is a manual,
  costed run, not a CI test.

## 8. Phases and gates (in order; each gate blocks the next)

**Phase 1 — Config + source + selector (CLI parity except tokenize).**
Config groups, registry, `--dataset` on data/export leaves,
`data seed-smoke` (`--check`/`--repin`/`--force`), pages migrated
from the prototype text and split into ~10–14 page files (~40–56
docs), source builder + manifests, `--dataset` on `bench plan`.
Tokenization still via the module-owned Phase 1 encoder (injected
call, documented interim).
Gate: §6.1 chain through `export verify` passes via CLI in a tmp
dir (tokenize excepted: it runs through the module encoder via the
stage API in Phase 1; CLI `tokenize` parity is the Phase 2 gate);
suite green; prototype scripts untouched and still passing.

**Phase 2 — Real tokenizer (true mirroring).**
`tokenizer.json` generation, production-loader path, manifest
truthful, injection retired for smoke, Megatron-loadable tokenizer
dir. Gate: CLI `tokenize` with no injection; stream-equality test
green; `AutoTokenizer` loads the dir offline.

Phase 2 as built (2026-11-04): the canonical tokenizer files
(`tokenizer.json`, `tokenizer_config.json`, `vocab.json`) are
COMMITTED under `smoke_data/tokenizer/` and generated by repin
(needs the `tokenizers` library, a dev-time tool); seeding copies
them and verifies them, so seeding needs no `tokenizers` install.
The pre-tokenizer is `Sequence([WhitespaceSplit,
Split(punctuation, isolated)])`, proven equal to the Phase 1
reference stream id for id on all 48 documents. Tokenizer pin is
now the tokenizer.json hash (Phase 1's vocab-hash pin superseded).
The Phase 1 reference encoder stays in the module as the test
oracle; it is no longer used by any build path.

**Phase 3 — Benchmark + training selection.**
`bench plan --dataset` sha binding, `run_matrix --dataset`
arg-filling + fingerprint, paper-profile refusal for smoke,
how-to docs, smoke bench matrix (no stress cell) through
`build-command` review + preflight.
Gate: reviewable smoke-cell argv shows smoke prefixes +
tokenizer dir; preflight passes; no paper-profile smoke run
possible.

Phase 3 as built (2026-11-04): `bench plan --dataset` sha binding
had already landed in Phase 1; bench launch already passed the
tokenizer correctly (verified, no change). The code change is
`run_matrix --dataset` filling + fingerprint + refusals (see
`docs/guides/smoke-bench-howto.md`). The gate additionally found and
fixed a real pre-existing product bug: `LaunchConfig.validate`
required a file AT the bare export prefix, which the exporter
never writes, so bench launch could never use a real export
prefix — it now requires `<prefix>.bin`/`<prefix>.idx` beside the
prefix, and the builder fixture now mirrors the real export
layout.

**Phase 4 — Migration (retire the prototype).**
Delete the prototype harness and its separate smoke root,
rewrite `docs/guides/smoke-cpu-run.md` to the new UX, rewrite
`tests/test_smoke_cpu_pipeline.py` to the new module imports,
update `MEMORY.md`. Gate: no references to the old scripts
anywhere; suite green; the one-command smoke run is documented
against the new UX.

Phase 4 as built (2026-11-04): the prototype harness and its
separate root are deleted, the ignore entry is gone, and the
one-command CPU gate is `moe-bench data smoke-run` — a data leaf
that seeds (always rebuilds from scratch), builds, tokenizes with
the production loader, orders, packs, verifies, and exports, then
prints the bench plan / preflight / training commands instead of
running them. The old test file now tests that runner (fixture
corpus + committed corpus, rebuild idempotency, fineweb refusal).
`docs/guides/smoke-cpu-run.md` is rewritten to this UX; bench and
training steps live in `docs/guides/smoke-bench-howto.md`, which
`smoke-run` points to.

**Phase 5 — Optional GPU smoke training (costed, separate approval).**
Colab: `--profile smoke --data-mode real --dataset smoke`, a few
steps, 1 GPU. Purpose: prove the smoke prefix + tokenizer dir
actually train under Megatron (vocab padding, dataloader split
handling) — the one thing CPU cannot prove. Costed separately
before launch; NOT required for the datamodule to be considered
done. If it fails on Megatron-side vocab handling, the fix is in
the smoke tokenizer/config, never in Megatron or the adapter.

## 9. File inventory

New: `src/moe_bench/data/smoke/{__init__,source,tokenizer,registry}.py`,
`src/moe_bench/config/data/smoke.yaml`,
`src/moe_bench/config/tokenizer/smoke-wordlevel.yaml`,
`smoke_data/pages/*.md`, `smoke_data/README.md`,
`docs/research_history/superseded_plans/smoke_datamodule_plan.md` (this archived file),
`tests/data/test_smoke_datamodule.py` (+ CLI tests in
`tests/cli/test_cli.py` style).
Modified: `src/moe_bench/cli.py` (`--dataset`, `seed-smoke`,
`bench plan --dataset`, dataset-aware dispatch),
`src/moe_bench/settings.py` ONLY if the registry needs a helper
(prefer a standalone helper to keep settings untouched),
`experiments/megatron_feedback/run_matrix.py` (`--dataset`,
paper refusal), `docs/guides/smoke-cpu-run.md` (Phase 4 rewrite),
`tests/test_smoke_cpu_pipeline.py` (Phase 4 rewrite),
`.gitignore` ONLY if a new ignored path appears (none expected:
builds live under already-ignored `/data/`).
Untouched: all FineWeb stages, `replay/`, `bench/protocol.py`
dataclass, `export/`, `packing.py`, `checks.py`, `paths.py`,
`main.yaml` defaults (fineweb stays the default dataset).

## 10. Risks and mitigations

| risk | mitigation |
|---|---|
| WordLevel pre-tokenizer cannot reproduce the regex stream exactly | Stream-equality test arbitrates; Phase 2 does not ship on a near-match; Phase 1 stays documented interim |
| An eval split hashes empty despite 80/10/10 | Doc-count floor (≥40) + build-time non-empty assertion; fix is more pages, never silent fraction tuning |
| Pages edited without re-pinning (stale revision) | `seed-smoke --check` fails closed; CI/CI-style check runs it; repin is an explicit reviewed commit |
| `--dataset` + `--set` precedence confusion | Documented order (dataset groups first, `--set` last); a test pins it |
| Smoke prefix/tokenizer accidentally used in a paper run | `run_matrix` refuses paper+smoke; bench plan records dataset-derived sha; docs state the boundary |
| Megatron vocab padding / split handling for a 390-word vocab | Deferred to costed Phase 5 GPU run; never assumed on CPU; failure fixes smoke config, not Megatron |
| Scope creep into a second config system | Registry is a 2-entry name map only; all real config stays in Hydra groups |

## 11. Non-goals

- No Lightning module (no training code lives in this repo).
- No changes to FineWeb data, salts, fractions, or defaults.
- No replay changes (scores-only, dataset-independent).
- No `bench/protocol.py` dataclass changes (dataset binding rides
  the existing `data_manifest_sha256` field).
- No export-location convention in this plan (bench launch keeps
  explicit prefixes; a `--dataset` shortcut there is a follow-up
  requiring that convention first).
- No new runtime dependencies (`tokenizers` is dev-time generation
  only; `transformers` is already declared).

## 12. Decisions needed from the user (before Phase 1)

1. **Document rule:** paragraphs-per-page (≈40–56 docs) as
   recommended, or one file = one document (simpler provenance,
   but then smoke bench launch is impossible without a different
   split/launch workaround)?
2. **Tokenizer end state:** Phase 2 WordLevel `tokenizer.json`
   as recommended (true Megatron parity), or keep the custom
   word-level encoder permanently (simpler, but smoke never trains
   under Megatron and the manifest deviation stays)?
3. **Dataset internal name:** `smoke` as recommended (prototype's
   `smoke-2page` retired)?
4. **Split fractions:** 80/10/10 as recommended?
5. **Prototype retirement at Phase 4:** delete the scripts harness
   as recommended, or keep it as a fallback?
6. **Phase 5 GPU run:** approve in principle (costed separately
   before launch), or defer indefinitely (datamodule still done
   after Phase 4)?
