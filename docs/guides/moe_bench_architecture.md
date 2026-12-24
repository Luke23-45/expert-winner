# moe-bench architecture

`moe_bench` is the clean-room implementation of the real-workload benchmark
defined in [the real-workload protocol](../implementation_plan/real_workload_benchmark_protocol.md)
(section 13), the [dataset protocol](../implementation_plan/dataset_snapshot_and_subset_protocol.md),
and the [comparison design](../implementation_plan/experiment_comparison_design.md).
The historical synthetic simulator is archived under `dev_src/` and is never
imported from here. Everything in this tree is fail-closed: a violated
protocol invariant stops the build/run instead of producing an artifact.

## Module map

```
src/moe_bench/
├── settings.py            # typed, fail-closed config (Hydra tree in config/)
├── cli.py                 # moe-bench: data | replay | export | bench
├── data/                  # PHASE 1 — the pinned FineWeb dataset protocol
│   ├── hashing.py         #   protocol digest formulas (shard/split/order), verbatim
│   ├── manifest.py        #   typed manifests; null placeholders can never be written
│   ├── source.py          #   Gate 0: resolve + record the dataset commit & listing
│   ├── acquire.py         #   verified snapshot acquisition (sizes + LFS digests)
│   ├── documents.py       #   stable IDs, canonical text, exact-duplicate removal
│   ├── splits.py          #   salted 98/1/1 document-hash split + audits
│   ├── ordering.py        #   per-seed document order
│   ├── tokenizer.py       #   pinned tokenizer acquisition + loading (GPT-2 v1)
│   ├── packing.py         #   tokenize-once stream + per-seed (L+1) packed rows
│   ├── pipeline.py        #   build identity, stage gates, immutable builds
│   └── checks.py          #   protocol §7 acceptance checks (`data verify`)
├── replay/                # PHASE 2 — Track A: formal-mechanism replay
│   ├── scores.py          #   saved score blocks + provenance manifest
│   ├── dynamics.py        #   exact gauge primitives (theorem transcription)
│   ├── replay.py          #   paired F-R / F-A runner + per-layer telemetry
│   └── analysis.py        #   primary mechanism estimand, strata, no-drop control
├── export/                # PHASE 3 — Track B data path
│   ├── indexed_format.py  #   Megatron MMap .idx/.bin format (strict reader/writer)
│   └── megatron.py        #   per-split export bound to build hashes
├── bench/                 # PHASE 4/5 — the experiment harness
│   ├── protocol.py        #   9-arm × 4-capacity × N-seed design; deterministic plan
│   ├── telemetry.py       #   per-rank routing telemetry schema (mass-balance invariants)
│   ├── launcher.py        #   argv-only subprocess, immutable run dirs, lifecycle
│   ├── preflight.py       #   gates: torch/CUDA/Megatron pin/exports/plan readiness
│   ├── analysis.py        #   paired-seed effects, run inventory, Holm, report
│   ├── launch_builder.py  #   cell → torchrun argv + adapter env (strict extra-arg allowlist: --lr, --micro-batch-size, --global-batch-size, --log-throughput; all else refused)
│   └── adapters/          #   one adapter per pinned Megatron revision
│       ├── megatron_62c063f2.py   # version-guarded requested/admitted hook
│       ├── patch.py               # the single recorded compatibility patch
│       ├── source_audit.py        # Gate-1 structural assertions
│       └── sitecustomize/         # torchrun worker bootstrap
└── tests/ (mirrored under tests/) — offline, deterministic
```

## CLI surface

| Command | Phase | Purpose |
|---|---|---|
| `moe-bench data resolve-source / plan / acquire / acquire-tokenizer / build-documents / assign-splits / tokenize / build-order / pack / verify` | data | Gate 0 + the frozen FineWeb build |
| `moe-bench replay run / analyze` | Track A | formal gauge replay over saved router scores |
| `moe-bench export megatron / verify` | Track B data | frozen splits → Megatron MMap prefixes |
| `moe-bench bench plan / preflight / build-command / launch-megatron / launch / analyze` | Track B | experiment harness |

Exit codes: 0 success, 1 protocol/verification failure, 2 usage error.

## Gate mapping (protocol §7)

| Gate | Where it lives |
|---|---|
| Gate 0 — freeze source identity | `data source.py` + the dataset-protocol manifests |
| Gate 1 — source & telemetry audit | `adapters/source_audit.py` + `adapters/patch.py` + the adapter's import-time guards (training box) |
| Gate 2 — wiring smoke | `bench launch-megatron --allow-incomplete` on the negative-control cell (never the primary stress cell) |
| Gate 3 — real-data baseline pilot | token budget stays null in the plan until this pilot freezes it |
| Gate 4 — real-router prevalence/replay | Track A (`replay/`) on scores captured from a real checkpoint |
| Gate 5 — paired training benchmark | `bench plan → launch-megatron → analyze` |
| Gate 6 — replication | new protocol version, same measurement definitions |

## Verification checklist for the training box (Gate 1)

1. `git -C <megatron-root> rev-parse HEAD` equals `62c063f2b731b57b1c2031b2b4f4c6a769271ccb`
   and only the recorded patch (`bench/adapters/patches/`) is applied —
   enforced by `adapters/patch.py verify_checkout`.
2. `adapters/source_audit.py audit` anchors pass on the pinned tree.
3. Load an exported prefix with the pinned Megatron's own `MMapIndexedDataset`
   and compare against `export.indexed_format.read_index` (byte-layout
   confirmation; the transcription is from upstream source and the pinned
   checkout is the authority).
4. Confirm the flag spellings in `bench/launch_builder.py` (they are
   deliberately concentrated in constants at the top of that module).
5. No-drop smoke: M2 and M3 on the `disabled` capacity must produce
   identical telemetry — the schema enforces the identity at write time.

## Claim boundaries

* The saturation-freeze theorem lives in `docs/central_claim/theorem.md`; it
  is a proved mechanism statement, not a quality claim.
* Track A is a mechanistic validation on real score geometry — never a
  language-model quality result.
* Track B measures the Megatron signed-bias signal ablation — not the exact
  formal gauge update.
* Nothing in this package combines quality, load, and cost into one score.
