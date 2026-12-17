# Expert Winner: capacity-constrained MoE routing

This repository studies how capacity admission affects feedback control in sparse Mixture-of-Experts (MoE) routing. The current established result is the conditional saturation-freeze mechanism stated in [docs/central_claim/theorem.md](docs/central_claim/theorem.md), with canonical model definitions in [docs/formal_definitions/formal.md](docs/formal_definitions/formal.md).

## Research status

- The theorem is exact under its stated uniform-capacity, uniform-target, global-saturation, canonical-clipping, and pressure-dynamics assumptions.
- The synthetic corroboration is a deterministic CPU simulator study. Its tracked artifacts and provenance are in [the archived evidence bundle](docs/central_claim/evidence/20261018T132657Z.zip).
- This evidence does not establish language-model quality gains, behavior on real router traces, universal superiority of requested feedback, deployment telemetry limits, or a separation from adaptive-testing theory.
- The real-workload study is planned in [docs/implementation_plan/real_workload_benchmark_protocol.md](docs/implementation_plan/real_workload_benchmark_protocol.md); the existence of this protocol does not mean the study has run.

## Repository layout

- [src/moe_bench/](docs/guides/moe_bench_architecture.md) — the clean-room real-workload benchmark (data pipeline, Track A formal replay, Megatron export, Track B experiment harness). See [the architecture map](docs/guides/moe_bench_architecture.md) for the module-by-module tour, the CLI surface, the gate mapping, and the training-box verification checklist. Console script: `moe-bench`.
- [dev_src/](dev_src/) — the archived synthetic simulator (`moe_control`) and its configs; historical evidence only, never imported by the bench.
- [docs/](docs/) — the central claim, formal definitions, implementation plans (real-workload protocol, comparison design, dataset protocol, baseline selection), and [research history](docs/research_history/README.md) (v1–v3 reports, literature reviews, feedback, superseded drafts).
- `experiments/` — the archived exploratory Megatron launcher and the pre-data central-claim audit suite.
- `tests/` — the bench test suite (offline, deterministic; mirrors the package layout).

## The moe-bench pipeline in one line

`moe-bench data resolve-source → acquire → acquire-tokenizer → build-documents → assign-splits → tokenize → build-order → pack → export megatron` freezes the corpus; `moe-bench replay run → analyze` validates the mechanism on real router scores; `moe-bench bench plan → preflight → launch-megatron → analyze` runs the paired nine-arm comparison. Every stage is fail-closed and writes hash-bound manifests; verification of the whole build is `moe-bench data verify`.

## Document map

- [docs/central_claim/README.md](docs/central_claim/README.md): current result, evidence, and claim boundaries.
- [docs/central_claim/theorem.md](docs/central_claim/theorem.md): statement, assumptions, proof, and synthetic corroboration.
- [docs/formal_definitions/formal.md](docs/formal_definitions/formal.md): canonical mathematical model and definitions.
- [docs/implementation_plan/real_workload_benchmark_protocol.md](docs/implementation_plan/real_workload_benchmark_protocol.md): planned real-router and training benchmark design.
- [docs/implementation_plan/experiment_comparison_design.md](docs/implementation_plan/experiment_comparison_design.md): dedicated arm lineup, comparison factors, tuning parameters, outcomes, power plan, and training gates.
- [docs/implementation_plan/final_comparison_lineup.md](docs/implementation_plan/final_comparison_lineup.md): current nine-arm candidate comparison lineup and run-count rule.
- [docs/implementation_plan/baseline_method_selection.md](docs/implementation_plan/baseline_method_selection.md): literature-reviewed controller and load-balancing comparison lineup.
- [docs/implementation_plan/dataset_snapshot_and_subset_protocol.md](docs/implementation_plan/dataset_snapshot_and_subset_protocol.md): recommended FineWeb source, reproducible subset construction, and paired token-order rules.
- [docs/guides/moe_bench_architecture.md](docs/guides/moe_bench_architecture.md): the clean-room implementation map (this repository's bench).
- [docs/research_history/README.md](docs/research_history/README.md): archived experiment versions, literature reviews, feedback, and superseded drafts.
