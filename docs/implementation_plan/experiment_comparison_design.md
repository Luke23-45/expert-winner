# Confirmatory experiment and comparison design

**Status:** design specification; no new training run, method implementation, power calculation, or real-data result is claimed here.
**Protocol owner:** the real-workload benchmark protocol is the scientific parent; this file makes its comparison and parameter plan operational.
**Reviewed:** 2026-10-19.
**Scope:** clean-room real-workload benchmark, not the historical synthetic experiments or the exploratory Megatron launcher.

This is the dedicated reference for deciding which methods are compared, what is held fixed, what is tuned, what outcomes answer which research question, and what must pass before treatment training. It is linked from the [parent real-workload protocol](real_workload_benchmark_protocol.md), which remains authoritative for data provenance, track definitions, and system setup. The [dataset protocol](dataset_snapshot_and_subset_protocol.md) defines the data snapshot. The older [comparison lineup](final_comparison_lineup.md) and [method selection](baseline_method_selection.md) must be read with the update in Section 3: the newly reviewed EQB/LEI paper changes the prior seven-arm count.

## 1. Research question and what the benchmark can establish

The experiment asks whether, in the pinned capacity-constrained Top-\(K\) router, changing the count signal supplied to an otherwise identical feedback law from pre-drop requests \(R\) to post-drop admissions \(A\) changes (i) routing/load behavior, (ii) language-model quality at equal training tokens, and (iii) runtime cost. It then compares that signal intervention with published balancing methods under a common model, workload, capacity policy, and evaluation budget where the published method permits a faithful implementation.

The exact saturation-freeze theorem remains a mathematical claim under its assumptions. Track A tests the formal dynamics on real router scores; Track B measures the effect of the Megatron signed-bias implementation. A real-data run cannot establish universal superiority, common deployment telemetry limits, or theoretical novelty over adaptive-testing results. The benchmark must report the observation mechanism, controller dynamics, model quality, balance, and cost as separate findings.

## 2. Experimental tracks and sequence

### Track A: formal replay on real router scores

Take fixed logits/scores and token batches from the frozen checkpoint and data snapshot. Replay deterministic Top-$K$, the selected drop rule, $(R,A,C,J)$, and the formal pressure update exactly. Use this track to measure the theorem-condition prevalence and signal/dynamics behavior without changing model weights. It is a mechanistic validation, not a language-model quality comparison.

Required strata are defined from pre-update telemetry: no drops; partial clipping; and every expert saturated in the declared balancing group. For each stratum, report the number of eligible router-layer/update observations and token assignments. Do not infer “global saturation” from one saturated expert or from a capacity factor label.

### Track B: matched real-data Megatron training

Train the same model and token stream under the method arms below. The primary requested/admitted pair changes only the source of the count vector entering the same signed-bias update. This is a Megatron implementation study; the bias law is not the exact linear gauge controller unless the source and state update are made identical and audited.

Run Track A's map-level and no-drop checks first. Run the Track B smoke profile only to validate wiring. After method implementations and the protocol pass their gates, execute the development/tuning block, freeze every method configuration, perform the power calculation, and then run the untouched confirmatory block.

## 3. Comparison arms: revised lineup

The previous seven-arm list omitted [Exact Quantile Balancing and Load-Error Injection](https://arxiv.org/abs/2609.28053), posted 2026-09-23. The paper introduces exact global-batch quantiles and an auxiliary gradient method for local load errors. Because these are direct, recent MoE load-balancing comparators, the benchmark cannot describe the prior list as current without auditing them. The primary candidate matrix is therefore **nine scientific arms**, subject to the compatibility gates below.

| ID | Arm | Comparison role | Required implementation |
|---|---|---|---|
| M0 | No balancing | Uncontrolled reference | No balancing loss and no controller bias update |
| M1 | Switch/ST-MoE auxiliary load-balancing loss | Established gradient-based baseline | Pinned framework's standard loss path; record coefficient and exact load/probability definitions |
| M2 | Admitted-count signed bias | Matched causal control | Existing signed count-error update supplied with post-drop \(A\) |
| M3 | Requested-count signed bias | Proposed signal treatment | Same update, timing, initialization, target, and rate as M2; input is pre-drop \(R\) |
| M4 | Kimi K3 Quantile Balancing (QB) | Score-margin bias controller | Published score-margin quantile rule; use exact quantiles for this small expert count and record tie/rounding conventions |
| M5 | Exact Quantile Balancing (EQB) | Distributed-exact QB implementation | Published two-pass BF16 radix selection when the router precision and implementation permit it; otherwise implement exact quantile with a stated reference algorithm and separately report it is not the published distributed kernel |
| M6 | ID Balancing | Stateful count-error controller | Published integral and gated derivative equations, normalization, re-centering, and gains |
| M7 | φ-Balancing | Population-load objective | Published EMA and mirror-map objective, including its selected φ and objective coefficient |
| M8 | Load-Error Injection (LEI) | Direct score-gradient load correction | Published hard-load residual injection and its bounded/normalized variant as specified by the source; preserve its gradient path |

EQB is methodologically close to Kimi QB: the paper contrasts exact global-batch quantiles with rank-averaged or histogram approximations. Keep QB and EQB as separate arms only if each is implemented according to its stated algorithm and the distinction is observable in the benchmark. The no-extra-arm exclusion applies to the native Megatron admitted-bias run: retain it as an implementation-parity and overhead reference, not a tenth scientific method.

The requested-count arm uses an established sign-bias update family (Loss-Free-style); the contribution under test is the request-versus-admission signal under capacity clipping, not the signed-bias algorithm itself. For the same reason, the matched admitted arm is essential and is not replaceable by an unrelated algorithm baseline.

### Method-admission gates (must pass before the confirmatory run plan)

1. Pin the exact paper version, equations, source code if available, and implementation revision for every method. Record whether a method is peer-reviewed or a preprint; ID Balancing and EQB/LEI are preprints in the sources reviewed for this plan.
2. For each method, make a one-page equation-to-code audit, deterministic hand-calculated fixture, and unit-level parity check against an independently written reference calculation. These checks are implementation gates, not claims of method validation.
3. Define every method's observation point under dropping. Preserve the method's published input (for example, hard pre-drop assignment counts, probability EMA, or score margins); do not silently feed admitted counts into a method whose paper defines pre-drop load, or vice versa. Record any adaptation explicitly.
4. Keep the common model, data, Top-\(K\), expert count, capacity transform, optimizer, token budget, and evaluation fixed. Keep a common router score function only when the method's published equations remain valid under it. If a method requires a different score parameterization, first test a shared compatible implementation. If impossible, run it only in a separately labeled method-native comparison block and do not pool it into the same-architecture causal table.
5. The current Megatron profile pins sigmoid scoring because of the admitted-bias implementation. φ-Balancing and any other method must pass a derivation/source compatibility review for this score function. EQB requires its score-margin precision/ordering assumptions to be checked; do not claim exact BF16 EQB if the experiment instead uses a different score type or computes an approximate quantile.
6. LEI's paper targets a load objective through score gradients, while the central signal comparison changes a feedback count. Keep it as a distinct algorithm family and report whether the capacity/drop transform changes the paper-defined hard load used by its update. Do not relabel its result as an R-vs-A test.
7. If any method fails a gate, report the specific failure and keep it out of the confirmatory matrix until resolved. Do not substitute a convenient approximation under the published method's name. The final scientific-arm count is the number that passes the gates, and this document plus the generated plan must be revised before outcomes are inspected.

## 4. Factors and fixed conditions

### Confirmatory factors

| Factor | Planned levels | Purpose |
|---|---|---|
| Method | M0–M8, after admission gates | Signal-source intervention and method comparison |
| Capacity | Drop disabled; 1.25; 1.0; 0.75 | Negative control, two ordinary/slack operating points, and scarcity stress |
| Independent seed | Determined by the preregistered power analysis | Independent paired training blocks |

The full candidate matrix is **4 capacity conditions × 9 arms × $N$ confirmatory seeds = $36N$ runs**, plus development/tuning and native parity/overhead runs. $N$ is not fixed to five: determine it from a paired-variance pilot and a declared minimum effect threshold before opening the confirmatory outcomes. The old 140-run estimate (4 × 7 × 5) is superseded and is not a valid compute plan for this candidate matrix.

The primary efficacy condition is capacity factor 0.75, but only if telemetry verifies realized aggregate shortage and the required saturation stratum. If the framework's capacity rounding, per-group batch size, or drop implementation does not produce the intended condition, adjust the configured factor before preregistration and freeze the realized integer $C_e$ definition. The other capacity settings test effect modification, not four interchangeable replications.

### Hold fixed within each paired seed

- Starting model checkpoint and hash; data and tokenizer manifest; exact token sequence, packing, and batch order; optimizer, schedule, precision, gradient clipping, global batch, number of tokens seen, validation examples, and checkpoint/evaluation token positions.
- Model architecture and expert count; Top-\(K\); balancing group; router score function where compatible; token-drop policy, capacity rounding, padding behavior, dispatcher, expert parallelism, and router selection/mixture-weight semantics.
- Bias initialization and update timing for M2/M3; run environment, GPU allocation, warmup, logging, checkpoint policy, and profiler boundaries.

Training trajectories may diverge after routing differs. Do not force RNG streams or optimizer state to be identical after that divergence; pair by the same initialization and data order, and record stochastic states. Treat the independent training run/seed as the unit for uncertainty; steps, tokens, experts, layers, and validation batches are repeated measures, not independent replicates.

Do not factorially vary model scale, expert count, Top-\(K\), dataset, router score, topology, and controller in this first confirmatory matrix. Once the result is stable, use a separately preregistered replication to vary one axis at a time (first a larger expert pool/topology; then a second dataset or workload). This keeps the primary contrast interpretable while allowing a later scale study.

## 5. Parameters: what is fixed, tuned, and reported

### Shared system/model parameters

Use the parent protocol's initial controlled model (8 routed experts, Top-2, 12 MoE layers, hidden size 768, sequence length 2048) and pinned Megatron commit as the starting proposal, subject to the implementation and GPU preflight. Freeze actual parameter count, active parameters/token, router precision, batch sizes, accumulation schedule, tokens/step, data split, tokenizer, optimizer/schedule, training-token budget, validation schedule, process groups, and GPU/software stack in the signed protocol manifest before treatment runs. The data subset/token budget and hardware-specific budget remain to be chosen from the linked data protocol and pilot; the plan does not invent those values.

Record capacity factor **and realized integer capacity per expert/group/step**. Report $R_e$, $A_e$, $J_e=R_e-A_e$, $C_e$, and actual saturation flags. Capacity factor alone does not establish the theorem's strict-shortage or all-experts-saturated condition.

### Method-specific parameters

| Method | Parameters to freeze | Selection rule |
|---|---|---|
| M2/M3 matched sign bias | Shared step size/rate, update cadence, bias init, target, global aggregation, clipping/re-centering if any | Same rate and selection rule for both arms; tune jointly on the development block, then copy the selected rate to both |
| M1 Switch/ST-MoE | Auxiliary loss coefficient and exact loss formulation | Tune on development runs under equal method-specific compute allowance; keep fixed across capacity levels unless the original method requires capacity-dependent scaling, in which case predeclare the rule |
| M4 QB | Exact margin convention, target quantile/index, update aggregation, any temporal smoothing/EMA | Follow source equations; tune only parameters the source exposes; exact quantile at E=8 unless parity demands otherwise |
| M5 EQB | Router-score storage precision, order-preserving encoding, radix/tie convention, collective group, two-pass histogram implementation | No controller gain; verify exact selected order statistic against a CPU/reference sort over varied partitionings |
| M6 ID | Integral and derivative gains, normalized load-error definition, derivative gate, filtering, bias centering/re-centering | Source-faithful implementation; choose gains from a predeclared grid under same development compute allowance as other tuned controllers |
| M7 φ-Balancing | φ choice, EMA decay, mirror-map update, loss coefficient, target | Use the paper's recommended/default variant first; only tune the parameters designated tunable by the paper within the equal allowance |
| M8 LEI | Residual definition, injection coefficient, normalization/bound, score-gradient location | Source-faithful equations; tune declared coefficient(s) on development runs; report unnormalized only if paper treats it as an ablation, never choose based on test outcomes |

Do not publish an arbitrary numeric hyperparameter grid before reading each source equation and checking units against this model. First derive valid ranges and a common tuning budget. Then freeze a deterministic search space in the versioned protocol, with the same number of trials or an equal accelerator-hour limit per method. The primary M2/M3 tuning must be paired and symmetric: no arm gets a larger search because it is the proposed method. Report all tried settings, selection metric, and chosen setting.

## 6. Outcomes and estimands

Report four outcome families separately; never combine load, quality, and speed into one unvalidated weighted score.

### Primary signal-mechanism estimand

On Track A's fixed real-score replay at capacity 0.75, compare the formal requested-feedback and formal admitted-feedback controller variants (F-R vs F-A) on run-level mean request-allocation deviation over **all preregistered replay steps**. Define per-step deviation as total-variation distance from the frozen target, $\tfrac12\|R/(KT)-\mu\|_1$, with the exact denominator based on actual valid tokens and assignments. The same exogenous score batches are replayed for both variants; only the formal controller's count input differs. Report the theorem-condition stratum (all experts satisfy $R_e\ge C_e$) separately with its observed coverage. Do not make the Track B primary contrast conditional on saturation achieved after treatment assignment, because the controller can itself change saturation incidence. Statistical uncertainty must be clustered over independent score-trace sources (checkpoint/data-stream blocks); steps inside a trace are repeated measures. If only one source checkpoint/trace is available, label Track A estimates descriptive rather than inferential.

This is a mechanism estimand, not a theorem-guaranteed improvement in language-model quality. Under persistent global saturation, aggregate overflow is fixed by capacity shortage; report the per-expert overflow allocation and total separately.

### Primary quality estimand

At the fixed, preregistered seen-token budget and capacity 0.75, estimate the paired difference in held-out validation next-token NLL for M3 versus M2. Lower NLL is better. Use the same validation token set and exact checkpoint token position in every paired run. Report absolute effect, paired confidence interval, individual seed differences, and all completed/failed pairs. This contrast tests a training outcome; it is not implied by the theorem.

### Secondary method and system outcomes

- Method comparisons M3 against M1/M4/M5/M6/M7/M8, separately at each capacity; state which published method passed a faithful implementation gate.
- Request and admitted TV/CV/max-to-mean/MaxVio; overflow amount and per-expert distribution; drop fraction; saturation prevalence/duration; router entropy; route-map disagreement; bias/pressure dynamics; loss and stability.
- Held-out evaluation tasks only if the dataset/evaluation protocol, versions, aggregation, and decontamination checks are frozen before tuning. NLL is mandatory; downstream suite is a preregistered secondary outcome.
- Tokens/sec, optimizer-step wall time, router/count/update time, memory, accelerator-hours, collectives/bytes, and instrumentation overhead. Compare native admitted, instrumented admitted, and instrumented requested code paths on identical fixed batches and hardware settings.

### Multiplicity and uncertainty

The Track A mechanism contrast and Track B quality contrast are separate primary outcomes and claims. Freeze their effect thresholds and analysis before data collection, and use simultaneous intervals or a declared family-wise procedure across the two primary tests. The six algorithmic comparisons are secondary. If confirmatory $p$-values are reported for those six comparisons, use a declared family-wise procedure (Holm is the default proposal); otherwise label their intervals descriptive and avoid significance claims. Report effect sizes and intervals, not only thresholded tests. Cluster uncertainty by independent seed/run; never treat steps or tokens as independent sample size.

## 7. Pilot, tuning, power, and confirmatory separation

1. **Engineering smoke:** mock data, one seed, short duration; validates launch, telemetry, no-drop identity, and method wiring only. It contributes no scientific evidence.
2. **Baseline throughput pilot:** measure steady-state tokens/sec, memory, validation cadence, and storage on the real data/model/hardware. This sets a feasible token budget; it does not estimate treatment-effect variance by itself.
3. **Method-development block:** use designated development seeds and the fixed token budget (or a justified reduced budget if its limits are stated) to validate each admitted implementation, expose numerical instability, and select controller settings. Keep all development outcomes labeled; do not include these seeds in confirmatory estimates.
4. **Paired variance/power pilot:** run the primary Track B M2/M3 training pair on development seeds under the primary capacity condition and planned token budget. Estimate paired run-level variance for the NLL contrast. Declare the minimum practically important NLL effect on scientific grounds before reviewing pilot effect estimates; then declare type-I error, target power, interval/test method, and compute ceiling. Calculate the confirmatory training-seed count $N$ using a conservative variance estimate and sensitivity analysis, then freeze it before confirmatory outcomes. Set the number of independent Track A score-trace blocks separately from a predeclared precision target; if there is only one trace source, report Track A descriptively. If the resource ceiling cannot support the planned Track B $N$, label the study exploratory and report its achievable precision; do not call an underpowered null a no-effect result.
5. **Confirmatory block:** new, untouched seeds; frozen code, source revisions, method settings, data, token budget, and analysis plan. Generate and review the full immutable run plan before launch. No tuning, exclusions, or changes based on confirmatory outcomes.
6. **Replication:** after primary analysis, replicate the primary M3/M2 contrast with new seeds on the declared second scale/topology or second workload. Change one factor at a time and version this as a separate protocol.

**Seed freeze (Step 2, D8 pairing).** The confirmatory seed set is 17, 23, 42, 101, 202 (single source: `CONFIRMATORY_SEEDS` in the typed protocol; the old consecutive 17-21 set is retired). Seed 999 is reserved for development: confirmatory plans reject it, and dev plans are explicitly marked `plan_kind="dev"`, use seed 999 only, and are never complete. D8 pairing: a seed is a joint initialization + data-order replicate — all arms and all capacity conditions are paired within the same seed. The adapter records a first-batch hash and initial-weight checksum per run, and analysis raises if they differ across arms/capacities within a seed. Parity is verified only when the full expected paired set (every plan cell, consistent rank sets) is present; partial coverage is reported as explicit partial status, and the hash scope is the first training microbatch only. Every gated arm (M1, M4-M8) requires passed gate evidence — the seed-999 GPU-smoke checklist at all four capacities with distinct evidence references; a bare `gate_passed` declaration is refused. A plan is complete (confirmatory-complete) only with exactly the frozen seed set, all four capacities, a positive-integer token budget, a sha256-hex data-manifest digest, and power-calculated seed provenance; subset and dev plans may exist for smokes but are never complete. Legacy plans missing contract fields fail validation explicitly; migration never fills frozen arm parameters.

All arms receive equal tuning compute allowance and validation access. The held-out test set is never used for method selection. If development tuning uses validation, final claims are evaluated on an untouched test/evaluation set as well as the fixed validation trajectory.

## 8. Run matrix and artifacts

Before launching training, a deterministic planner must emit a human-reviewable `plan.json` and cell table containing every method, capacity, seed, token budget, data manifest hash, model/checkpoint hash, source SHA, method configuration hash, and expected output directory. The planner must reject missing/duplicate cells, unequal paired-seed inputs, methods that failed admission gates, inconsistent primary-arm parameters, and unapproved overrides.

Each immutable run must capture resolved config and argv, git/source/adapter/protocol hashes, data/tokenizer fingerprint, hardware/software manifest, initialization and data-order identities, checkpoint token positions, full training/validation curves, outcome-independent failure status, per-rank routing telemetry, and analyzer version. Log compact counts on device; do not copy full logits/maps to host on every step or add diagnostic collectives unless declared as part of that method. Save the failed artifact and rerun the whole matched seed block for infrastructure failures; never delete a failed run or exclude it because its result is inconvenient.

The output analyzer must verify map-level invariants, no-drop R=A and M2/M3 trajectory identity in the no-drop control, global-count scope, observed saturation flags, complete validation coverage, expected matrix cardinality, paired run completeness, and all hashes before creating tables. Plots/tables must derive from artifacts through versioned code.

## 9. Stop/go gates and interpretation

| Gate or observation | Required decision |
|---|---|
| No-drop R=A / matched M2-M3 identity fails | Stop; repair routing capture, pairing, or controller implementation |
| Count maps do not match pinned dispatch/drop semantics | Stop; repair telemetry and re-audit source before training |
| EQB/QB exactness, ID, φ, or LEI equation-to-code gate fails | Exclude that method from confirmatory matrix until fixed; do not call an approximation the published algorithm |
| Real workload seldom clips experts | Report prevalence; retain stress result as stress evidence, not as typical-production frequency |
| Requested feedback changes load metrics but not NLL | Claim only the measured routing/load effect |
| NLL effect is uncertain at powered precision | Report uncertainty; do not infer equivalence from a nonsignificant result |
| Better balance costs more throughput or memory | Report quality/load/system tradeoff; do not collapse into a single score |
| Paired runs diverge by capacity or workload | Report the interaction and each condition; do not average it away |
| No Top-K/capacity regime is observed in the real workload | The theorem remains conditional; explain the empirical prevalence boundary and stress result |

Theoretical novelty is a separate go/no-go question. Even a successful nine-arm benchmark does not prove a new control-theoretic limitation beyond the independently defined adaptive-testing benchmark. Conversely, an equivalence in quality does not invalidate the exact saturation-freeze theorem.

## 10. Implementation boundary and current readiness

This file specifies the benchmark; it does not authorize or claim the clean-room runner is complete. The existing `experiments/megatron_feedback` launcher/protocol is exploratory and its paper profile does not implement this candidate nine-arm, four-capacity, power-calculated design. Do not use its old 105-run/140-run command as the final benchmark. The next implementation gate is a reviewed method/source compatibility matrix, then the clean-room runner and deterministic plan generator from the parent protocol. Training on the selected real-data subset begins only after the data manifest, method gates, token budget, power calculation, and planned run cells are frozen.

## 11. Primary sources checked for the comparison design

- Switch/ST-MoE: [ST-MoE paper](https://arxiv.org/abs/2202.08906).
- Loss-Free bias method: [DeepSeek auxiliary-loss-free balancing](https://arxiv.org/abs/2408.15664).
- Kimi QB: [Kimi K3 report](https://arxiv.org/abs/2607.24653).
- ID Balancing: [arXiv:2609.39137](https://arxiv.org/abs/2609.39137); preprint status must be stated.
- φ-Balancing: [ICML 2026 proceedings](https://proceedings.mlr.press/v306/chen26br.html).
- EQB and LEI: [Exact Quantile Balancing and Load-Error Injection](https://arxiv.org/abs/2609.28053); preprint status must be stated.
- Pinned implementation reference: [Megatron-LM router at commit `62c063f`](https://github.com/NVIDIA/Megatron-LM/blob/62c063f2b731b57b1c2031b2b4f4c6a769271ccb/megatron/core/transformer/moe/router.py) and [the exploratory adapter notes](../../experiments/megatron_feedback/README.md). Verify every statement against the exact pinned checkout before implementation.

The source list is the comparison-design cutoff for this document, not a claim of exhaustive coverage. Re-run a documented literature search and update the versioned method list before paper submission.
