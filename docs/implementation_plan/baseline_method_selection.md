# Baseline method selection for the real-workload MoE study

**Status:** candidate lineup updated 2026-10-19; implementation admission and pilot validation remain outstanding.
**Literature cut-off:** 2026-10-19.
**Scope:** training-time methods that affect expert routing/load during Top-K MoE training. This is not a general survey of MoE architectures or inference systems.
**Parent protocol:** [real-workload benchmark protocol](real_workload_benchmark_protocol.md).

## Decision

The current candidate comparison uses nine arms across four capacity conditions; it supersedes the seven-arm decision below and in the earlier protocol text:

1. no balancing (control);
2. Switch/ST-MoE auxiliary load-balancing loss;
3. the matched signed-bias controller using post-drop admitted counts (A);
4. the same signed-bias controller using pre-drop requested counts (R);
5. Kimi K3 Quantile Balancing;
6. Exact Quantile Balancing;
7. ID Balancing;
8. φ-Balancing;
9. Load-Error Injection.

The primary causal contrast is arm 4 versus arm 3. Arms 5–8 and the Switch/ST-MoE and LEI methods are algorithmic comparisons: each changes more than the observed count signal. No-balancing is a reference control, not a competitive method. This distinction must carry into tables, figures, and the paper's claim language. See [the detailed comparison design](experiment_comparison_design.md) for implementation admission gates and the power-based run-count rule.

The requested-count signed-bias arm is a sign-based expert-bias controller in the Loss-Free-Balancing family. DeepSeek Loss-Free Balancing is therefore **not** a separate eighth arm: adding it with requested pre-drop counts and the same sign update would duplicate arm 4. The unmodified Megatron admitted-count bias run is likewise the same scientific update as arm 3 under the pinned source. Keep one native run only as a code-parity and instrumentation-overhead check.

## Selected methods and roles

| Method | Selection role | What the comparison changes | Implementation requirement |
|---|---|---|---|
| No balancing | Essential control | Removes balancing loss and stateful bias update | Disable both mechanisms; retain all other model and data settings |
| Switch/ST-MoE load-balancing loss | Canonical established comparator | Adds the standard differentiable router load-balancing objective | Use the pinned Megatron auxiliary-loss path; tune its coefficient under the declared equal pilot budget |
| Matched admitted signed-bias | Primary causal control | Uses (A) in the fixed signed count-error update | Same implementation, bias initialization, rate, and update timing as requested arm |
| Matched requested signed-bias | Primary treatment; Loss-Free-style sign update | Changes only the input counts from (A) to (R) | Count the actual pre-drop map; do not substitute an estimate or a rank-local signal in the global primary arm |
| Kimi K3 Quantile Balancing | Recent Top-K score-aware bias comparator | Computes per-expert bias from score margins to the current Top-((K+1)) cutoff | Implement the published quantile rule with exact quantiles for the small expert count; document tie handling, score function, and centering |
| Exact Quantile Balancing (EQB) | Exact distributed quantile comparator | Computes the exact global-batch margin quantile with two-pass BF16 radix selection | Verify precision/order assumptions, all-reduce group, partition invariance, and equality to a reference exact sort; otherwise label any implementation as a non-EQB variant |
| ID Balancing | Recent count-feedback controller comparator | Adds magnitude-scaled integral and worsening-gated derivative terms | Implement the paper's normalized load-error definition, previous-error state, gains, and zero-mean bias recentering exactly |
| φ-Balancing | Recent population-load objective comparator | Uses EMA-tracked router probabilities and a mirror-map auxiliary objective rather than discrete count-only feedback | Implement the paper's selected φ (negative entropy recommendation) and EMA/loss equations; keep as a separately labeled gradient-based family |
| Load-Error Injection (LEI) | Recent score-gradient load correction | Injects a hard-load residual into router-score gradients with a bounded/normalized variant | Match the paper's hard-load definition, gradient location, scaling, and normalization; separately check how capacity dropping affects that definition |

### Why these are the right comparisons

- **The primary pair isolates the project's intervention.** The only changed input is whether the same signed-bias control law receives pre-drop requests or post-drop admissions. This is the clean experiment for the signal question.
- **Switch/ST-MoE represents the canonical auxiliary-loss family.** It is a necessary reference point in sparse-model training, but it does not isolate a count-sensor change.
- **Loss-Free Balancing is already represented by the requested arm's update family.** Its sign-based expert-bias rule is the closest named precedent. In the dropless setting, requests and admissions coincide, so the comparison becomes identical; under capacity dropping, the paper must state that it tests a changed feedback signal for this controller family, not a newly invented bias-update algorithm.
- **Kimi Quantile, EQB, and ID are directly relevant recent controller methods.** EQB is a newer exact distributed quantile algorithm that directly qualifies the earlier Kimi QB comparison; retain both only with auditable distinct implementations. ID uses count-error magnitude and error worsening. The ID and EQB/LEI papers are arXiv preprints as of this review; state that status and do not describe them as peer reviewed.
- **φ-Balancing is the strongest recent objective-based comparison found.** It appeared in ICML 2026 and targets a population-level routing distribution through an EMA and mirror-map objective. It is a distinct family and should not be merged with the count-signal ablation.

## Methods deliberately not counted as baseline arms

- **Native Megatron admitted-bias update:** engineering parity/overhead check only; it duplicates the admitted signed-bias arm under the pinned implementation and same process group.
- **DeepSeek Loss-Free Balancing as a separate arm:** duplicate of the requested signed-bias method when fed (R). Its published dropless regime has (R=A), so it cannot create an independent comparison arm in this design.
- **Expert-choice, BASE, and other routing/assignment architectures:** not included in the primary matrix because they alter the routing/assignment mechanism, capacity semantics, or architecture rather than changing the feedback method under the same Top-K router. They may be related work or a separate architecture comparison.
- **Expert placement, migration, replication, re-layout, and dispatch methods** (including Least-Loaded Expert Parallelism, LAER-MoE, and CIPHER-MoE): systems-level resource/placement interventions rather than router feedback controllers. They should be cited in related work and measured only in a distinct systems study if the question expands to device-level throughput.
- **Specialization/orthogonality objectives** (for example, expert-specialization losses): potentially valuable training objectives, but their primary target is representation specialization rather than correction of the requested/admitted count signal. Do not add them to this focused core matrix unless the paper explicitly broadens its objective.

These exclusions are scope distinctions, not claims that excluded methods are inferior.

## Fairness and admission gates

1. Pin the source code/revision, score function, Top-K, capacity, drop policy, target, update timing, and count-reduction group for every method.
2. Use the same initialization, data order, optimizer, training tokens, validation examples, and evaluation cadence within paired seeds.
3. Give each method an equal, predeclared pilot/tuning allowance. Freeze coefficients/gains before final seed runs; never tune against test results.
4. Reproduce each published update at its algorithmic level. Do not swap (A) for (R), change its state update, or replace its required score/count statistic without labeling a new variant.
5. For paper methods without a verified implementation compatible with the pinned Megatron version, maintain our own equation-to-code audit, source citation, deterministic hand-calculated fixtures, and parity checks. A baseline that fails these checks is not silently replaced with an approximation; report the failed admission gate and its reason.
6. The current 8-expert/Top-2 model is a controlled testbed, not a reproduction of Kimi K3's 896-expert setting or ID Balancing's 768-expert scale. State this limitation; do not transfer their reported performance numbers to this experiment.
7. Keep these outcomes separate: validation NLL/held-out quality, load and overflow behavior, stability, and system cost. A method that improves balance is not automatically better in quality or throughput.

## Literature checked

- Switch/ST-MoE canonical load-balancing baseline: [ST-MoE: Designing Stable and Transferable Sparse Expert Models](https://arxiv.org/abs/2202.08906).
- Loss-Free Balancing: [Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts](https://arxiv.org/abs/2408.15664) and the [DeepSeek-V3 technical report](https://arxiv.org/abs/2412.19437).
- Kimi K3 Quantile Balancing: [Kimi K3: Open Frontier Intelligence](https://arxiv.org/abs/2607.24653). The precise quantile algorithm and comparison with ID are also given in [ID Balancing](https://arxiv.org/abs/2609.39137).
- Exact Quantile Balancing and Load-Error Injection: [arXiv:2609.28053](https://arxiv.org/abs/2609.28053), posted 2026-09-23.
- ID Balancing: [ID Balancing: Stable Training of Extremely Sparse MoE via PID-Based Load Control](https://arxiv.org/abs/2609.39137), arXiv preprint posted 2026-09-30. It compares auxiliary loss, DeepSeek Loss-Free, Quantile Balancing, and its integral-derivative controller under the same reported model/data settings.
- φ-Balancing: [ICML 2026 proceedings paper](https://proceedings.mlr.press/v306/chen26br.html), with the [paper PDF](https://proceedings.mlr.press/v306/chen26br/chen26br.pdf).
- System-level exclusions: [Least-Loaded Expert Parallelism](https://proceedings.mlr.press/v306/nguyen26m.html), [LAER-MoE](https://arxiv.org/abs/2602.11686), and [CIPHER-MoE](https://arxiv.org/abs/2610.05744).
- Specialization-oriented objective: [Advancing Expert Specialization for Better MoE](https://proceedings.neurips.cc/paper_files/paper/2025/hash/4598de7d243d528e38eb0c5d8155fb52-Abstract-Conference.html).

This is a targeted, source-checked selection for this benchmark, not an exhaustive survey of every 2026 MoE paper. Recheck the literature immediately before the final paper submission and record any later relevant method.
