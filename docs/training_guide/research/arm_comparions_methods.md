# MoE training comparison arms: method reference

**Purpose:** a neutral reference for what each named arm does, the question it can answer, and what its result would not establish. This is a method catalog, not a decision about which arms enter the final training rounds. Keep that selection in a separate, later document.

**Reviewed:** 2026-12-17 against the repository protocol/code and the cited papers. The arXiv versions checked are Kimi K3 v2, EQB/LEI v1, and ID Balancing v2; see the versioned links below.

## How to read the arm list

The candidate matrix names **nine scientific arms, M0–M8**. They are not nine versions of one controller:

- **M2 versus M3 is the matched signal comparison.** Both use the same signed expert-bias update; M2 supplies post-drop admitted counts and M3 supplies pre-drop requested counts. This is the core signal-source contrast.
- **M0 and M1 are reference methods.** M0 has no balancing mechanism. M1 adds an auxiliary balancing loss to training.
- **M4–M8 are different algorithm families.** Each changes more than the requested/admitted count input.

Here, `R_e` denotes the number of assignments requested for expert `e` before token dropping, `A_e` the number admitted after dropping, and `C_e` its capacity. The real Megatron adapter derives counts from the pinned router's maps. Do not assume its realized token-drop behavior is exactly `A_e = min(R_e, C_e)` without checking that router path and its telemetry.

**Neutrality rule:** “supports” below means the kind of question an arm can inform. It does not mean the method is selected, expected to win, or proven to work in this repository's model. Reported paper results are results in those papers' own settings, not predictions for this experiment.

**Compatibility rule:** a paper's method name is not enough to make two runs comparable. Record the score function, Top-K, target, capacity/drop policy, count or score statistic, batch scope, update timing, precision, and method-specific hyperparameters. If those differ from the source paper, label the implementation as an adaptation and describe the change.

## M0 — No balancing

**What it does.** Uses the ordinary Top-(K) router and task-training objective without a load-balancing auxiliary loss or expert-bias feedback. The router still learns from the language-model task loss; “no balancing” does not mean “the router is frozen.”

**What it supports.** A reference for the model's natural routing, validation quality, dropped-token behavior, and runtime without an added balancing mechanism. It helps show whether any balancing arm changes these outcomes relative to an uncontrolled router.

**What it does not isolate.** It cannot identify the effect of requested versus admitted counts; that is M3 versus M2. It is a control, not a competing balancing algorithm.

**Repository mapping.** The newer benchmark maps M0 to `none`. The older Megatron launcher also has a `none` condition.

## M1 — Switch/ST-MoE auxiliary load-balancing loss

**What it does.** Adds a differentiable balancing term to the training objective. In the common Switch form, the term combines the fraction of tokens routed to each expert with that expert's average router probability, then multiplies the sum by a coefficient. Backpropagation changes router weights through the training loss.

**What it supports.** A comparison with a widely used gradient-based balancing family. It can show how the requested/admitted bias controller compares with a method that balances by changing the router's training gradients.

**What it does not isolate.** M1 changes both the control mechanism and the optimization objective, so it does not isolate the count-signal effect. A result against M1 is a method comparison, not evidence that requested counts caused the difference. Its loss coefficient and the framework's exact Top-(K) loss definition must be recorded and given a declared tuning budget.

**Repository mapping.** The older Megatron launcher has an `aux_loss` condition. In the newer clean-room benchmark, M1 is wired in the launch builder (`--moe-router-load-balancing-type aux_loss`, `--moe-aux-loss-coeff 0.01`, per-microbatch scope declared in the protocol) but remains gated: it cannot enter a confirmatory plan until its method-admission gate passes. M0/M1 carry zero-init expert bias as measurement-only telemetry state (never updated), because without it the pinned router provisions no count buffers and no telemetry rows are staged.

**Primary reference:** [Switch Transformers (Fedus, Zoph, and Shazeer, 2022)](https://jmlr.org/papers/v23/21-0998.html). The paper defines the differentiable balancing loss from hard assignment fractions and average router probabilities.

## M2 — Admitted-count signed-bias feedback

**What it does.** Updates additive expert-selection biases using counts measured after the router's capacity-dropping step. In the repository's Megatron adapter, the global update uses the selected count vector (n): its direction for expert (e) is \(\operatorname{sign}(\sum_j n_j-E n_e)\), multiplied by the configured bias-update rate. Since a larger bias raises an expert's selection score, this direction raises underloaded experts' biases and lowers overloaded experts' biases.

**What it supports.** The matched control for M3. With the same model, data, update rule, update timing, initialization, and rate, M2 versus M3 asks whether the *source of the counts* matters when capacity can drop assignments.

**What it does not establish.** The formal saturation-freeze theorem is about its specified gauge-pressure dynamics and assumptions. This Megatron signed-bias update is implementation-specific; its training trajectory should be measured, not assumed to freeze. When no assignments are dropped, requested and admitted maps should agree, making that setting a useful negative control.

**Repository mapping.** The older adapter supports admitted feedback. The newer benchmark maps M2 to `admitted`; its candidate protocol specifies zero bias initialization and update rate 0.001. These are protocol values, not a claim that this rate is optimal.

**Related primary reference:** [Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts (Wang et al., 2024)](https://arxiv.org/abs/2408.15664). The signed-bias update family is established prior work; the M2/M3 contrast concerns which count signal feeds the update.

## M3 — Requested-count signed-bias feedback

**What it does.** Uses the same signed-bias update as M2, but supplies the pre-drop request counts (R). In the adapter, the requested histogram is captured from the pre-capacity routing map. The only intended intervention between M2 and M3 is the count signal.

**What it supports.** The proposed signal treatment. The paired M3-versus-M2 comparison estimates the effect of using pre-drop requests rather than post-drop admissions in this controller family, under the chosen router, capacity, training data, and update scope.

**What it does not establish.** It does not by itself establish lower validation loss, better throughput, lower total overflow, universal superiority, or a new signed-bias algorithm. Those are separate outcomes or claims that require measurement and appropriately scoped comparisons.

**Repository mapping.** The older adapter and the newer clean-room benchmark have requested-count wiring. The newer protocol gives M3 the same initialization and update-rate settings as M2. The full real-data confirmatory training result has not been established by the repository's smoke/configuration runs.

**Related primary reference:** the same [Auxiliary-Loss-Free Load Balancing paper](https://arxiv.org/abs/2408.15664). This arm changes the observation supplied to the sign-bias update; it should not be described as inventing that update family.

## M4 — Kimi K3 Quantile Balancing (QB)

**What it does.** Computes expert biases from router-score margins relative to each token's Top-(K) cutoff. The paper alternates between token-side and expert-side quantiles; the expert-side quantile sets biases intended to give each expert its target share of selections. It uses score distributions, rather than a fixed-step update from count error.

**What it supports.** A score-aware, batch-level balancing comparison. It can inform how direct quantile-based bias setting compares with a count-feedback bias update on the chosen model and workload.

**What it does not establish.** It is not the M2/M3 signal ablation, and a result does not isolate requested-versus-admitted observation. Its behavior depends on the score definition, Top-(K), quantile conventions, ties, batch aggregation, and distributed quantile method. The Kimi K3 report's large expert-pool setting should not be treated as a result for this repository's smaller model.

**Implementation questions for any future reproduction.** Pin the paper version and score convention; specify token and expert quantile order statistics, ties/rounding, bias sign and centering, update cadence, and how the training-step quantile is formed across ranks. Do not call an approximation “QB” without describing the approximation.

**Primary reference:** [Kimi K3: Open Frontier Intelligence (v2, technical report)](https://arxiv.org/abs/2607.24653v2).

## M5 — Exact Quantile Balancing (EQB)

**What it does.** Computes the exact global-batch empirical quantile of BF16 routing margins using a two-pass distributed radix-selection procedure. The paper describes two 256-bin all-reduces per layer to recover the exact BF16 order statistic without gathering all token margins.

**What it supports.** A comparison of exact global-batch quantile computation against the score-quantile balancing family, especially where approximate histograms or rank-local quantiles could depend on how tokens are partitioned across ranks.

**What it does not establish.** EQB is not a separate balancing objective from QB in the broad sense; it is a particular exact distributed way to obtain the required quantile. Its exactness is for the BF16-represented margins specified by the paper, not arbitrary full-precision values. It addresses global quantiles and does not, by itself, correct differing load across local microbatches.

**Implementation questions for any future reproduction.** Preserve the paper's BF16 margin representation, ordering, data-parallel aggregation group, radix selection, tie behavior, and update semantics. If QB and EQB are both included, state and demonstrate what differs in the implementation and outputs for the actual world size; do not assume they are distinct scientific treatments merely because they have different names.

**Primary reference:** [Exact Quantile Balancing and Load-Error Injection (Neitemeier et al., arXiv v1)](https://arxiv.org/abs/2609.28053v1).

## M6 — ID Balancing

**What it does.** Uses a normalized per-expert load error, keeps the previous error, and updates expert bias with an integral term proportional to current error plus a derivative term gated on whether the imbalance is worsening. It recenters biases to zero mean. Despite the paper's PID framing, its named update is integral-derivative; it omits a separate proportional term.

**What it supports.** A stateful count-feedback comparison that responds to error magnitude and error trend, rather than applying the same fixed-size sign step to every nonzero error. It can inform whether this richer controller behaves differently from M2/M3 under the chosen setup.

**What it does not isolate.** It changes the controller law, adds state and gains, and is not a requested-versus-admitted signal comparison. A direct result against M3 cannot attribute any difference to the signal alone. Its published large, sparse expert settings are not evidence that it will transfer unchanged to this repository's model.

**Implementation questions for any future reproduction.** Match the paper's normalized error sign, previous-error initialization, worsening gate, integral and derivative gains, bias recentering, update period, and count aggregation. Tune on a declared development budget and freeze before confirmatory seeds.

**Primary reference:** [ID Balancing: Stable Training of Extremely Sparse MoE via PID-Based Load Control (Jin et al., arXiv v2)](https://arxiv.org/abs/2609.39137v2). The repository's comparison document treats this as an arXiv preprint at its review cutoff.

## M7 — φ-Balancing

**What it does.** Defines a population-level balancing objective over expected routing probabilities. In the online algorithm, it tracks mean router probabilities with an exponential moving average (EMA), applies the gradient of a selected symmetric convex potential \(\phi\), and adds the resulting auxiliary term to the task-training objective. The paper recommends negative entropy as an effective choice.

**What it supports.** A population-objective, gradient-based comparison. It asks how a method targeting smoothed expected router usage compares with batch-count or bias-feedback methods; it is a different balancing family from M2/M3.

**What it does not isolate.** It changes the loss and the router gradients, so it cannot isolate the effect of the request/admission signal. It does not directly use post-drop admitted counts as its defining feedback signal. Its EMA rate, objective/potential, coefficient, and probability definition are material to the implementation.

**Implementation questions for any future reproduction.** Pin the exact potential (including whether using the paper's negative-entropy recommendation), EMA update and initialization, loss scaling/coefficient, router-probability definition, and any capacity/drop interaction. Report these separately from M2/M3 bias-rate settings.

**Primary reference:** [φ-Balancing for Mixture-of-Experts Training (Chen et al., ICML 2026)](https://proceedings.mlr.press/v306/chen26br.html).

## M8 — Load-Error Injection (LEI)

**What it does.** Measures hard expert-load error on a local microbatch and injects that error directly into router-score gradients using a straight-through estimator with a mean unnormalized router score as its surrogate. This gives each expert's correction a direct local score-gradient path.

**What it supports.** A local-microbatch balance comparison. It addresses local skew that can remain even when load is balanced after aggregating many microbatches into an optimizer step. The paper presents LEI as complementary to global quantile balancing.

**What it does not isolate.** It is not a signed-bias controller and not the M2/M3 signal intervention. It modifies the router's backward gradient and targets local load, so direct quality or load comparisons answer a broader method question. Its result should not be interpreted as a global requested-versus-admitted test.

**Implementation questions for any future reproduction.** Match the paper's hard-load definition, local batch boundary, Top-(K), uniform target, surrogate and gradient injection point, correction scaling, clipping/normalization variant, and treatment of capacity-dropped tokens. Confirm that the measured “local load” in Megatron corresponds to the paper's intended local unit.

**Primary reference:** [Exact Quantile Balancing and Load-Error Injection (Neitemeier et al., 2026)](https://arxiv.org/abs/2609.28053).

## Related mechanisms that are not extra M0–M8 arms

- **Native Megatron admitted-bias update:** a parity and instrumentation-overhead check. When the adapter uses the same admitted counts, update rule, process group, initialization, and timing, it duplicates M2 scientifically. It can still check that the adapter matches the pinned framework's native behavior.
- **DeepSeek Loss-Free Balancing as a separate arm:** the sign-based expert-bias update family is represented by the M2/M3 controller pair. In this design, M3 tests the requested-count input to that family. A separate arm is only distinct if its actual update or configuration differs and that distinction is stated.
- **Formal gauge replay (Track A):** a separate mechanistic study using the formal pressure update on saved router scores. It is not a language-model training arm and should not be conflated with Megatron's signed-bias update.

## Repository implementation map (status, not selection)

The code distinguishes method names, plan eligibility, and runnable launch wiring:

| Arms | Current code facts |
|---|---|
| M0 | Mapped to `none` in the newer benchmark launch builder; `none` also exists in the older launcher. |
| M1 | `aux_loss` exists in the older launcher and is wired in the newer launch builder (coeff 0.01 frozen, per-microbatch scope). The newer protocol lists M1 as gated for confirmatory plans. |
| M2, M3 | Admitted/requested count adapters exist in both the older launcher and newer clean-room benchmark wiring. The newer protocol assigns matched initialization/rate values; confirmatory training is a separate, not-yet-established status. |
| M4, M6 | Development adapters exist and are wired in the newer launch builder, but both remain gated for confirmatory plans. Every gated arm (M1, M4-M8) requires recorded passed GPU-smoke evidence (seed 999 at cf 0.75/disabled/1.0/1.25, distinct evidence refs); pending evidence and bare `gate_passed` declarations never pass. |
| M5, M7, M8 | Present as named, gated candidates in the newer protocol; no launch-builder adapter yet. A gate passing in a plan must follow a source-to-code audit and checks, not merely a configuration edit. |

The older launcher also has `native_admitted`, used for parity/overhead checks. It is not an additional M0–M8 scientific method. See the [current candidate lineup](../../implementation_plan/final_comparison_lineup.md), [comparison design and gates](../../implementation_plan/experiment_comparison_design.md), [typed arm protocol](../../../src/moe_bench/bench/protocol.py), [launch builder](../../../src/moe_bench/bench/launch_builder.py), and [older Megatron adapter guide](../../../experiments/megatron_feedback/README.md) for code-specific details. These status notes describe the repository at review time and do not decide the final training matrix.

## Primary references

1. Fedus, Zoph, and Shazeer. [Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://jmlr.org/papers/v23/21-0998.html), JMLR 2022.
2. Wang et al. [Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts](https://arxiv.org/abs/2408.15664), 2024; see also the [DeepSeek-V3 technical report](https://arxiv.org/abs/2412.19437).
3. Kimi Team. [Kimi K3: Open Frontier Intelligence, v2](https://arxiv.org/abs/2607.24653v2), technical report, 2026.
4. Neitemeier et al. [Exact Quantile Balancing and Load-Error Injection for Mixture-of-Experts, v1](https://arxiv.org/abs/2609.28053v1), arXiv:2609.28053, 2026.
5. Jin et al. [ID Balancing: Stable Training of Extremely Sparse MoE via PID-Based Load Control, v2](https://arxiv.org/abs/2609.39137v2), arXiv:2609.39137, 2026.
6. Chen et al. [φ-Balancing for Mixture-of-Experts Training](https://proceedings.mlr.press/v306/chen26br.html), ICML 2026.

Before implementing or selecting any arm, check the cited version's exact equations and settings against the pinned router. This guide records what each method is meant to do; it does not rank them or choose the final rounds.
