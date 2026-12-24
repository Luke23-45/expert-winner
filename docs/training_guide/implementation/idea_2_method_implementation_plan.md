# Idea 2 — implementation plan for M4 QB and M6 ID Balancing

**Status:** M4 and M6-R development implementation paths have been added in code. They have **not** been executed, tested, built, trained, or admitted to a run plan. Admission gates remain closed. This report records the implementation and the remaining work; it does not claim runtime correctness or benchmark outcomes.

**Decision inherited from** [Idea 2 selected methods](../research/idea_2_selected_methods.md): implement and evaluate M4 (Kimi K3 Quantile Balancing, QB) and M6 (ID Balancing), with the selected M6 variant consuming requested pre-drop assignment counts (called **M6-R** here). M5, M7, and M8 remain outside this scoped comparison.

## 1. Purpose and comparison scope

Idea 1 remains the central question: M2 (admitted-count feedback) versus M3 (requested-count feedback), changing only the observation signal within the same signed-bias controller. Idea 2 adds two secondary comparisons: M3 versus M4, and M3 versus M6-R. M0 and M1 remain contextual arms. The intended scoped set is therefore M0, M1, M2, M3, M4, and M6, but M4 and M6 must stay blocked until their separate method gates pass.

This plan answers how to implement the two methods faithfully enough to make that comparison reviewable. It does not choose the final capacity subset, token budget, seed count, or method-specific tuning budget. Those remain governed by the [real-workload benchmark protocol](../../implementation_plan/real_workload_benchmark_protocol.md) and [comparison design](../../implementation_plan/experiment_comparison_design.md).

## Current implementation state (2026-12-17)

The code now has separate paper-specific math modules and adapter wiring:

| Component | Code state | Not yet established |
|---|---|---|
| M4 QB equations and histogram estimate | Source review against Kimi K3 v2 confirms the sigmoid score, Top-(K+1) cutoff, required-bias histogram, target quantile recovery, and zero-mean centering match the paper's described estimator. | No independent reference fixtures or runtime comparison; tie behavior and histogram approximation remain unverified in execution. |
| M4 router/finalizer wiring | The adapter wraps the pinned shared Top-K score helper only while M4 routing is active. The pinned `routing()` path remains responsible for Z-loss, capacity dropping, diagnostics, auxiliary-loss handling, and expert-bias bookkeeping. The wrapper supplies sigmoid-plus-bias indices, excludes padding from the QB histogram, and lets the pinned helper calculate unbiased mixture weights. Histograms aggregate over the pinned TP×DP×CP group at finalization; the configured histogram count defaults to 1000. | The wrapper depends on the pinned helper call shape and requires fusion/group-limited routing/replay/forced routing to be disabled. Actual pinned checkout compatibility, distributed population semantics, optimizer-skip behavior, checkpoint/resume, memory/runtime cost, and capacity/drop map behavior are not verified. |
| M6-R update equation | Source review against ID Balancing v2 confirms target load, normalized underload error, worsening-gated derivative, bias update, and zero-mean recentering. Empty observations preserve state as an explicit project policy. | No independent fixtures or runtime verification; gains have deliberately not been chosen. |
| M6-R router/finalizer wiring | The adapter captures requested assignments before capacity dropping, aggregates them over the pinned TP×DP×CP group, and applies the update at the finalizer boundary. The prior error is persistent router state. | Actual pinned checkout compatibility, distributed synchronization, optimizer-skip behavior, checkpoint/resume, and requested-map semantics are not verified. |
| Protocol and launch wiring | M4/M6 parameters are represented in the protocol and mapped to adapter environment variables; method gates still block both arms. | No admitted plan or training launch is authorized by the code changes. |
| Telemetry | Schema v2 can record method-specific controller diagnostics while retaining schema-v1 read support. | No generated telemetry has been checked; schema compatibility with every downstream consumer remains unverified. |

The local environment did not have `MEGATRON_ROOT` configured when inspected, so source-level review used the explicitly pinned Megatron commit and repository code; no claim is made that the target checkout has been exercised. No tests, builds, smoke runs, or training were run, as instructed.

## 2. Research findings that affect implementation

### M4 — Kimi K3 Quantile Balancing

Kimi QB adds an expert-specific bias to the router score for Top-K selection. In the Kimi report, the selection score is sigmoid router score plus bias; the bias is omitted from the mixture weights. For each token, QB obtains the \((K+1)\)-th highest biased score as the token cutoff. For each expert, it finds the quantile of score-minus-cutoff margins that places the expert near target load (mK/E), then uses the resulting expert bias (with zero-mean centering) for the next update. This is an order-statistic update, not a fixed-step signed count update. See the [Kimi K3 report, QB description](https://arxiv.org/html/2607.24653v2#section-2.3.3) and [derivation and histogram implementation](https://arxiv.org/html/2607.24653v2#appendix-D).

At Kimi's scale, the quantile spans tokens from the global training step, ranks, and accumulation steps; Kimi estimates it with pooled per-expert histograms and a collective. The paper explains the exact quantile rule as the method and the histogram as its scalable estimator. With this project’s small expert count, an exact quantile over the declared comparison group may be computationally reasonable, but the group and update interval still must match the method specification. Calling an average of independent microbatch quantiles a global-batch quantile is not justified: quantiles do not generally commute with averaging.

The pinned Megatron commit already contains a `quantile_balancing` path. At this revision, `router.py` passes router logits to `qb_dual_update`, which routes using `scores - beta` and computes a per-microbatch column quantile. The finalizer averages each rank's accumulated microbatch quantiles, averages across its DP/CP group, EMA-blends that result with the current `qb_beta`, and re-centers it at the global-batch boundary. This differs from Kimi's sigmoid-score definition and its pooled global-batch quantile; Kimi's paper also describes setting the next bias from its quantile target rather than this pinned EMA blend. Thus the pinned path is useful source material, not evidence of a faithful Kimi QB implementation. See the [pinned router](https://github.com/NVIDIA/Megatron-LM/blob/62c063f2b731b57b1c2031b2b4f4c6a769271ccb/megatron/core/transformer/moe/router.py), [pinned `qb_dual_update`](https://github.com/NVIDIA/Megatron-LM/blob/62c063f2b731b57b1c2031b2b4f4c6a769271ccb/megatron/core/transformer/moe/moe_utils.py), and [pinned global-batch finalizer](https://github.com/NVIDIA/Megatron-LM/blob/62c063f2b731b57b1c2031b2b4f4c6a769271ccb/megatron/core/distributed/finalize_model_grads.py).

**Implementation consequence:** the development adapter intercepts the pinned score helper only for M4 and supplies precomputed indices from the Kimi rule, leaving the outer router path and mixture-weight calculation intact. Source review against the pinned helper confirms that precomputed indices preserve the selected routes while the helper computes the mixture weights from the unbiased sigmoid scores. This is an adapter implementation, not the pinned native Megatron QB formula. It is source-reviewed, but not runtime-verified or admitted.

### M6 — ID Balancing

The ID paper initializes per-expert bias $b_i=0$ and previous normalized error $e_i^{prev}=0$. Per training iteration, it aggregates assignment counts over its stated update group, computes target $\bar n=(\sum_i n_i)/E$, then normalized error $e_i=(\bar n-n_i)/\bar n$. Positive error means underloaded. With $\Delta e_i=e_i-e_i^{prev}$, it opens the derivative gate only if $e_i^{prev}\Delta e_i>0$, so an existing error is moving farther from zero. It adds $K_i e_i+K_d g_i\Delta e_i$ to the bias, stores the current error, and recenters bias to zero mean. Bias then affects the next iteration's Top-K routing. The paper's “ID” update has integral and gated derivative terms; it has no separate proportional term. See [ID Balancing, algorithm and equations](https://arxiv.org/html/2609.39137v2).

The paper's reported gain choices, including $K_i=K_d=6\times10^{-3}$, were studied on much larger expert pools and different models. They are source-paper settings, not validated defaults for this eight-expert, Top-2 project. Reproduce the equation first; tune gains only under a declared, bounded development budget and freeze them before confirmatory runs. See the [paper's gain ablations and model settings](https://arxiv.org/html/2609.39137v2#S4).

The selected M6-R variant uses requested pre-drop counts $R_i$. Treat this as an explicit capacity-policy adaptation of the selected ID controller and document it as such. It is not an interchangeable signal choice: admitted-count M6 would be a different arm and would alter the scientific question. For M6-R, count valid requested assignments before the pinned capacity/drop transform; do not synthesize counts from an assumed $A_i=\min(R_i,C_i)$ relation. The pinned dispatch behavior and actual maps must be audited.

## 3. Fixed project contract for both methods

Begin from the repository's pinned experiment contract, not a newer Megatron `main` configuration:

- Megatron-LM commit: `62c063f2b731b57b1c2031b2b4f4c6a769271ccb`.
- The current protocol records $E=8$, $K=2$, 12 MoE layers, hidden size 768, sequence length 2048, and sigmoid router score; verify against the authoritative frozen protocol before admitting either arm.
- Keep tokenizer, data, data order, initialization, optimizer, schedule, training tokens, capacity/drop policy, precision, and evaluation checkpoints paired across methods as required by the benchmark protocol.
- Keep M2 and M3 byte-for-byte parameter-matched except for their admitted/requested input. M4 and M6 are separate controllers and receive their own fully recorded method parameters.
- Keep the M4/M6 arms gated in `protocol.py` until their admission evidence exists. The selection note does not pass those gates.
- Do not import options found only on current Megatron `main` into the pinned revision without adding and auditing a project implementation.

Project references: [typed protocol](../../../src/moe_bench/bench/protocol.py), [launch builder](../../../src/moe_bench/bench/launch_builder.py), [pinned adapter](../../../src/moe_bench/bench/adapters/megatron_62c063f2.py), [source audit helper](../../../src/moe_bench/bench/adapters/source_audit.py), and [exploratory run protocol](../../../experiments/megatron_feedback/protocol.yaml).

## 4. Implementation architecture and remaining requirements

Each controller is a separate math module called through the existing pinned Megatron adapter boundary. Router selection and controller update are separate operations: routing uses the previously committed state, the adapter gathers the update statistic, then commits state at the finalizer boundary. The adapter currently patches the pinned router and finalizer; these integration assumptions still need source/runtime validation before admission.

The benchmark protocol now serializes the implemented method choices into the plan identity. Before admission, complete and review all remaining method-defining details: for M4, quantile/tie convention and distributed population; for M6, gain values, update-skip policy, and count scope. A changed method parameter must produce a changed plan/run identity.

The launch builder maps M4 and M6 to their explicit adapter arms; it does not treat M4 as an arbitrary native flag or M6 as M3 with different gains. Controller state must still be verified with model checkpoint save/resume. For M6 that includes (b_i) and (e_i^{prev}); for M4 it includes the current bias and any in-progress quantile accumulator. The adapter clears accumulators at its finalizer boundary. It does not yet resolve whether a skipped optimizer update should advance controller state.

Telemetry should make each method auditable without changing its behavior. Record per layer and update: requested $R_i$, admitted $A_i$, actual capacity/drop outcomes, valid assignment total, current/next bias, method statistics, update count, and state/checkpoint identity. M4 additionally records cutoffs/quantile targets or a compact quantile summary and estimator metadata. M6 additionally records $\bar n$, $e_i$, $\Delta e_i$, gate $g_i$, and both gains. Store sufficient aggregate details to reproduce the update; avoid gathering full logits to host each step or adding undeclared collectives.

## 5. Remaining work sequence and deliverables

### Stage 0 — complete source and contract review

1. Pin the exact paper versions and archive bibliographic metadata, equations, relevant algorithm pages, and access date in the source audit.
2. At the actual pinned Megatron checkout, trace router score computation, bias application, Top-K, capacity transform, count buffers, tensor/rank collectives, gradient-finalization boundary, optimizer skip behavior, and checkpoint restoration.
3. Write a short method contract for M4 and M6-R naming input tensors, dimensions, mask semantics, count scope, numerical dtype, update timing, state, and output state.
4. Resolve before coding the M4 score-space mismatch and global-batch scope. Any departure from the paper becomes an explicit adaptation with a reason and changed claim boundary.

**Deliverable:** reviewed source-to-equation audit and frozen method contracts. No method is admitted yet.

### Stage 1 — create independent reference fixtures

Framework-independent method functions now exist. Still needed: hand-calculated fixtures and a separately written reference implementation to establish expected routes and state updates.

For M4, test the exact cutoff and quantile on hand-computable score matrices, including ties, top-$(K+1)$ cutoff, target load divisibility or non-divisibility, zero/invalid tokens, centering, and next-update usage. Define the quantile order-statistic convention explicitly; a library's default interpolation must not silently choose it.

For M6-R, test balanced, overloaded, underloaded, worsening, improving, unchanged, and sign-crossing error cases; first-step $e^{prev}=0$; zero valid assignments; mean centering; and repeated updates. Check that underloaded experts move in the direction that increases their selection probability in the pinned router's bias convention.

**Deliverable:** standalone reference math and deterministic expected-value fixtures.

### Stage 2 — finish method state and router integration

1. Review the existing M4 path against the pinned route helper and validate that the current bias affects Top-K selection only; confirm the pooled histogram and quantile update match the declared Kimi contract.
2. Review M6-R requested counts from the actual pre-drop map; confirm count scope, equation, state update, and next-iteration effect match the ID contract.
3. Resolve and implement the optimizer-overflow/skipped-update policy. The current finalizer hook runs before `optimizer.step()` returns success, so it cannot condition its update on that result without an additional training-loop integration point. The current policy is therefore not yet accepted.
4. Validate per-layer initialization, checkpoint/resume, and all-rank state equality. The adapter registers `expert_bias` through Megatron and M6-R's previous error as persistent router state, but save/resume compatibility has not been verified.
5. Ensure M4/M6 parameters and their method code/version are serialized into immutable plan/run metadata. Do not permit command-line extras to override them.

**Deliverable:** runnable development adapters behind still-closed method gates.

### Stage 3 — verify and measure implementation cost

Run only the declared validation sequence after implementation: reference fixtures; adapter unit/integration checks; pinned-source parity where reuse is claimed; deterministic replay; small mock-data wiring smoke; no-drop check; and a capacity/drop smoke that checks map-level (R), (A), and capacity semantics. These checks establish implementation behavior, not training effectiveness. Measure added runtime/memory/collective cost because M4's exact global quantile or histogram and M6's feedback state can change systems cost.

The no-drop control must verify the relevant count relation and keep the primary M2/M3 control behavior valid. Under capacity, inspect actual dispatch maps and counts; never assume the synthetic clipping equation. Confirm that neither method changes score weighting or token dispatch beyond its declared selection-bias update.

**Deliverable:** gate evidence package, source references, test outputs, runtime/memory overhead, and unresolved limitation list. No confirmatory outcome claim.

### Stage 4 — method admission and experimental freeze

For each method separately, complete the comparison-design admission gate: source/version pin, equation-to-code review, deterministic fixtures, independent reference parity, router/drop observation-point audit, compatibility review, state/resume review, and successful smoke evidence. Record pass/fail and reviewer/date. If a method fails, keep it out of the launch plan under its published name and fix or document the failure before reconsideration.

Only after both gates pass, revise the scoped protocol and plan generator to permit M4/M6, explicitly retain M6-R's requested input, and freeze method-specific tuning budget, hyperparameters, capacity subset, token budget, seeds, and run count. Selection of two methods is not the same as a finished run matrix.

**Deliverable:** approved gated protocol and reviewable final plan. Confirmatory training starts only under the project's normal go/no-go criteria.

## 6. Admission checklist

### M4 QB

- [ ] The actual router score in the QB order statistic matches the chosen method contract; sigmoid versus logits is resolved and recorded.
- [ ] The cutoff is the specified Top-((K+1)) biased score, with the same bias sign convention as the router.
- [ ] Quantile target/order statistic, ties, non-divisible target counts, masks, and centering are specified and tested.
- [ ] The balancing population and update interval are explicit across microbatches and distributed ranks.
- [ ] If histogram estimation is used, bin range, resolution/error, collective, and quantile recovery are validated; otherwise exact quantile scope/cost is measured.
- [ ] New bias affects the next declared routing update, not routes whose data generated it.
- [ ] The implementation is compared to an independent equation-level reference.

### M6-R

- [ ] The count input is verified pre-drop requested assignments from real routing maps, with valid/padding tokens handled correctly.
- [ ] Target \(\bar n\), normalized error sign/denominator, worsening gate, gains, state update, and centering match the paper's equations.
- [ ] Bias direction is verified against pinned router semantics; underloaded experts are encouraged and overloaded experts discouraged.
- [ ] The chosen update group and interval are explicit and consistent with state synchronization.
- [ ] (b) and previous-error state survive save/resume and do not advance on failed/skipped updates.
- [ ] Gains are fixed from a disclosed development procedure; paper values are not treated as automatically transferable.
- [ ] Requested-count M6 is labeled M6-R in reports and protocol metadata; admitted-count M6 is not silently substituted.

### Both methods

- [ ] The six-arm intended scope is reconciled across selection note, protocol, planner, launch builder, and comparison design.
- [ ] M4/M6 gates remain closed until evidence is reviewed. `gated_arms` is only a manual status field in the current planner and does not validate or attach evidence.
- [ ] Per-run artifacts contain enough information to reconstruct the method state updates and bind to the pinned source/data/config hashes.
- [ ] Runtime and memory overhead are recorded separately from quality/load outcomes.

## 7. Main risks and safeguards

| Risk | Why it matters | Safeguard |
|---|---|---|
| Calling pinned Megatron QB equivalent to Kimi QB without checking score space and aggregation | The algorithm's margins and batch statistic define the treatment | Compare the pinned implementation line-by-line with the Kimi equations; adapt or name the deviation |
| Averaging per-microbatch quantiles and calling it a global-batch quantile | Quantile of a pooled distribution is generally not the average of quantiles | Implement pooled exact/histogram statistic or document and evaluate the microbatch variant as an adaptation |
| M6 uses admitted counts despite the selected M6-R decision | Would change the controller's observation under capacity and comparison meaning | Wire requested pre-drop map counts explicitly; validate with routing maps |
| Copying paper gains onto an 8-expert model without a tuning protocol | Published gains were evaluated in a different model/load regime | Tune only on development runs with a fixed budget; freeze before confirmatory runs |
| Bias-sign or score-weighting mismatch | Could invert or alter routing in a way unrelated to the method | Hand-check selected experts and mixture weights against the pinned router |
| Controller state is not synchronized or checkpointed | Resumed/distributed runs would not implement the same method trajectory | Explicitly test all-rank state equality, save/resume, and skipped-step handling |
| Declaring a method successful because code runs | Execution alone does not establish fidelity or effectiveness | Separate implementation admission, feasibility, and confirmatory outcome claims |

## 8. Primary and project references

### Papers

- Kimi Team, [Kimi K3: Open Frontier Intelligence, version 2](https://arxiv.org/abs/2607.24653v2), QB definition and derivation.
- Jin et al., [ID Balancing: Stable Training of Extremely Sparse MoE via PID-Based Load Control, version 2](https://arxiv.org/abs/2609.39137v2), algorithm, equations, and experiments.

### Project decisions and design

- [Selected Idea 2 methods](../research/idea_2_selected_methods.md)
- [Idea 1 requested-versus-admitted scope](../research/idea_1_requested_vs_admitted.md)
- [Arm comparison method catalog](../research/arm_comparions_methods.md)
- [Experiment comparison design and method gates](../../implementation_plan/experiment_comparison_design.md)
- [Real-workload benchmark protocol](../../implementation_plan/real_workload_benchmark_protocol.md)

### Implementation sources

- [Typed protocol and arm gate](../../../src/moe_bench/bench/protocol.py)
- [Launch builder and current arm wiring](../../../src/moe_bench/bench/launch_builder.py)
- [Pinned Megatron adapter](../../../src/moe_bench/bench/adapters/megatron_62c063f2.py)
- [Pinned source audit helper](../../../src/moe_bench/bench/adapters/source_audit.py)
- [Exploratory Megatron experiment protocol](../../../experiments/megatron_feedback/protocol.yaml)
- [Megatron pinned router source](https://github.com/NVIDIA/Megatron-LM/blob/62c063f2b731b57b1c2031b2b4f4c6a769271ccb/megatron/core/transformer/moe/router.py)
- [Megatron pinned QB helper](https://github.com/NVIDIA/Megatron-LM/blob/62c063f2b731b57b1c2031b2b4f4c6a769271ccb/megatron/core/transformer/moe/moe_utils.py)
- [Megatron pinned global-batch finalizer](https://github.com/NVIDIA/Megatron-LM/blob/62c063f2b731b57b1c2031b2b4f4c6a769271ccb/megatron/core/distributed/finalize_model_grads.py)
