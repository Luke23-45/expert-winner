# Research ideas and claims

**Purpose:** explain the project's two research ideas before deciding which
experimental arms or run procedures will be used. This is a claim reference,
not a final experiment selection or run guide. The method descriptions are in
the separate [arm comparison methods catalog](arm_comparions_methods.md).

## At a glance

| Idea | Main question | Kind of claim | Current status |
|---|---|---|---|
| **1. Preserve the requested-load signal** | When capacity drops assignments, does feeding pre-drop requests rather than post-drop admissions preserve a useful relative load signal for a feedback controller? | A conditional mechanism claim, followed by empirical checks of its consequences. | A theorem and a paired synthetic audit support a narrowly stated result. It is not yet a trained-model result. |
| **2. Test practical value against other balancing methods** | In a specified MoE training setup, does the requested-count intervention improve measured outcomes, and how does it compare with established balancing approaches? | An empirical, workload-bounded comparison claim. | A benchmark design exists. The confirmatory training outcomes have not been established. |

Idea 1 explains a mechanism. Idea 2 asks whether that mechanism matters in a
real training setup and how its measured effects compare with other methods.
Evidence for one does not automatically establish the other.

## Terms used in both ideas

For a routing batch and expert \(e\):

- **Requested count** \(R_e\): assignments routed to the expert before capacity
  dropping.
- **Admitted count** \(A_e\): assignments kept after the capacity rule. Under
  the canonical per-expert clipping rule, \(A_e=\min(R_e,C_e)\), where \(C_e\)
  is that expert's capacity.
- **Dropped count** \(J_e=R_e-A_e\): assignments removed by the capacity rule.
- **Feedback signal**: the count-derived error supplied to a controller to
  change its expert bias or pressure state.

When an expert is at capacity, its admitted count reports the capacity value
regardless of whether it received a small excess or a very large excess. This
loses information about the *amount and relative distribution of excess
requests among saturated experts*. It does not mean that all information is
lost: the total number dropped can be recovered from conservation when the
total number of assignments and admitted counts are known. Nor does it mean a
router or system operator cannot record requested counts.

## Idea 1 — preserve the pre-drop load signal

### Research question

Under capacity-constrained Top-\(K\) routing, can feedback based on requested
counts retain relative load information that post-drop admitted counts lose
when experts are saturated?

### Proposed mechanism

The proposed mechanism is about the *input signal* to a feedback controller.
With common capacity \(C\), if every expert is saturated, then canonical
clipping gives \(A_e=C\) for every expert. The admitted vector is therefore
common across experts. In a controller whose state ignores common-mode
changes, this vector has no relative-load correction to provide. Requested
counts can still differ across saturated experts, so centering the requested
vector retains the differences in demand.

The practical intervention is correspondingly narrow: use the same controller
and change whether its count input is measured before or after dropping. This
does not propose a new general-purpose bias-update algorithm. In the current
Megatron adapter, the two paths use the same signed-bias update family and
select either pre-drop request counts or post-drop admitted counts. That
Megatron update is not identical to the formal gauge-pressure equation in the
theorem; results from the two should be described separately.

### What is established mathematically

The project's [saturation-freeze theorem](../../central_claim/theorem.md) proves
the following conditional statement for its formal model:

> With uniform expert capacities and a uniform target, canonical per-expert
> clipping, global saturation with aggregate capacity shortage, and the stated
> gauge-normalized pressure update, admitted-count feedback has no
> gauge-relevant (relative) correction. With zero pressure decay it leaves
> pressure unchanged. On a fixed affinity batch with deterministic tie
> breaking, the admitted-controller trajectory then remains frozen. Requested
> feedback retains the centered requested-load deviation whenever that vector
> is nonuniform.

The assumptions are part of the claim. In particular, exact pressure freeze
uses zero decay; the invariant routing trajectory also uses fixed affinities
and deterministic tie breaking. The theorem does **not** show that requested
feedback changes a discrete Top-\(K\) assignment immediately, improves every
trajectory, reduces aggregate overflow, improves language-model loss, or is
always preferable outside these conditions.

### What evidence exists beyond the proof

The tracked [synthetic audit report](../../central_claim/evidence/report.md)
describes 500 paired CPU simulator runs over five conditions and 50 seeds per
condition. In its two globally saturated shortage conditions, admitted
feedback produced no request-count changes in the audited trajectories;
requested feedback changed the aggregate request-count vector in 36/50 and
50/50 runs, respectively. The reported total variation was lower for
requested feedback in these two conditions, while mean overflow was equal
within each pair. That equal overflow is expected while every expert remains
saturated: total overflow is fixed by total assignment mass minus total
capacity.

This is corroboration under the declared synthetic generator. It is not a
trained language-model result, real-workload validation, proof of universal
convergence, or evidence that aggregate overflow falls.

### Careful wording for Idea 1

**Supported wording:** “Under the theorem's stated saturation and controller
assumptions, admitted-count feedback loses the relative load signal, while
requested-count feedback retains the centered request imbalance. A paired
synthetic audit corroborates the predicted signal distinction and reports
lower load imbalance for requested feedback in its two shortage conditions.”

**Not established:** “Requested counts always balance MoE routing better,”
“requested counts reduce token dropping,” or “requested counts improve model
quality.” Those require separate evidence and, for broad claims, wider
conditions.

## Idea 2 — test practical value and compare methods

### Research question

In a pinned capacity-constrained MoE training setup, what changes when the
same feedback controller uses requested rather than admitted counts, and how
do the resulting routing balance, dropped assignments, language-model
quality, and runtime compare with established balancing approaches?

The comparison-design document phrases the core real-workload question as
whether replacing post-drop \(A\) with pre-drop \(R\), while holding the
feedback law fixed, changes routing/load behavior, language-model quality at
equal training-token budgets, and runtime cost. A broader comparison then
places that intervention alongside other methods where their published
algorithms can be implemented faithfully and are compatible with the pinned
setup. See the [comparison design](../../implementation_plan/experiment_comparison_design.md)
for the current candidate study's scope and limitations.

### What this idea can and cannot claim

Idea 2 is an empirical question, not a theorem and not a result already
obtained. It can support claims about observed behavior in the tested model,
data, capacity policy, implementation, training budget, and evaluation
procedure. It cannot by itself establish that one method is best for every MoE
model, workload, hardware setup, or capacity regime.

The requested-versus-admitted comparison tests the *signal-source change*
within a shared feedback law. Comparisons with auxiliary loss, quantile
methods, ID Balancing, \(\phi\)-Balancing, or Load-Error Injection ask broader
algorithm-comparison questions. They do not isolate the requested-versus-
admitted mechanism because they also change the balancing algorithm. Any
baseline named as a published method must match its source algorithm closely
enough that the comparison is fair; a convenient approximation should be
labeled as an adaptation, not silently presented as the published method.

The benchmark design separates outcomes that should not be conflated:

- **Mechanism and routing:** whether requested/admitted signals differ and how
  assignments and load evolve.
- **Dropped assignments:** how many requested assignments the capacity rule
  rejects. A better balance metric does not automatically mean fewer drops.
- **Language-model quality:** for example, validation loss at a matched
  training-token budget. Better balance does not automatically mean better
  quality.
- **Runtime cost:** the time and compute required to train or apply the
  controller. A quality or balance gain does not establish lower cost.

### Current evidence status

Repository documents define a candidate real-workload benchmark and describe
implementation gates. The synthetic audit above is not a substitute for that
benchmark. Existing smoke, wiring, or configuration checks can establish that
software paths execute and record telemetry; they do not establish treatment
effects on full training. The current comparison design explicitly records
that no confirmatory training outcome is claimed there. Therefore, no claim
that requested feedback improves language-model quality or beats the candidate
baselines is established by the sources reviewed for this document.

### Careful wording for Idea 2

**Before the confirmatory outcomes exist:** “We will test whether changing the
feedback input from admitted counts to requested counts affects routing,
quality, and runtime in the specified training setup, and compare it with
faithfully implemented reference methods.”

**After results exist:** state only the measured outcome, uncertainty, setup,
and methods actually implemented and run. A result against one setup or a
subset of methods is not a result against methods that were not run, and is
not a universal ranking.

## How the two ideas fit together

| | Idea 1 | Idea 2 |
|---|---|---|
| Role | Explains why post-drop feedback may lose relative information in a specific saturation regime. | Tests whether changing the signal has practical effects and how those effects compare in training. |
| Main evidence | Formal derivation plus mechanism-focused synthetic audit. | Controlled empirical outcomes from the specified training benchmark. |
| What it does not settle | Real-model quality, runtime, broad generality, or superiority over other algorithms. | The theorem's proof or universal behavior beyond the tested conditions. |

The logical chain is: **mechanism hypothesis → formal conditional result →
synthetic mechanism check → real-workload and training evaluation →
appropriately bounded comparison claims**. Each stage answers a different
question; success at an earlier stage motivates the next but does not predetermine
its outcome.

## Source documents and literature

### Project sources

- [Theorem and its assumptions](../../central_claim/theorem.md)
- [Central-claim evidence and interpretation](../../central_claim/README.md)
- [Readable synthetic audit report](../../central_claim/evidence/report.md)
- [Real-workload benchmark protocol](../../implementation_plan/real_workload_benchmark_protocol.md)
- [Confirmatory comparison design](../../implementation_plan/experiment_comparison_design.md)
- [Current candidate comparison lineup](../../implementation_plan/final_comparison_lineup.md)
- [Arm comparison methods and repository mapping](arm_comparions_methods.md)
- [Megatron feedback adapter](../../../experiments/megatron_feedback/adapter.py) and its [implementation notes](../../../experiments/megatron_feedback/README.md)

### Method references

These sources define methods relevant to the broader comparison landscape.
Their inclusion here does not mean every method has been admitted to a final
study or that a result against it has been obtained.

- Switch Transformers and auxiliary load balancing: [Fedus, Zoph, and Shazeer (2022)](https://jmlr.org/papers/v23/21-0998.html)
- DeepSeek Loss-Free Balancing and signed expert-bias updates: [Wang et al. (2024)](https://arxiv.org/abs/2408.15664)
- Kimi K3 Quantile Balancing: [Kimi Team (2026), preprint](https://arxiv.org/abs/2607.24653v2)
- Exact Quantile Balancing and Load-Error Injection: [preprint](https://arxiv.org/abs/2609.28053v1)
- ID Balancing: [preprint](https://arxiv.org/abs/2609.39137v2)
- \(\phi\)-Balancing: [Chen et al. (2026), ICML Proceedings](https://proceedings.mlr.press/v306/chen26br.html)

