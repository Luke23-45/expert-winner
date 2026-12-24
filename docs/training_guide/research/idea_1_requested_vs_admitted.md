# Idea 1 — requested-count versus admitted-count feedback

**Status:** research-claim and comparison-scope reference. This document
defines Idea 1 and its four candidate arms. It does not select Idea 2 methods,
set a final run budget, or serve as a training launch guide.

## 1. Idea in one sentence

Test whether a fixed feedback controller retains a useful relative expert-load
signal when it uses **requested counts measured before token dropping** rather
than **admitted counts measured after token dropping**, and measure what that
signal change does in the specified training setup.

The key intervention is the count vector supplied to the controller. The
requested-count method is not a new signed-bias update rule; the comparison
holds the controller family fixed and changes its feedback source.

## 2. The question and the two levels of claim

### Mechanism question

When capacity limits reject assignments, does post-drop feedback lose
between-expert information that remains present in the pre-drop request
counts?

### Empirical question

In the project's pinned training setup, does switching that feedback source
change routing or load behavior, model quality, or runtime?

These questions require different evidence. The first has a conditional
mathematical result and a synthetic audit. The second requires measured
training outcomes. Neither result should be substituted for the other.

## 3. Counts and feedback, in plain English

For expert \(e\) in a routing batch:

- \(R_e\), the **requested count**, is the number of tokens assigned to the
  expert before capacity dropping.
- \(A_e\), the **admitted count**, is the number that remain after dropping.
  Under canonical per-expert clipping with capacity \(C_e\),
  \(A_e=\min(R_e,C_e)\).
- \(J_e=R_e-A_e\) is the number dropped for that expert.

If several experts are full, their admitted counts all equal their capacities,
even if one expert had far more excess requests than another. The admitted
vector can therefore lose the *relative distribution of excess demand among
those saturated experts*. It does not hide the total number dropped: with the
total assignment count, that total can be recovered. The claim concerns the
relative allocation signal used by feedback, not an inability to observe
dropping or collect request counts.

## 4. Idea 1 comparison scope: four arms

The current comparison design defines these four arms for the focused study:

| Arm | Definition | Role in Idea 1 |
|---|---|---|
| **M0 — no balancing** | No balancing loss and no controller bias update. | Context: shows behavior without a balancing intervention. It does not isolate the count signal. |
| **M1 — auxiliary loss** | Switch/ST-MoE-style auxiliary load-balancing loss. | Context: compares the proposed feedback approach with a familiar loss-based balancing family. It changes the balancing algorithm, so it does not isolate the count signal. |
| **M2 — admitted-count feedback** | Signed-bias controller fed post-drop admitted counts \(A\). | Matched control for the primary contrast. |
| **M3 — requested-count feedback** | The same signed-bias controller fed pre-drop requested counts \(R\). | Proposed signal treatment and the other side of the primary contrast. |

### Primary comparison: M3 versus M2

This is the defining Idea 1 comparison. The controller, initialization,
update timing, target, rate, and other setup should be matched; the feedback
count source is the intended difference. The estimate of interest is the
change associated with supplying \(R\) rather than \(A\) to that controller.

The comparison design calls M2 and M3 a matched signal intervention. The
Megatron adapter also implements the two feedback sources through the same
signed-bias update family: it captures requested assignments before dropping,
uses the framework's post-drop counts for admitted feedback, and selects one
count vector for the bias update. Its sign update is not the same equation as
the formal gauge-pressure controller in the theorem. Therefore, the theorem
motivates the signal intervention, while the Megatron comparison tests that
intervention in its own controller implementation.

### Contextual comparisons: M3 versus M0 and M1

These comparisons can place the requested-count treatment beside an
uncontrolled reference and an auxiliary-loss approach. They answer whether
M3's observed outcomes differ from those references in the tested setup.
Because the controller and other method details differ, they do **not** by
themselves show that the count source caused the difference. M2 versus M3 is
the contrast that isolates the signal source.

M0 and M1 are included in the proposed four-arm scope for context. They are
not needed to establish the narrow mathematical signal distinction. If the
scientific claim is kept strictly to that mechanism, M2 versus M3 is the
essential comparison; if the study also wants context about practical
behavior, the four-arm scope retains M0 and M1.

## 5. What the theorem establishes

The project's [saturation-freeze theorem](../../central_claim/theorem.md) studies
a formal Top-\(K\) router with a gauge-normalized pressure update. Under
uniform capacities, a uniform target, canonical clipping, and global
saturation with aggregate capacity shortage, it proves:

1. Every admitted count equals capacity, so the admitted feedback vector is
   common across experts and has no relative component after gauge
   normalization.
2. The admitted controller has no relative-pressure correction in that
   regime. With zero pressure decay, pressure is unchanged; with a fixed
   affinity batch and deterministic tie rule, the same routing trajectory is
   preserved.
3. Requested-count feedback retains the centered requested-load deviation
   whenever the requested vector is nonuniform.

These conditions matter. Exact pressure freeze uses zero pressure decay. The
unchanged-routing conclusion additionally requires fixed affinities and
deterministic tie-breaking. The theorem does not prove that requested feedback
immediately changes a discrete routing assignment, improves every trajectory,
reduces aggregate overflow, or improves language-model quality. See the
[theorem's full assumptions and limitations](../../central_claim/theorem.md).

## 6. Existing synthetic evidence

The tracked [synthetic audit report](../../central_claim/evidence/report.md)
records 500 CPU simulator runs: five conditions and 50 seeds per condition.
In its two globally saturated shortage conditions:

| Capacity ratio | Requested mean TV | Admitted mean TV | Requested runs with a request-count change | Admitted runs with a request-count change | Mean overflow, requested / admitted |
|---:|---:|---:|---:|---:|---:|
| 0.75 | 0.0364742 | 0.0422656 | 36/50 | 0/50 | 512 / 512 |
| 0.50 | 0.0499595 | 0.1299410 | 50/50 | 0/50 | 1024 / 1024 |

Lower TV indicates lower load imbalance on that audit's metric. The paired
overflow values are equal because total overflow is fixed when every expert
stays saturated under aggregate shortage. The audit supports the mechanism
and a load-imbalance effect in its declared simulator; it is not a trained
language-model result or a real-workload comparison. The [central-claim
summary](../../central_claim/README.md) states the same evidence boundary.

## 7. What Idea 1 will measure empirically

For the four-arm study, keep the outcomes distinct rather than treating
"better balance" as a substitute for all other outcomes:

- **Signal and routing behavior:** requested and admitted counts, expert load,
  assignments, and whether feedback produces observable routing changes.
- **Dropping:** dropped-token counts and realized capacity saturation. Better
  load balance does not guarantee fewer dropped tokens; under persistent
  global saturation, aggregate overflow may be fixed.
- **Model quality:** a declared validation measure at a matched training
  budget. A balancing improvement does not imply a quality improvement.
- **Runtime:** the measured cost of the method in the pinned setup. A quality
  or balance change does not imply a speedup.

The outcomes of the M3-versus-M2 comparison answer whether the signal-source
change affected those quantities in the tested setup. They do not establish a
universal ranking across MoE models or workloads.

## 8. Claim wording to use

### Mechanism claim supported by the current theorem

> Under the stated uniform-capacity, clipping, saturation, and controller
> assumptions, admitted-count feedback has no relative correction on the
> pressure gauge, while requested-count feedback retains the centered
> requested-load imbalance.

### Empirical claim to test, not assume

> In the specified training setup, replacing admitted counts with requested
> counts in the same signed-bias controller changes measured routing, load,
> model-quality, and/or runtime outcomes by the amounts observed in the
> experiment.

Until the training outcomes are available, do not turn that empirical question
into a conclusion that M3 improves loss, reduces overflow, or wins against M1.
Any reported result should name the setup, outcome, uncertainty, and arms
actually run.

## 9. Boundaries of Idea 1

- This is a four-arm focused study, not the full nine-arm candidate benchmark.
- M2 versus M3 is the primary causal contrast; M0 and M1 are contextual
  references.
- Methods outside M0–M3 are outside this Idea 1 scope. Their status in a later
  broader comparison is a separate decision.
- The formal theorem and the Megatron signed-bias training implementation are
  related but not interchangeable. Report evidence from each in its proper
  setting.
- No confirmatory real-data training outcome is established by the theorem or
  the synthetic audit.

## 10. Project references

- [Saturation-freeze theorem](../../central_claim/theorem.md)
- [Central-claim result and evidence boundaries](../../central_claim/README.md)
- [Synthetic audit report](../../central_claim/evidence/report.md)
- [Current comparison design](../../implementation_plan/experiment_comparison_design.md)
- [Current candidate lineup](../../implementation_plan/final_comparison_lineup.md)
- [Arm comparison methods catalog](arm_comparions_methods.md)
- [Megatron feedback adapter](../../../experiments/megatron_feedback/adapter.py) and [adapter notes](../../../experiments/megatron_feedback/README.md)

