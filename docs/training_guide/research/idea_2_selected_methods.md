# Idea 2 — selected method comparisons

**Decision recorded:** extend the focused Idea 1 study with **M4 (Kimi K3
Quantile Balancing, QB)** and **M6 (ID Balancing)**. Exclude M5, M7, and M8
from this scoped Idea 2 comparison.

**Purpose:** record why these two methods were selected, what they do, how
they relate to Idea 1, and what this limited comparison can support. This is
not an implementation sign-off, a final run matrix, or a claim that any
selected method will win.

## 1. Decision and scope

Idea 1 remains the center of the study. Its four arms remain:

| Arm | Role |
|---|---|
| M0 — no balancing | Uncontrolled context |
| M1 — Switch/ST-MoE auxiliary loss | Loss-based context |
| M2 — admitted-count signed-bias feedback | Matched control for the signal intervention |
| M3 — requested-count signed-bias feedback | Idea 1 treatment |

Idea 2 adds two algorithm comparisons:

| Selected arm | Method | Planned comparison with M3 |
|---|---|---|
| **M4** | **Kimi K3 Quantile Balancing (QB)** | Requested-count signed-bias feedback versus a score-margin quantile bias method |
| **M6-R** | **ID Balancing, using requested pre-drop assignment counts** | Requested-count signed-bias feedback versus a magnitude-aware, stateful count-error controller |

`M6-R` is shorthand used in this report to make the chosen count input explicit.
The protocol's arm ID remains M6. For the selected capacity-limited comparison,
M6 receives pre-drop requested assignment counts. Do not treat generic “M6” as
permission to substitute admitted counts without revising this decision and
passing the method gate.

The resulting scoped matrix has **six arms: M0, M1, M2, M3, M4, and M6**.
M2 versus M3 remains the primary Idea 1 contrast. M3 versus M4 and M3 versus
M6-R are secondary method comparisons. M0 and M1 remain contextual references;
they are not replaced by M4 or M6.

The full candidate protocol still lists M0–M8. This decision note does not
silently rewrite that protocol or make the two selected methods runnable. The
comparison design, typed protocol, and launch plan must be reconciled to this
six-arm scope before a final plan is generated.

## 2. Why select these two

The selection is based on **comparison value for Idea 1**, not a prediction
that these methods are weak, that our method will outperform them, or that
they are the only useful prior methods.

### M4 — Kimi K3 Quantile Balancing (QB)

QB is a score-based balancing method. It uses margins between experts'
router scores and the Top-\(K\) cutoff, then sets per-expert biases using
quantiles of those margins. The update is derived to move expert selection
toward a target share. This differs from M3's fixed-size sign update based on
requested-count error: QB derives its bias adjustment from router-score
order statistics rather than the sign of a count error. See the [Kimi K3
technical report](https://arxiv.org/abs/2607.24653v2) and the detailed
[M4 method entry](arm_comparions_methods.md#m4--kimi-k3-quantile-balancing-qb).

**Why it is useful here:** it is a relevant global load-balancing method with
a different feedback mechanism. M3-versus-M4 asks how the requested-count
signed-bias treatment compares with this score-margin method in the tested
setup. It does not isolate the requested-versus-admitted signal; only M2
versus M3 does that.

**Source-to-code point to resolve:** the cited Kimi report describes QB with
score margins and a global-batch quantile estimated using histograms at its
scale. The pinned Megatron revision has a `quantile_balancing` route, but
having that route in Megatron does not by itself establish that its score or
logit bias space, quantile scope, accumulation timing, tie convention, and
capacity interaction reproduce the chosen Kimi method. The current
`moe_bench` launch builder does not map M4 into a runnable method adapter;
M4 remains gated. The audit must name the exact implementation as paper
faithful or as a clearly described adaptation. Do not mix newer Megatron
`main` flags into the pinned revision without verifying that they exist at
the pinned source commit.

### M6 — ID Balancing, with requested-count input

ID Balancing updates expert biases from a normalized load error. Its update
has a magnitude-aware integral term and a derivative term that activates
when the error is worsening; it then recenters the biases. The method omits
a separate proportional term, despite the paper's broader PID framing. See
the [ID Balancing paper, version 2](https://arxiv.org/abs/2609.39137v2) and
the detailed [M6 method entry](arm_comparions_methods.md#m6--id-balancing).

**Why it is useful here:** it is a stronger and more stateful count-feedback
controller than M3's fixed-size signed step. M3-versus-M6-R asks whether the
requested-count signed-bias method has useful measured behavior relative to
this alternative update law. The contrast changes the controller law, so it
is a method comparison; it does not isolate the count source.

**Why M6-R uses requested counts:** the ID paper defines load from selected
expert assignments in its routing setup; the comparison design requires the
observation point under dropping to be explicit. For this study, the selected
ID variant receives the pre-drop requested assignment vector \(R\), preserving
the published hard-assignment load meaning when the capacity transform can
discard assignments. M6-R versus M3 therefore uses the same intended
pre-drop load source while comparing different update laws. M6 with admitted
counts would be a separate signal variant, not the selected M6 arm.

The paper's experiments use much larger and sparser expert pools than this
project's proposed eight-expert, Top-2 configuration. Its published results
are motivation for testing the method, not evidence that its ranking or gains
will transfer. The ID update, state initialization, gains, derivative gate,
recentering, count normalization, and update timing all need an equation-to-
code audit. M6 has no method adapter in the current clean-room launch path
and remains gated.

## 3. Why M5, M7, and M8 are excluded from this Idea 2 scope

“Excluded” means **not part of this selected comparison**. It does not mean
the papers are invalid, the methods are uninteresting, or their documentation
should be deleted. They remain in the [arm comparison methods catalog](arm_comparions_methods.md)
and can be reconsidered for a later study.

### M5 — Exact Quantile Balancing (EQB): excluded

EQB computes an exact global-batch BF16 quantile using distributed radix
selection. It is closely related to QB; its contribution centers on obtaining
the global quantile exactly and efficiently at scale. With M4 already selected
as the quantile-balancing comparison, adding M5 would spend another method
slot and training budget on a closely related family. At the project's small
expert count, the key scientific comparison is the balancing rule, not a
distributed radix-kernel contest. Keep M5 out unless a separate systems
question makes exact distributed quantile computation a target. See the
[EQB/LEI paper](https://arxiv.org/abs/2609.28053v1).

This exclusion also avoids counting two quantile arms as distinct without
showing that their actual algorithmic outputs differ in this setup. If the
eventual M4 implementation uses a different approximation from exact QB, that
fact must be recorded; it does not automatically reinstate M5.

### M7 — \(\phi\)-Balancing: excluded

\(\phi\)-Balancing targets a population-level routing objective using an
EMA-based online method derived through convex duality and mirror descent.
It is a distinct, peer-reviewed method, not a redundant or discredited
baseline. It is excluded because this Idea 2 extension is limited to two
comparators, and the selected pair focuses on score-quantile and count-error
bias controllers. M1 already supplies a loss-based contextual reference,
although it is not the same method or objective as \(\phi\)-Balancing. A
future study could select M7 for a broader population-objective comparison.
See the [ICML 2026 paper](https://proceedings.mlr.press/v306/chen26br.html).

### M8 — Load-Error Injection (LEI): excluded

LEI injects a local hard-load error into router-score gradients. Its primary
focus is local microbatch balance, which is different from the global
requested-versus-admitted feedback question and global load-controller
comparison selected here. Including it would add a distinct local-balance
objective and require defining the local unit and capacity interaction. That
is outside this two-method extension, not a negative judgment of LEI. See the
[EQB/LEI paper](https://arxiv.org/abs/2609.28053v1).

## 4. What the scoped comparisons can support

If all six arms are implemented faithfully, pass their gates, and are run
under the preregistered common setup:

- **M2 versus M3** can support a scoped claim about changing the signal from
  post-drop admissions to pre-drop requests within the same signed-bias
  controller.
- **M3 versus M4** can report how the proposed treatment compares with QB in
  this setup.
- **M3 versus M6-R** can report how it compares with ID Balancing using the
  explicitly selected requested-count input.
- M0 and M1 provide contextual comparisons for the same tested setup.

These comparisons cannot support claims that M3 beats all recent balancing
methods, that it is universally superior, or that the result transfers to
other model scales, expert counts, workloads, score functions, capacities, or
hardware. M4 and M6 are two selected references, not an exhaustive benchmark.
Theorem-level mechanism claims also remain distinct from training results:
better measured language-model quality, fewer dropped assignments, or lower
runtime must each be established by its own outcome and uncertainty analysis.

## 5. Compute and design items intentionally left open

Selecting two methods reduces the comparison scope; it does not finalize the
run matrix. The following remain decisions for the later run-design document:

- which capacity conditions receive M4 and M6 (the primary scarcity condition
  must be justified by realized telemetry);
- training-token budget and evaluation checkpoints;
- confirmatory seed count from the designated paired development/power work;
- fair, method-specific tuning budget and fixed gains;
- whether the selected two methods pass source-to-code and router-compatibility
  gates;
- final run count and estimated accelerator-hours.

Do not claim that the two added methods reduce total project compute by a
fixed amount until those factors are frozen. Under the current four-capacity
candidate matrix, adding two arms across all capacities would add \(8N\) runs
for \(N\) seeds; a narrower capacity subset would add fewer runs, but is a
separate design choice.

## 6. Implementation status at decision time

The selected methods are **chosen for comparison, not yet admitted for
training**:

- `protocol.py` lists M4 and M6 as candidates with `requires_gate=True`.
- The clean-room launch builder currently has no M4 or M6 method adapter and
  refuses gated methods until their admission gates pass.
- The pinned Megatron source includes a `quantile_balancing` router path. That
  is a useful starting point for M4, not proof that the pinned implementation
  matches the source method or satisfies the new protocol.
- M6 requires a faithful implementation of the published equations and
  explicit requested-count input wiring, including persistent controller
  state handling.
- No confirmatory results for M4 or M6 are established by this selection.

The method gates in the [comparison design](../../implementation_plan/experiment_comparison_design.md)
remain mandatory: pin the paper version and source; audit equations against
code; verify deterministic fixtures and reference parity; define observation
points under dropping; and check compatibility with the pinned score
function, capacity policy, and update schedule. A method that fails its gate
stays out of the run plan under its published name.

## 7. References

### Project sources

- [Idea 1 scope and four-arm definition](idea_1_requested_vs_admitted.md)
- [Arm method catalog](arm_comparions_methods.md)
- [Candidate comparison design and method gates](../../implementation_plan/experiment_comparison_design.md)
- [Candidate nine-arm lineup (superseded as the selection for this scoped study)](../../implementation_plan/final_comparison_lineup.md)
- [Typed arm protocol](../../../src/moe_bench/bench/protocol.py)
- [Launch builder](../../../src/moe_bench/bench/launch_builder.py)
- [Megatron adapter and source notes](../../../experiments/megatron_feedback/README.md)

### Primary method references

- Kimi Team, [Kimi K3: Open Frontier Intelligence, version 2](https://arxiv.org/abs/2607.24653v2), 2026 technical report; QB method description.
- Jin et al., [ID Balancing: Stable Training of Extremely Sparse MoE via PID-Based Load Control, version 2](https://arxiv.org/abs/2609.39137v2), 2026 preprint.
- Neitemeier et al., [Exact Quantile Balancing and Load-Error Injection for Mixture-of-Experts, version 1](https://arxiv.org/abs/2609.28053v1), 2026 preprint; references for the excluded M5 and M8.
- Chen et al., [\(\phi\)-Balancing for Mixture-of-Experts Training](https://proceedings.mlr.press/v306/chen26br.html), ICML 2026; reference for excluded M7.

