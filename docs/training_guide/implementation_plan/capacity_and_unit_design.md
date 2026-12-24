# Experimental Unit & Capacity Design Record

- **Date:** 2026-12-24
- **Status:** Adopted (Capacity Set & Atomic Unit Locked; Step Horizon & Seed Count $N$ Pending Pilot Variance Check)
- **Project:** `expert-winner` (Megatron-LM MoE Capacity-Censored Routing Study)
- **Hardware / Pinned Stack:** Single NVIDIA Tesla T4 (SM75, 15,360 MiB), Pinned Megatron `62c063f`
- **Baseline Throughput Reference:** `~4,740 tokens/s` (measured `2026-12-15`, `gpu-validation-run-report-2026-12-15.md`)
- **Related Artifacts:**
  - `docs/central_claim/theorem.md`
  - `docs/implementation_plan/experiment_comparison_design.md`
  - `protocol.py`
  - `adapter.py`

---

## 1. Decision Summary

1. **Atomic Execution Unit:** One atomic unit is defined as **`(1 arm, 1 seed, all 4 capacities)`**.
   - Every completed unit produces a self-contained, paired 4-point capacity curve under identical seed, code state, and environment.
   - Units are queued and exported independently (`metrics`, `telemetry`, `effective_config`, `logs`) immediately upon completion.
   - Multi-seed scaling adds complete units (`seed = 1, 2, ..., N`), without leaving partial capacity curves to be backfilled later.

2. **Capacity Set Locked at 4 Regimes:** **`[disabled, 1.25, 1.0, 0.75]`**.
   - Matches `protocol.py`'s four defined capacity regimes natively (requiring zero protocol exemptions or exclusions of `disabled`).
   - Covers the full physical transition from unconstrained routing (`disabled`) to guaranteed expert saturation (`0.75`) with no redundant points.

3. **Arm Staging (Strict Gate Separation):**
   - **Phase 1 (Core Mechanism Study — Priority):** `M0` (no balancing), `M2` (admitted counts), `M3` (requested counts), plus `M1` (standard Megatron auxiliary loss, once wired and verified).
   - **Phase 2 (Gated Global Controller Extension — Conditional):** `M4` (Kimi Quantile Balancing) and `M6` (ID Balancing), strictly gated (`requires_gate=True`) until implementation, space/gain alignment, and compatibility checks pass.
   - **Deferred (`Idea 2` Remainder):** `M5` (EQB), `M7` ($\phi$-Balancing), `M8` (LEI).

---

## 2. Atomic Unit Rationale: `(1 Arm, 1 Seed, All 4 Capacities)`

### Why Not `(1 Arm, 1 Seed, 1 Capacity)` or `(All Arms, 1 Seed, 1 Capacity)`?
Splitting capacities across separate phases or packing all arms at one capacity into a single session introduces three engineering and scientific risks:

1. **Eliminates cross-phase drift and backfill debt:** If `cf = 0.75` runs in December and `cf = 1.0 / 1.25 / disabled` run weeks later, code edits, Colab container/PyTorch drift, or schedule tweaks threaten strict paired comparability. Running all 4 capacities inside the same `(arm, seed)` unit guarantees identical environment, dataloader order, and hyperparameter lineage.
2. **Clean fault isolation per Colab session:** At `100` optimizer steps (`13.11M` tokens/run), one 4-capacity unit takes **`3.07 h`** of pure GPU training (`~3.82 h` including ~45 min one-time session setup, eval, and export). That fits cleanly inside a standard 5-hour Colab session with **`~1.18 h` safety margin**—unlike packing 5–6 arms at one capacity (`3.84–4.61 h` pure train), which leaves almost zero buffer for slow downloads or session hiccups.
3. **Native `protocol.py` compliance:** `protocol.py` enforces `disabled` (`no-drop`) as mandatory in a valid plan. Grouping all 4 capacities per `(arm, seed)` satisfies validation by design and guarantees every arm has its unconstrained reference and `M2 == M3` negative-control anchor on the same seed.

### Export Rule
* Persist **telemetry, step logs, effective config, and final metrics** to durable remote storage immediately after **each individual capacity run** finishes inside the unit—do not wait until all 4 runs complete to export, and do not store full optimizer checkpoints per short run unless resuming mid-run.

---

## 3. Capacity Selection Rationale (`[disabled, 1.25, 1.0, 0.75]`)

### Model Routing Geometry
For the paper configuration at `micro_batch = 1`, `seq_len = 2,048`, `Top-2` routing, and `E = 8` experts:
* Total routing assignments per forward pass: $2{,}048 \times 2 = 4{,}096$.
* Ideal uniform load per expert: $4{,}096 / 8 = 512$ tokens.
* Megatron-LM capacity rule (`moe_utils.py`, `probs` drop policy, padding disabled):
  $$\text{capacity}(\text{cf}) = \left\lceil \frac{2{,}048 \times 2}{8} \times \text{cf} \right\rceil = \lceil 512 \times \text{cf} \rceil$$

### Selected Four Regimes

| Capacity (`cf`) | Cap / Expert | Total Slots (vs `4,096` reqs) | Physical Regime | Scientific Role |
| :--- | :---: | :---: | :--- | :--- |
| **`disabled`** | Unlimited | Unlimited (`0%` mandatory drop) | **Unconstrained routing** | Negative control & zero-censoring baseline (`requested == admitted`; verifies `M2 == M3` identity and measures unconstrained NLL/imbalance). |
| **`1.25`** | `640` | `5,120` (`+25%` slack) | **Standard slack / collapse check** | Standard deployed MoE operating point. Healthy controllers stay mostly below `640` (`~0%` drop); catches severe expert collapse or oscillatory overshoot. |
| **`1.00`** | `512` | `4,096` (exact match) | **Knife-edge / imbalance-only drop** | Exact balance drops `0%`; **any** drop is caused strictly by load imbalance. Tests partial censoring and whether improved balancing reduces drop rate and improves NLL. |
| **`0.75`** | `384` | `3,072` (`>=25%` forced drop) | **Guaranteed scarcity / saturation** | Primary stress regime. Even under perfect balance (`512` each), all experts saturate at `384`. Exposes capacity censoring: `admitted` feedback (`M2`) loses relative load signal while `requested` feedback (`M3`) retains it. |

### Explicitly Rejected Capacity Candidates

| Candidate | Decision | Rejection Rationale |
| :--- | :--- | :--- |
| **`0.50`** (`256` slots) | **Rejected** | Forces $\ge 50\%$ slot drops; large fraction of tokens receive zero experts and bypass the MoE MLP completely, degrading training signal rather than testing router balancing. |
| **`0.85` / `0.90`** | **Rejected** | Intermediate forced-drop points redundant with `0.75` (clean saturation) and `1.0` (clean knife-edge). |
| **`1.50+`** (`768+` slots) | **Rejected** | Functionally indistinguishable from `disabled` for all balancing arms except catastrophic collapse; already covered by `1.25` + `disabled`. |
| **Partial set (`0.75`-only or `2`-cf)** | **Rejected as unit** | Leaves incomplete dose-response curves, complicates `protocol.py` validation, and creates future backfill / comparability debt. |

---

## 4. Arm Lineup, Literature Positioning, and Gates

### Phase 1: Core Mechanism Study (Run First)
* **`M0` — No Balancing:** Zero bias updates, zero auxiliary loss. Establishes baseline router collapse and overflow under each capacity.
* **`M1` — Standard Auxiliary Loss:** Megatron native Switch/GShard-style auxiliary loss (note: micro-batch scoped per `I-09`). Standard historical baseline. *(Requires launcher wiring verification before launch.)*
* **`M2` — Admitted-Count Signed Bias (`matched causal control`):** DeepSeek-style signed bias update (`rate = 0.001`) driven by post-drop (`admitted`) expert counts.
* **`M3` — Requested-Count Signed Bias (`primary treatment`):** Identical architecture, schedule, and `0.001` signed update rule as `M2`, driven by pre-drop (`requested`) counts.

### Phase 2: Gated Extension (`M4`, `M6` — Unlock Only After Gates Pass & Phase 1 Completes)
* **`M4` — Kimi Quantile Balancing (QB)** (`arXiv:2607.24653`):
  * *Why selected:* Operates on continuous router score margins ($s_{i,j} - \alpha_i$) via quantiles before dropping—never consumes token counts, making it an orthogonal, count-free alternative to `M3`.
  * *Mandatory Gate Requirements (`requires_gate=True`):*
    1. Verify whether pinned `62c063f` includes `quantile_balancing` or requires backporting.
    2. Verify compatibility with `capacity_factor` (`0.75`, `1.0`, `1.25`) in `router.py` (check for cap-exclusion guards).
    3. Match score function (`softmax` vs `sigmoid`) and bias injection space (`score` vs `logit`) cleanly against `M0–M3` so `M4` is not confounded with changing the router activation function.
* **`M6` — ID Balancing** (`arXiv:2609.39137`):
  * *Why selected:* Extends count-based bias control from fixed-step `sign(e_i)` (`M3`) to error-magnitude + conditional-derivative control ($b_i \leftarrow b_i + K_i e_i + K_d g_i \Delta e_i$, zero-mean centered).
  * *Mandatory Gate Requirements (`requires_gate=True`):*
    1. **Explicit count-signal declaration:** Because `ID Balancing` computes $e_i = (\bar{n} - n_i)/\bar{n}$ from token counts $n_i$, under `cf < 1.0` it suffers the exact same censoring ambiguity as `M2` vs `M3`. Specify explicitly whether `M6` receives `requested` counts (`M6-requested`, testing controller update law once censoring is removed) or pair `M6-admitted` vs `M6-requested` to test generality of the censoring effect.
    2. **Gain scaling & state checkpointing:** The paper's $K_i = K_d = 6\times 10^{-3}$ assumes **sigmoid score space**; **logit space** requires $\ge 4\times$ larger gains ($\sigma'(z) \le 1/4$). Freeze tuned gains and checkpoint `e_prev` alongside `expert_bias` before confirmatory runs.

### Deferred Methods (Out of Scope for Current Matrix)
* **`M5` — EQB** (`arXiv:2609.28053`): Targets distributed BF16 multi-rank quantile synchronization; single-GPU execution removes the multi-rank distinction relative to `QB`.
* **`M7` — $\phi$-Balancing** (`arXiv:2605.15403`, ICML 2026): Alters the training objective via mirror-descent dual weights over EMA soft probabilities; worthwhile peer-reviewed family, deferred to keep Phase 1/2 focused on capacity-constrained bias controllers.
* **`M8` — LEI** (`arXiv:2609.28053`): Injects micro-batch load errors into router-score gradients for EP dispatch balance; orthogonal gradient-level objective requiring extra weight/clipping tuning.

### Literature Positioning
* **Hou & Yurtsever (2026, `arXiv:2611.09252`):** Frames MoE load balancing as feedback control (aux loss as P-control, DeepSeek signed bias as relay-I, proposing linear-I PID control) in **dropless** training. Our work does **not** claim to introduce feedback control to MoE; our contribution is specifically identifying and isolating **capacity-censored vs. uncensored feedback (`admitted` vs. `requested`) under token dropping (`cf <= 1.0`)**.

---

## 5. Compute & Session Sizing Matrix

Assumptions: `global_batch = 64` (`131,072 tokens/step`), measured T4 throughput `~4,740 tokens/s` (`27.65 s/step`), pure GPU training time only. *(Note: `M4` and `M6` adapter/router overheads are unmeasured on GPU and may add slight step overhead once gated.)*

### Per-Run & Per-Atomic-Unit Cost (`4` Capacities = `1` Unit)

| Step Budget | Tokens / Run | Max Bias Travel (`0.001/step`) | Time / Run | **1 Atomic Unit (`4` capacities)** | Total w/ ~45m Session Overhead |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `76` steps | `9.96M` | `0.076` | `35.0 min` | **`2.34 h`** | `~3.09 h` (fits 5h session easily) |
| `100` steps | `13.11M` | `0.100` | `46.1 min` | **`3.07 h`** | `~3.82 h` (fits 5h session w/ ~1.18h buffer) |
| `153` steps | `20.05M` | `0.153` | `70.5 min` | **`4.70 h`** | `~5.45 h` (exceeds single 5h session) |

### Scaling by Seed Count $N$ (at `100` Steps Reference; Pure Training Time)

| Active Lineup | Units / Seed | Runs / Seed | $N=1$ Seed | $N=3$ Seeds | $N=5$ Seeds |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Core Mechanism (`M0, M2, M3`)** | `3` | `12` | `9.22 h` | `27.65 h` | `46.09 h` |
| **Core + Aux Loss (`M0, M1, M2, M3`)** | `4` | `16` | `12.29 h` | `36.86 h` | `61.44 h` |
| **Full Extended (`+ M4, M6`, post-gate)** | `6` | `24` | `18.43 h` | `55.30 h` | `92.16 h` |

*Note: Final step horizon (`76` vs `100` steps vs an alternative `gb16` step-multiplier lever) and final seed count $N$ remain **`TBD`** until the pre-confirmatory variance pilot completes.*

---

## 6. Scale Honesty & Outcome Framing

* **Training regime:** At `76–100` steps (`10M–13.1M` tokens), a `522M`-parameter MoE is in **early training** (pilot validation loss `8.897` at step 10, `7.998` at step 20)—orders of magnitude below Chinchilla-optimal (`~10.4B` tokens) or DeepSeek validation horizons (`100B–200B` tokens).
* **Appropriate claim scope:** This is a **controlled mechanism study in early training**, not a quality-frontier benchmark.
  * **Primary mechanism telemetry:** expert saturation fraction, token drop/overflow rate, requested vs. admitted load imbalance, and `M2` vs. `M3` bias-trajectory divergence across `[disabled, 1.25, 1.0, 0.75]`.
  * **Validation NLL:** Measured honestly across all paired runs, recognizing that resolving subtle NLL differences at `76–100` steps depends on measured paired seed variance and statistical power.
  * **Theorem vs. empirical training:** `docs/central_claim/theorem.md` establishes signal separation for an idealized saturated setup; Megatron training runs measure how that separation manifests dynamically under changing weights, dropout, and signed updates rather than assuming outcomes in advance.

---

## 7. Mandatory Pre-Execution Checklist (Before Locking Step Horizon & $N$)

1. **Precision & Skipped-Step Guard (`D0`):** Freeze `--fp16` on T4 with tuned `--initial-loss-scale` (`<= 65536`) so `skipped_iters == 0` from iteration 1, plus transactional bias rollback in `adapter.py` if any step ever overflows.
2. **Allocator & Determinism (`D2`, `D3`):** Freeze `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `--deterministic-mode ON`, and `cross_entropy_loss_fusion=False` across all runs.
3. **Config & Data-Path Freezes (`D1`, `D4`, `D6`, `D7`, `D8`):**
   - Verify `mb1` (`D1`), dataloader `loss_mask` uniformity (`D4`), document-boundary flags (`D6`), FP16 vs FP32 softmax (`D7`—including interaction with SDPA if enabled), `accumulate_allreduce_grads_in_fp32`, `moe_router_dtype`, and explicit per-split data paths (`D8`).
   - Run Stage 0–4 GPU validation (`~4,740+ tokens/s`, `skipped_iters == 0`, `requested == 131,072 * 2 - padding` assertion, no-drop `M2 == M3` identity check).
4. **Pilot Calibration Gate:** Run a short scarcity + variance check (`M0, M2, M3` on `2–3` pilot seeds) to verify `cf = 0.75` produces the expected saturation, inspect bias-travel scale relative to router score/logit spread (`0.076` vs `0.100` vs `gb16`), and compute paired variance to freeze the final step count and seed count $N$.