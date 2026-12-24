Target **`N = 5` seeds**—executed in **two waves (`Seeds 1–3` first $\to$ variance check $\to$ `Seeds 4–5`)**, **never throwing away `Seeds 1–3`**.

---

### 1. Why `N = 5` Is the Right Target (Not `2` or `3`)

Even with **paired seeds** (same initialization, same data order, same dropout):
* **`N = 2`:** Too small to prove anything statistically (2 points have huge confidence intervals; `t-critical = 12.71`).
* **`N = 3`:** Good for a **first wave / pilot**, weak as a final paper claim (`t-critical = 4.30`, and even 3/3 runs winning in the same direction only gives one-sided $p = 0.125$ on a sign test).
* **`N = 5`:** Clean statistical floor (`t-critical = 2.78`, 5/5 directional consistency gives one-sided $p = 0.031$, detects ~1.6$\sigma$ paired effects cleanly) and matches your earlier 5-seed budget plan.

---

### 2. Why `Wave 1 (N = 3) -> Wave 2 (N = 5)` Works Perfectly With Your Atomic Unit

Because your unit is **`(1 arm, 1 seed, all 4 capacities)`** and **1 unit = 1 Colab session** (~`3.07 h` pure train / `~3.82 h` total at `100` steps):

1. **Run `Seeds 1, 2, 3` first** across your Phase 1 arms (`M0, M2, M3` [+ `M1`]).
2. **Check the real paired variance** ($\text{SD}$ of `M3 - M2` across those 3 seeds)—remember `experiment_comparison_design.md` requires measuring variability before locking the final confirmatory count.
3. **Since `Seeds 1–3` already ran the full frozen protocol across all 4 capacities, you keep all 3**, and then add **`Seeds 4–5`** (or `4–7` if the variance calculation shows 1–2 extra seeds cleanly resolves NLL).

*(To keep the statistics honest, set this rule **before** running Seed 1: `N = 5` minimum for final claims, using `Seeds 1–3` purely to check whether `N` needs to go above `5`, not to stop early at `N = 2` or `3`.)*

---

### 3. Exact Colab Sessions Needed (`1 Unit = 1 Session` at `100` Steps)

| Active Arms | Wave 1 (`N = 3` seeds) | Standard Target (`N = 5` seeds) |
| :--- | :--- | :--- |
| **3 Core Arms (`M0, M2, M3`)** | **9 sessions** (`27.7 h` GPU) | **15 sessions** (`46.1 h` GPU) |
| **4 Phase-1 Arms (`M0, M1, M2, M3`)** | **12 sessions** (`36.9 h` GPU) | **20 sessions** (`61.4 h` GPU) |
| **6 Full Arms (`+ M4, M6`, post-gate)** | **18 sessions** (`55.3 h` GPU) | **30 sessions** (`92.2 h` GPU) |

### Bottom Line
**Plan for `5 seeds` (`N = 5`), starting with `Seeds 1–3` across `M0, M2, M3` (+ `M1`) first, checking the variance, and then completing `Seeds 4–5` (and any gated `M4`/`M6` arms) on the exact same seeds.**