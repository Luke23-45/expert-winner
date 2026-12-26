# Expert-winner timing — known so far

Date: 26 Dec 2026
Status: pilot verified; matrix summary not retrieved; sentinel not run; no rerun planned.
Evidence class: non-evidence timing only. Scheduling use only. Never gates, never confirmatory analysis, never scientific-design tuning.

## Bottom line

Plan with **28 seconds per optimizer step**.

| Quantity | Planning value | Basis |
|---|---:|---|
| Step time | ~28 s/step | Pilot p90: M0/disabled 27.90 s, M4/stress_075 26.85 s |
| One 100-step run | ~47–48 min process time | 100 × step time + ~50 s process overhead |
| One unit: 1 arm × 1 seed × 4 capacities | ~3.1–3.2 h process time | 4 × 100-step runs |
| Full sweep: 120 runs | ~91–95 h process time | 120 × predicted 100-step process time |
| Eval, setup, export | Not included | Unmeasured; add separately |

Scheduling rule: do not pack a 5-hour Colab session tight. A unit is about 3.1–3.2 hours of process time before evaluation, setup, export, failures, and session friction.

## Verified pilot

Pilot2, seed 999, 15 optimizer steps per run. Primary statistics discard the first 2 steps, so count = 13 steps per run.

| Run | Median s/step | p90 s/step | p95 s/step | Max s/step | CV | Process overhead | Predicted 100-step p90 |
|---|---:|---:|---:|---:|---:|---:|---:|
| M0 / disabled | 27.699 | 27.899 | 28.046 | 28.242 | 0.67% | 51.5 s | 2,841 s = 47.4 min |
| M4 / stress_075 | 26.667 | 26.850 | 26.877 | 26.897 | 0.47% | 45.4 s | 2,730 s = 45.5 min |

Checks:

- M0 predicted 100-step p90: 51.5 + 100 × 27.899 = 2,841.4 s.
- M4 predicted 100-step p90: 45.4 + 100 × 26.850 = 2,730.5 s.
- Unit range from those two p90 predictions: 4 × 2,730.5 s to 4 × 2,841.4 s = 3.03–3.16 h.
- Full-sweep range: 120 × 2,730.5 s to 120 × 2,841.4 s = 91.0–94.7 h.
- Conservative 28 s/step planning: 4 × (2,800 + 50) s = 3.17 h/unit; 120 × 2,850 s = 95.0 h/sweep.

## Warmup and stability

| Run | Step 1 | Step 2 | Steps 3–15 |
|---|---:|---:|---|
| M0 / disabled | 36.538 s | 27.060 s | Stable around 27.4–28.2 s |
| M4 / stress_075 | 35.124 s | 27.827 s | Stable around 26.5–26.9 s |

Decision: discard first 2 steps for timing statistics. Step 1 is a clear outlier; step 2 is transitional; steps 3–15 are stable.

Other pilot facts:

- Skipped iterations: 0.
- NaN iterations: 0.
- GPU: Tesla T4, 15,360 MiB.
- Torch: 2.14.1+cu130, CUDA available.
- GPU temperature during pilot: 73 °C.
- SM clock: 1,590 MHz.
- No throttling signature was observed in the pilot samples.

## What the M0–M4 difference does not prove

M4/stress_075 median step time was 3.73% lower than M0/disabled:

26.667 / 27.699 − 1 = −3.73%.

This does **not** isolate an arm effect or a capacity effect, because arm and capacity both changed. Do not claim “M4 is faster” or “stress capacity is faster” from this pair alone.

## Failure found and fixed

First pilot attempt timed out after 1,425 s in the first finalize boundary, before any iteration line logged. It never reached M4.

Root cause: initial-weight hashing used `bytes(tensor.untyped_storage())`, which iterates storage per byte in Python. Measured locally: converting a 4 MB storage slice took 16.6 s, about 0.24 MB/s. Hashing model-sized parameters therefore stalled for tens of minutes.

Fix: hash through NumPy buffer bytes; bf16 goes through a uint8 view.

Verification:

- Pairing + timing tests: 21 passed.
- Synthetic 50 MB hash locally: 0.079 s.
- Synthetic 50 MB hash in Colab: 0.217 s.
- Pilot2 then completed both runs.

Local fix commit: `53d59fa`. It was applied in Colab by hash-verified patch; tree verified as `164ecd905ca63ec735fd48cb54c7934a47ced2c8`. The fix commit itself was not pushed in this session.

## Matrix and sentinel status

| Phase | Status | Usable result |
|---|---|---|
| Pilot2 | Completed | Verified table above |
| Matrix: 6 arms × 4 capacities + drift references | Matrix cell finished, summary not retrieved | No arm/capacity table claimed |
| Sentinel: seeds 998/1000 | Not run | Seed variation unknown |
| Drift references | Not retrieved | Drift unknown |

The matrix summary was interrupted by a Colab/Google sign-in problem. Krishna stopped the work and said not to rerun. Therefore this document does not invent matrix, sentinel, drift, or seed-sensitivity numbers.

## Unknowns that still matter

| Unknown | Why it matters | How it gets measured without a timing rerun |
|---|---|---|
| Arm × capacity step times | Slowest cell could exceed pilot extremes | First real Wave 0 units, logged per run |
| Seed variation | One seed may not size all five | Real runs across seeds; compare process times |
| Steps 51–100 timing | Routing/load may evolve | First full 100-step cells |
| Evaluation cost | Eval every 50 steps, 10 eval iterations | First full cells with eval enabled |
| Setup/export cost | Session fit depends on it | Time setup and export in first real session |
| Colab session variability | Hardware/clocks/host can change | Keep spare; never schedule to the minute |

## Scheduling recommendation

1. Budget **28 s/step**.
2. Budget **~48 min per 100-step run** process time.
3. Budget **~3.2 h per unit** process time.
4. Add measured eval/setup/export after the first real unit; until then, keep at least **1 hour spare** in a 5-hour session.
5. If a unit plus eval/setup/export cannot fit with spare, split by capacity. Do not compress by changing protocol, batch, capacity, logging, or evaluation.
6. Record actual process time for every real run. After Wave 0, replace this pilot estimate with measured arm/capacity/seed distributions.

## Source trail

- Timing harness commit pushed: `4c49b9f`.
- Pairing-hash fix commit local: `53d59fa`.
- Pilot2 summary values: M0/disabled and M4/stress_075, seed 999, 15 steps, discard 2.
- Old failed pilot root preserved in Colab as failure evidence; pilot2 is the successful root.
- Matrix summary and sentinel results are explicitly not claimed.
