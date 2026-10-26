# Current comparison lineup

**Status:** current candidate lineup; method implementation, compatibility review, tuning, and power analysis remain outstanding.
**Updated:** 2026-10-19 after review of the September 2026 EQB/LEI preprint.
**Detailed plan:** [confirmatory experiment and comparison design](experiment_comparison_design.md).
**Parent protocol:** [real-workload benchmark protocol](real_workload_benchmark_protocol.md).

## Candidate scientific arms

The current candidate matrix has **9 scientific arms**:

- **1 proposed treatment:** requested-count signed-bias control using pre-drop request counts (R).
- **1 matched signal ablation:** the same signed-bias control using post-drop admitted counts (A).
- **6 algorithmic comparisons:** Switch/ST-MoE auxiliary loss, Kimi K3 Quantile Balancing (QB), Exact Quantile Balancing (EQB), ID Balancing, φ-Balancing, and Load-Error Injection (LEI).
- **1 uncontrolled reference:** no balancing.

Thus there are eight comparisons to the proposed treatment: the direct admitted-signal control, six distinct algorithmic methods, and no balancing. EQB/LEI were added after the earlier seven-arm lineup because the September 2026 paper is directly relevant. All listed methods are candidates until they pass the source-to-code and pinned-router compatibility gates in the detailed plan; an unfaithful adaptation must not be counted as the published baseline.

## Not additional scientific arms

- The unmodified native Megatron admitted-bias update is an implementation-parity and instrumentation-overhead check. It duplicates the admitted-count scientific arm when process group, update rate, initialization, and timing match.
- DeepSeek Loss-Free Balancing is not a separate arm: the requested signed-bias treatment uses that update family with (R); under dropless routing, (R=A).
- The clean-room formal gauge replay is Track A, a separate mechanistic study; it is not a language-model training arm.

## Run count

The candidate training matrix has four capacity conditions × nine arms × $N$ confirmatory seeds, or **$36N$ scientific runs**, plus method-development, power-pilot, and native parity/overhead runs. $N$ must be determined before confirmation from paired variance and a declared minimum practically important effect. The earlier **140-run** estimate was based on seven arms and five seeds; it is superseded and is not the current compute plan.

The existing exploratory launcher does not implement this design. Do not use its old paper-profile count or command as the final comparison.
