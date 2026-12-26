# Training Guide

This directory groups the research scope, method implementation notes, and
benchmark execution references for the MoE experiments.

**Start here to run training: [TRAINING_GUIDE.md](TRAINING_GUIDE.md)** —
the complete operator guide: frozen design, Colab setup, Wave 0 gates,
Waves 1–3 unit order, per-run verification, HF export, analysis, and
failure table, with exact copy-paste commands.

## Research questions and comparisons

Start with [Research ideas and claims](research/research_ideas_and_claims.md)
for the two claims and their evidence boundaries. The [arm comparison methods
catalog](research/arm_comparions_methods.md) is the neutral reference for M0–M8.
The focused scopes are documented separately:

- [Idea 1: requested versus admitted feedback](research/idea_1_requested_vs_admitted.md)
- [Idea 2: selected M4 and M6 comparisons](research/idea_2_selected_methods.md)

## Method implementation

[Idea 2 implementation plan](implementation/idea_2_method_implementation_plan.md)
records the M4 QB and M6-R algorithm and adapter implementation details, along
with the remaining admission and runtime verification requirements.

## Protocol and runner

- [Benchmark protocol JSON source](execution/benchmark_protocol_manifest.md)
  explains the checked-in experiment definition and generated plan.
- [Sweep runner architecture](execution/sweep_runner_architecture.md)
  describes dry runs, preflight, attempts, resume, and output tracking.
- [Timing known so far](execution/timing_known_so_far.md)
  records the verified pilot step times, scheduling bound, and unknowns.
