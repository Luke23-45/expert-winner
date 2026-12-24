# Benchmark Protocol JSON Source

## Canonical source

[`benchmark_protocol.json`](../../../src/moe_bench/bench/benchmark_protocol.json) is
the version-controlled source of truth for the real-workload benchmark design.
It declares the model geometry, required causal arms, all candidate arms M0–M8,
method default parameters and admission gates, capacity conditions, plan
defaults, and the primary contrast.

The manifest has a strict `schema_version`. The loader in
`src/moe_bench/bench/protocol.py` rejects unknown or missing keys, malformed
types, duplicate arms/capacities/seeds, unknown references, and invalid
capacity/default relationships. The Python layer also enforces scientific
invariants that a JSON edit cannot disable: M0/M2/M3 are required, M2 and M3
must use identical controller parameters, and gated methods cannot enter a
plan without their gate status and method-specific parameter checks.

## Source JSON and generated plan

The source JSON defines the study design and the default values. Running
`moe-bench bench plan --out <path>` reads that manifest and writes a separate,
immutable `plan.json` containing the selected arms, seeds, capacity levels,
token budget, data-manifest identity, arm parameters, and deterministic cell
IDs. The plan records the source filename and SHA-256. Its protocol hash
includes that SHA-256, so edits to the source definition cannot silently
change the meaning of an existing plan.

The source manifest should be treated as immutable after plans have been
issued. This implementation currently loads one canonical manifest path; it
does not yet support selecting among multiple manifest files. If the design
changes, preserve the old JSON and its matching source revision, update the
canonical JSON deliberately, and generate a new plan and run root. A plan
whose recorded source hash differs from the current canonical manifest fails
closed, so the matching source revision must be restored before loading an
older plan.

## Defaults and explicit plan overrides

When omitted, `--seeds`, `--arms`, and `--capacities` use the JSON defaults.
`--token-budget` and `--data-manifest-sha` fill the fields that are not yet
frozen in the current manifest. An explicit CLI selection is recorded in the
generated plan; it does not edit the source JSON. `--gate-arm` records the
method gate in a plan only after the corresponding implementation and evidence
have been reviewed.

The default arm selection is M0, M2, and M3. M1 and M4–M8 are declared in the
JSON so the complete candidate lineup stays visible, but gated methods remain
out of a plan until their admission checks pass. The current command builder
also refuses arms that do not yet have a launcher implementation.

## Review rule

Before a training sweep, review both the checked-in source JSON and the
generated `plan.json`. The source JSON answers “what is the declared design?”;
the plan answers “which exact cells and values will this run execute?” The
runner and analyzer consume the generated plan rather than rebuilding the
matrix from command-line defaults.
