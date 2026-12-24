# Benchmark Sweep Runner Architecture

## Purpose

This document records the multi-arm runner design used by `moe-bench` and the
relevant patterns carried over from the PhaseForge runner. The benchmark plan
remains the authority for the cells. The sweep runner selects from that frozen
plan, records the exact command and run provenance, executes cells in a
controlled order, preserves every attempt, and lets analysis resolve the
recorded output for each cell.

The declared experiment matrix is maintained separately in the versioned JSON
source described in [Benchmark Protocol JSON Source](benchmark_protocol_manifest.md).
`bench plan` validates that file and expands it into the immutable run plan
consumed by the sweep.

The implementation is in:

- `src/moe_bench/bench/sweep.py` — selection, manifest, lock, registry, resume,
  attempts, and artifact inventory.
- `src/moe_bench/bench/summary.py` — writes the primary-outcome JSON from an
  explicit validation-set result in Megatron stdout.
- `src/moe_bench/cli.py` — the `bench sweep` operator interface.
- `src/moe_bench/bench/analysis.py` — registry-aware run inventory and analysis.
- `src/moe_bench/bench/launcher.py` — immutable attempt directories and process
  lifecycle state.
- `src/moe_bench/bench/launch_builder.py` — protocol-owned argv and adapter
  environment.

## What was carried over from PhaseForge

PhaseForge separates concerns that become hard to manage when a large matrix is
started by hand. This runner follows the same useful boundaries:

1. **Plan first.** `bench plan` produces the immutable, deterministic cell
   matrix. The sweep reads that plan; it does not reconstruct or alter the
   experiment design.
2. **Resolve selection explicitly.** Optional arm, capacity, and seed filters
   are checked against plan values. Unknown values and empty selections fail
   before any run directory is created. `--expect-cells` gives an additional
   count guard against a mistaken selection.
3. **Build commands as data.** Every cell command is a structured argv array
   produced by the existing command builder. No shell string is assembled.
   Owned and denied Megatron flags remain enforced by that builder.
4. **Review before execution.** `--dry-run` prints the selected cells, exact
   argv, adapter environment, plan identity, source identity, and expected
   count. It does not create run outputs or start preflight/training.
5. **Preflight once before the first cell.** Execution checks the pinned
   Megatron checkout and compatibility patch, CUDA device count, exported data,
   and plan completeness before allocating the first attempt.
6. **Track cell attempts separately from the plan.** An atomic registry records
   every attempt and the exact path to its output. A retry creates a new
   directory; it never edits a previous attempt.
7. **Resume from recorded state.** Repeating the same command with the same run
   root skips successful cells and retries failed or interrupted cells in new
   attempt directories. The plan hash, protocol hash, selected command set, and
   package source fingerprint and inherited-environment fingerprint must match
   the stored sweep manifest. The environment is fingerprinted without writing
   its values to the manifest.
8. **Keep failures and outputs auditable.** Each attempt has lifecycle state,
   stdout/stderr logs, a plan snapshot, invocation record, telemetry, and a
   SHA-256/size inventory of files present when the attempt ends.
9. **Analyze registered paths.** The analyzer reads the registry and resolves
   the successful attempt for each cell (or the latest failed attempt if no
   attempt succeeded). Existing pre-sweep runs that use one directory per cell
   remain readable without a registry.

PhaseForge-specific concepts such as task-stage dependencies, robotics
checkpoint resolution, and its separate result-ledger schema do not map to this
benchmark. The MoE plan has independent cells and already has a run state file,
telemetry schema, and paired-seed analyzer, so the sweep registry integrates
with those existing contracts instead of introducing a second analysis model.

## Execution order and failure policy

Cells execute sequentially in frozen plan order. This avoids simultaneous
training jobs competing for a GPU and changing the measured runtime or memory
pressure. Parallel execution is not part of this runner.

By default, the first failed cell stops the sweep. The failed run and its logs
remain in place. Pass `--continue-on-error` only when the operator intends to
collect outcomes for later cells despite a failure. All failures remain in the
registry and are visible to analysis.

A process exit code of zero alone does not make a cell analytically complete.
The runner extracts the last explicitly labeled validation-set NLL from
`logs/stdout.log` and writes `summary.json` with its iteration and source-log
hash. It does not substitute training loss, test loss, or an unlabeled
evaluation. If the log has no explicit validation-set result, the cell is
marked failed and retained for inspection.

## Output layout

```text
<run-root>/
  sweep_manifest.json
  _runner/
    state.json
    sweep.lock                 # present only while the sweep process owns it
  <cell-id>/                    # first attempt
    plan_snapshot.json
    invocation.json
    state.json
    artifact_manifest.json
    summary.json                # generated from explicit validation output
    logs/
      stdout.log
      stderr.log
    telemetry/
      ...
  <cell-id>__attempt_0002/      # later immutable attempts
    ...
```

`_runner/state.json` stores attempt order, status, exact relative run path,
timestamps, exit code, failure details, and argv. `sweep_manifest.json` binds a
run root to one plan file and one resolved command set. `invocation.json` stores
the argv and the environment overrides for that individual attempt. The
artifact manifest records each file's relative path, byte size, and SHA-256;
the manifest does not hash itself. Before each cell, the runner confirms the
package source, inherited environment, and Megatron commit still match the
manifest.

## Operator workflow

First inspect the full command set without starting training:

```powershell
moe-bench bench sweep `
  --plan <plan.json> `
  --out-root <run-root> `
  --megatron-root <megatron-checkout> `
  --nproc-per-node 1 `
  --data-train <train-prefix> `
  --data-valid <validation-prefix> `
  --data-test <test-prefix> `
  --tokenizer-dir <tokenizer-dir> `
  --arms M0,M2,M3,M4,M6 `
  --capacities stress_075 `
  --expect-cells <count> `
  --dry-run
```

After reviewing that output and satisfying the project’s run authorization,
repeat the same command without `--dry-run`. Repeating the execution command
resumes from the registry. Do not edit files under a run root. Use a new run
root for a different plan, selection, command, or implementation revision.

The count is computed from the plan, not guessed in this guide. For example,
five selected arms, one capacity, and `N` selected seeds expand to `5 × N` only
if all five arms and that capacity are present for every selected seed in the
plan; `--expect-cells` makes the caller verify the actual count.

## Safety and operational limits

- A lock prevents two sweep processes from using the same run root at once. If
  the machine is forcibly terminated, the lock may remain. Inspect the pid and
  confirm no runner is active before removing that stale lock.
- If a process is interrupted, its attempt remains. On resume, an unfinished
  registry entry is reconciled as failed; a new attempt gets a new directory.
- Successful cells are skipped on resume. This runner has no `--force` option
  that silently replaces a successful result. A deliberate rerun belongs in a
  new run root so the original result remains intact.
- Artifact hashing reads every file in an attempt directory after the process
  ends. This is an intentional integrity cost and can take time if future
  training configurations produce large checkpoints.
- `--dry-run` validates command construction and the expected cell count but
  does not run CUDA/data/Megatron preflight. The executing command runs those
  gates before its first cell.
- This is a sequential cell runner, not a distributed scheduler. Each cell can
  still use the configured `--nproc-per-node` and device selection internally.
- No training, build, or test command is part of implementation or review of
  this architecture.
