"""Track B experiment bench: the clean-room real-workload runner.

Implements the run-machinery half of the clean-room architecture (benchmark
protocol section 13): the typed experiment protocol and deterministic plan
generator (``protocol.py`` role), the versioned per-rank telemetry schema
(``telemetry.py`` role), the argv-only launcher with immutable run
directories (``launcher.py`` role), the preflight gates (``preflight.py``
role), and the paired-seed analysis (``analysis.py`` role).

The Megatron-internal adapter hook for the pinned checkout is a separate
component (it must be written against, and verified on, the pinned source);
everything here is adapter-independent and testable offline.
"""
