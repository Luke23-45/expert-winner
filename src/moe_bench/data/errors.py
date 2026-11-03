"""Exception hierarchy for moe-bench.

Every dataset-protocol violation raises a :class:`DataProtocolError` (or a
more specific subclass). The CLI catches :class:`MoebenchError`, prints the
message to stderr, and exits nonzero: a protocol violation is never
downgraded to a warning and never leaves a silently incomplete artifact
behind. See ``docs/implementation_plan/dataset_snapshot_and_subset_protocol.md``
section 7 ("Any failure invalidates the affected plan").
"""

from __future__ import annotations


class MoebenchError(Exception):
    """Base class for all moe-bench errors; the CLI maps these to exit code 1."""


class ConfigError(MoebenchError):
    """Invalid or inconsistent configuration in the typed settings layer."""


class DataProtocolError(MoebenchError):
    """A pinned data-protocol rule was violated; the build must stop."""


class ManifestError(DataProtocolError):
    """A manifest is malformed, has unknown/missing keys, or fails validation."""


class SourceIdentityError(DataProtocolError):
    """Dataset source identity could not be resolved or failed verification."""


class AcquisitionError(DataProtocolError):
    """Acquired files are missing, foreign, or mismatched against the source manifest."""


class BuildStateError(DataProtocolError):
    """A build directory is in an invalid state (crashed stage, duplicate run,
    or identity mismatch)."""


class TokenizerError(DataProtocolError):
    """Tokenizer identity, acquisition, or loading failed a fail-closed check."""


class VerificationError(DataProtocolError):
    """A post-build acceptance check failed (dataset protocol section 7)."""


class ReplayError(MoebenchError):
    """Track A formal-replay error: malformed score blocks, invalid replay
    parameters, or a replay/analysis artifact in an invalid state."""


class ExportError(MoebenchError):
    """Track B data-export error: invalid Megatron index layout, mismatched
    export inputs, or an immutable export artifact conflict."""


class BenchError(MoebenchError):
    """Track B experiment-bench error: invalid protocol/plan, telemetry
    schema violation, launcher state conflict, or failed preflight gate."""
