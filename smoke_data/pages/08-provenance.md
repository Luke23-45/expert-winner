# Provenance and reproducibility

Every run in this study records its inputs in a manifest: the
dataset revision, the tokenizer revision, the data order, the model
initialization seed, the exact command line, and the code version
that produced it. The manifest is written by the tooling, not by
hand, so it cannot be edited after the fact without breaking the
hash chain that downstream checks verify.

Reproducibility here means reconstruction, not rerunning and
hoping. Given a run manifest, another researcher should be able to
rebuild the exact dataset, retokenize it to the same token stream,
and relaunch the same command. If any input cannot be
reconstructed — a moving branch instead of a pinned commit, a
tokenizer file without a recorded hash — the run is not counted as
evidence, however clean its loss curve looks.

Immutability is the mechanism that makes provenance trustworthy.
Once a build directory or an export prefix is written, it is never
modified in place. A new input means a new build with a new
identity, and the old build remains available for comparison. That
rule costs disk space and saves arguments about which version of
the data a result actually used.

The same discipline applies to the smoke data itself. Its pages
are pinned by content hash, its tokenizer by vocab hash, and any
change to either requires an explicit re-pin that is itself a
reviewed change. A smoke corpus that silently changed between runs
would be worse than no smoke corpus at all, because it would
launder unreproducible results through a process that claims to
guarantee reproducibility.
