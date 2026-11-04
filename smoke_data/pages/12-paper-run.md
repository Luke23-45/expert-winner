# From smoke to the paper run

The switch from smoke data to full data is designed to be boring.
The same pipeline stages run in the same order, the same export
code writes the same indexed format, and the same analysis code
reads the same run layout. Only the dataset selection changes:
one name on the command line, and every downstream input resolves
to the other dataset's pinned revisions and prefixes.

That boringness is the point. If the two paths shared only their
name, a failure in the full run could come from anywhere, and
debugging it would mean re-verifying the whole pipeline under
paid time pressure. Because they share the code and differ only in
inputs, a full-run failure narrows immediately to the data, the
hardware, or the scale — and each of those has its own check.

The paper run adds what smoke deliberately omits: the pinned
FineWeb snapshot, the byte-pair tokenizer, the full model
dimensions, the frozen token budget, and the complete bench matrix
including the primary stress cell. None of those are smoke
concerns, and none of them should be tested for the first time on
a paid machine either: each has a CPU-side verification, from
source resolution through export verification to plan review.

The order of operations is therefore fixed. Smoke first, until
every check passes. Then a single pilot cell on the accelerator,
until its outputs survive every check. Then the full matrix. Any
proposal to skip a step is a proposal to spend money finding a bug
that the skipped step was designed to catch for free.
