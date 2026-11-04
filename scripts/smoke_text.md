# SMOKE DATA — NOT FineWeb, NOT research data
# This file is authored prose written only so the benchmark pipeline can run
# end to end on CPU without downloading anything. It must never be presented
# as corpus evidence, training data, or a measurement of any kind. The GPU
# runs use the pinned FineWeb build instead; see docs/smoke-cpu-run.md.
# The seeder skips this title block: every blank-line-separated paragraph
# below it becomes one smoke document.

In a mixture-of-experts model, each token is sent to a small number of
expert networks rather than to every parameter in the model. A router
decides which experts receive each token, and that decision is where
capacity enters the picture. Every expert can only accept a limited
number of tokens per batch, so when too many tokens choose the same
expert, some of them must be dropped or rerouted. The dropped tokens
still cost compute in the routing step, but they never reach the expert
that was asked for them.

The distinction at the center of this study is between the tokens that
were requested and the tokens that were actually admitted. Requested
counts describe the router's original choice, before any capacity limit
is applied. Admitted counts describe what survived after dropping. When
capacity is generous, the two counts agree. When capacity binds, they
diverge, and any controller that learns from counts will behave
differently depending on which version of the counts it sees.

A feedback controller adjusts a per-expert bias so that overloaded
experts become less attractive and underloaded experts become more
attractive over time. The update rule used here looks at the sign of
the difference between an expert's count and the average count, and
moves the bias by a small fixed step in the direction that balances
load. The rule is deliberately simple: it has no memory beyond the
bias itself, no second-order statistics, and no learned parameters.

If the controller reads requested counts, it reacts to demand as the
router expressed it, including demand that capacity could not serve.
If it reads admitted counts, it reacts only to the load that actually
landed, which is already shaped by the capacity limit. The research
question is whether that difference changes training in a way that
matters, and under which conditions the two controllers can be told
apart at all.

Capacity dropping is not a minor implementation detail. It changes the
effective batch composition for every expert, it interacts with the
order in which tokens are processed, and it creates a feedback loop
between routing decisions and load balancing. A token dropped in one
step does not simply vanish from the statistics: it affects the counts
that drive the next bias update, which affects the next routing
decision, and so on through training.

The negative control for this study is the case where capacity
dropping is disabled. With no dropping, requested and admitted counts
are identical by construction, so the two controllers must produce
identical trajectories for the same seed and data order. If they do
not match in that setting, something in the instrumentation is wrong,
and no result from the capacity-limited settings can be trusted.

Reproducibility is treated as a first-class requirement rather than a
courtesy. The dataset revision, the tokenizer revision, the data
order, the model initialization seed, and the exact command line are
all recorded in run manifests, so that any run can be reconstructed
from its manifest alone. A run whose inputs cannot be reconstructed
is not counted as evidence, however clean its loss curve looks.

The full study runs on graphics hardware because the model, the batch
size, and the step budget are far beyond what a laptop processor can
do in reasonable time. But every step before training, and every step
after training, can and should be checked on an ordinary processor
first. Data preparation, tokenization, packing, export, and analysis
are all deterministic CPU work, and a bug found there costs nothing
compared with a bug found after hours of paid accelerator time.

That is the purpose of the smoke run. It uses a tiny local text, a
small model configuration, and a handful of steps, and it checks the
wiring: that commands are built correctly, that manifests are written,
that telemetry flows from training into analysis, and that the
negative control holds. It says nothing about whether the research
claim is true. It says only that the machinery is ready to ask the
question properly.

The switch between smoke data and full data is deliberately boring.
The same pipeline stages run in the same order, the same export code
writes the same indexed format, and the same analysis code reads the
same run layout. Only the data root and the pinned revisions change.
If the smoke run passes and the full run fails, the difference is in
the data or the hardware, not in a rewritten pipeline, and that
narrowing is worth more than any amount of cleverness.

This paragraph exists to add vocabulary and length, the way real text
does. Real corpora are messy: they mix short sentences with long
ones, they repeat common words, they introduce rare words without
warning, and they contain names, numbers, and punctuation that a
tokenizer must handle without crashing. A smoke corpus that was only
ten identical sentences would prove far less than one that looks, in
its small way, like ordinary writing.

Finally, a note on cost. Accelerator time is billed by the second,
and debugging on a paid machine is the most expensive way to find a
bug that a free processor could have found. The discipline here is
simple: never start a paid run with an untested command, an
unverified dataset, or an analysis script that has never seen a
completed run directory. The smoke run is that discipline, made
executable.
