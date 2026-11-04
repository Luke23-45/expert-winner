# The negative control

The most important run in the study is the one where nothing is
supposed to happen. With capacity dropping disabled, requested and
admitted counts are identical by construction: nothing is dropped,
so the assignment the router made is the assignment the experts
received. The two controllers must then produce identical
trajectories for the same seed and data order.

If they do not match in that setting, something in the
instrumentation is wrong. Perhaps the requested counts are captured
after a transform that already changed them, or the admitted counts
come from a buffer that lags by one step, or the two runs differ in
some other hidden input. Whatever the cause, no result from the
capacity-limited settings can be trusted until the control passes.

The control is checked as an exact equality of trajectories, not
as a statistical similarity. Deterministic training with fixed
seeds and fixed data order should reproduce bit-for-bit behavior
up to floating-point nondeterminism in reductions, and the
comparison tolerance is set to accommodate only that. A control
that passes loosely would hide exactly the bugs it exists to catch.

Controls like this are cheap and unfashionable, which is why they
are often skipped. The discipline of this study is to run the
control first, on the smallest configuration that can exhibit the
effect, and to refuse to start the expensive runs until it passes.
That ordering is what the smoke run enforces mechanically.
