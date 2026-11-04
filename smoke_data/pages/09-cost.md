# The cost of accelerator time

Accelerator time is billed by the second, and debugging on a paid
machine is the most expensive way to find a bug that a free
processor could have found. A command that fails after an hour of
setup, a dataset that turns out to be misaligned, or an analysis
script that has never seen a completed run directory all waste the
same resource: paid seconds that cannot be recovered.

The discipline that follows from that fact is simple to state and
hard to keep: never start a paid run with an untested command, an
unverified dataset, or an analysis script that has never processed
a real run directory. Every one of those can be checked on an
ordinary processor first, and the checks are deterministic, so
passing them once means passing them every time until an input
changes.

Cost also shapes what not to do. Sweeping a large grid of settings
on accelerators before the wiring is verified multiplies the waste:
each cell of the grid pays the setup cost and the debugging cost
separately. The correct order is wiring first on the smallest
configuration, then a single pilot cell, then the full matrix only
when the pilot's outputs survive every check.

None of this is about being frugal for its own sake. It is about
spending the paid budget on the question the study exists to
answer, rather than on discovering that a file path was wrong.
The smoke run is that discipline made executable: a command that
must pass before money is spent, not a suggestion to be careful.
