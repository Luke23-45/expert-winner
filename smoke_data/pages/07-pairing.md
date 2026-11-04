# Pairing and fair comparison

A comparison between two controllers is only fair if everything
else is held fixed. The study pairs runs by seed: for each seed,
the requested-feedback run and the admitted-feedback run start
from the same initialization, see the same data in the same order,
and train for the same number of tokens. Any difference in outcome
is then attributable to the feedback signal, not to luck.

Pairing by seed is stronger than comparing group averages. Averages
can hide the fact that one controller wins on some seeds and loses
on others, and with a small number of seeds the average is noisy
anyway. Paired differences, seed by seed, expose both the typical
effect and its variability, which is what a careful reader needs.

The token budget is the other half of fairness. Comparing two runs
at different amounts of training proves nothing, because more
training usually helps regardless of method. The primary outcome
is therefore measured at a fixed seen-token budget, and the budget
itself is frozen before any treatment run starts, so it cannot be
adjusted after seeing which controller is ahead.

Baselines complete the design. A run with no balancing at all shows
what happens when the router is left alone, and a run with the
standard auxiliary load-balancing loss shows what the field's
default tool achieves. The new controllers must beat those, not
just each other, before any claim about them is worth making.
