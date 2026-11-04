# Requested and admitted counts

Two count vectors describe every routing step. The requested counts
record how many tokens the router assigned to each expert before any
capacity limit is applied. The admitted counts record how many
tokens actually arrived at each expert after dropping. The two
vectors agree when capacity is generous and diverge when it binds.

The difference between them is not noise. It is the exact footprint
of the capacity limit on that step: the requested vector shows
demand as the router expressed it, and the admitted vector shows
load as the hardware experienced it. A controller that reads one
instead of the other is learning from a different measurement of
the same event.

Recording both vectors requires care about where they are captured.
The requested counts must be taken before the capacity transform
runs, because after the transform the original assignment is gone.
The admitted counts are what the framework already accumulates for
its own bookkeeping, so they cost nothing extra to observe.

A subtle point is that the two vectors obey different constraints.
Admitted counts can never exceed capacity per expert, by
construction. Requested counts have no such bound, so they can
exceed capacity by any amount when an expert is popular. Any
analysis that mixes the two vectors without tracking which is which
will draw conclusions about a quantity that was never measured.
