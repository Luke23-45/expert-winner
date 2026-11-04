# Capacity and dropping

Every expert can only accept a limited number of tokens per batch.
That limit is called the capacity, and it is usually expressed as a
multiple of the average load: a capacity factor of one means each
expert accepts exactly its fair share, while a larger factor leaves
some slack for popular experts.

When too many tokens choose the same expert, the excess must go
somewhere. The framework drops them: they do not reach the expert,
they do not contribute to its output, and they do not receive
gradient from that expert's computation. Dropping is not free,
either, because the routing work for those tokens has already been
done before the drop decision is made.

The drop policy decides which tokens survive when an expert is
oversubscribed. The policy used here orders tokens by their router
probability and keeps the highest-probability ones, so the tokens
that the router wanted most are the ones most likely to be admitted.
Other policies exist, but the choice of policy changes the meaning
of the admitted counts, which is why the protocol pins it.

Capacity interacts with batch composition in ways that are easy to
underestimate. A batch with a skewed topic distribution overloads
different experts than a balanced batch, so the same capacity factor
produces different drop rates on different data. Any comparison of
controllers must therefore hold the data order fixed, or the drop
rates themselves become an uncontrolled variable.
