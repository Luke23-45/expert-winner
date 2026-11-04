# Local and global scope

In a distributed run, each worker sees only its own tokens, so each
worker computes its own local count vector. The question is how
those local vectors become one controller update. The two scopes in
this study answer it differently, and the difference is a real
experimental factor, not an implementation detail.

Global scope reduces the count vectors across workers first and
then applies the sign update once to the reduced vector. Every
worker ends up with the same update because every worker started
from the same reduced counts. The cost is one communication step
per update, which is small compared with the gradient
communication that training already performs.

Local scope applies the sign update on each worker's local counts
and then averages the resulting update directions. The averaged
direction keeps the replicated bias state synchronized across
workers, but it is not the same as the update from the reduced
counts: the sign of an average is not the average of the signs.
That distinction is exactly why the two scopes are compared
separately instead of being treated as interchangeable.

The scope choice interacts with capacity because dropping happens
per worker before any reduction. A token dropped on one worker
never appears in that worker's admitted counts, so the local and
global admitted vectors can already differ before the scope rule
is even applied. The protocol therefore records the scope alongside
every run, and no result is reported without it.
