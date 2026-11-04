# The feedback controller

The controller studied here adjusts one bias value per expert. At
each step it compares an expert's count with the average count
across experts and moves the bias by a small fixed step: down when
the expert is overloaded, up when it is underloaded. The step size
is deliberately tiny, so the bias changes slowly compared with the
router's own learning.

The update rule uses only the sign of the difference, not its size.
An expert that is overloaded by one token and an expert overloaded
by a hundred both receive the same downward step. That choice makes
the controller robust to outliers but also slow to react to large
imbalances, and the trade-off is part of what the study measures.

Because the bias feeds back into the router scores, the controller
and the router form a closed loop. The bias changes the scores, the
scores change the assignments, the assignments change the counts,
and the counts change the bias again. Closed loops can oscillate,
settle, or drift, and which behavior appears depends on the step
size, the capacity, and which count vector is fed back.

The controller has no memory beyond the bias itself. It keeps no
running averages, no second-order statistics, and no learned
parameters of its own. That simplicity is intentional: with so
little state, any difference between two controller variants must
come from the feedback signal itself, not from hidden machinery.
