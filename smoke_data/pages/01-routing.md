# Routing in a mixture of experts

In a mixture-of-experts model, each token is sent to a small number of
expert networks rather than to every parameter in the model. The
router is the component that makes that choice, and its decisions
shape everything downstream: which experts receive training signal,
which ones sit idle, and how the total compute budget is spent.

A typical router scores every expert for a given token and keeps the
top few scores, often just two. The scores come from a small learned
projection, and the selection is discrete: a token either goes to an
expert or it does not. That discreteness is what makes routing hard
to reason about, because tiny changes in scores can flip assignments
for many tokens at once.

Load balancing is the router's second job, after choosing good
experts. If one expert is popular, it receives far more tokens than
the others, and the model wastes capacity on an overloaded expert
while the rest are underused. A balancing mechanism nudges the
router toward a more even spread without overriding its preferences
entirely.

The study at the center of this corpus asks what happens when the
balancing signal itself is distorted by capacity limits. The router
chooses, capacity drops some of those choices, and the controller
learns from whatever counts survive. Whether it learns from the
original choices or the surviving ones turns out to matter.
