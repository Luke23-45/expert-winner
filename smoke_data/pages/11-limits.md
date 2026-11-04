# What smoke cannot prove

A passing smoke run does not prove the research claim. The corpus
is a few thousand words of authored prose, the model is tiny, and
the step count is a handful. No loss curve from such a run says
anything about whether requested feedback beats admitted feedback
on real data at scale, and anyone quoting a smoke loss as evidence
is misreading what the run is for.

Smoke also cannot prove that training works. The pipeline, the
export format, and the analysis wiring all run on an ordinary
processor, but the training itself needs accelerators, a framework
checkout, and a distributed runtime that no CPU check can
substitute for. The GPU smoke command exists precisely to cover
that gap, with mock data first and real smoke data second.

The smoke tokenizer is another limit. A word-level vocabulary of a
few hundred words is not a byte-pair vocabulary of tens of
thousands, and token counts from one cannot be compared with
token counts from the other. Smoke token totals validate the
mechanics of packing and export, not the token budget of the paper
run, which must be computed with the real tokenizer.

Finally, smoke cannot prove that the full dataset is correct. The
FineWeb build has its own pinning, its own acquisition checks, and
its own scale, and none of those are exercised by a local corpus.
Smoke de-risks the machinery; the full build still needs its own
verification, and the two verifications are complementary rather
than interchangeable.
