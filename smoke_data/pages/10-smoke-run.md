# What the smoke run checks

The smoke run uses a tiny local dataset, a small model
configuration, and a handful of steps, and it checks the wiring:
that commands are built correctly, that manifests are written and
verify, that telemetry flows from training into analysis, and that
the negative control holds. It is a checklist executed by a
computer, not a judgment call made by a researcher under time
pressure.

Each stage of the pipeline is checked by the next one. The
document build is checked by the split assignment, which is
checked by tokenization, which is checked by packing, which is
checked by export verification, which is checked by the protocol
acceptance checks. A break anywhere in that chain stops the run
loudly instead of producing a plausible-looking but wrong output.

The analyzer gets its own wiring check, separate from training.
Synthetic completed run directories are fed to the real analyzer,
which must accept them and report no violations. That check proves
the analysis step works; it says nothing about training outcomes,
and its synthetic inputs are labeled as such wherever they appear
so they can never be mistaken for results.

The smoke run is deliberately boring. It uses the same stages, the
same export code, and the same analysis code as the full run, with
only the dataset changed. If the smoke run passes and the full run
fails, the difference is in the data or the hardware, not in a
rewritten pipeline, and that narrowing is worth more than any
amount of cleverness in the smoke setup itself.
