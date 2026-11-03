"""Clean-room adapter hooks for the pinned Megatron revision.

Package layout (benchmark protocol section 13: "one explicit adapter for one
pinned Megatron revision"):

* ``megatron_62c063f2.py`` — the adapter; its module name carries the pinned
  commit SHA. A different Megatron revision gets a NEW adapter module, never
  an edit to this one.
* ``patch.py`` — verify/apply the single recorded compatibility patch.
* ``source_audit.py`` — Gate-1 structural assertions against the checkout.
* ``sitecustomize/sitecustomize.py`` — the torchrun bootstrap placed on
  PYTHONPATH so every worker installs the guarded adapter at interpreter
  start.

Boundary note: telemetry rows are emitted only by the controller arms (M2
admitted / M3 requested), because the layer×update record is defined at the
expert-bias update boundary those arms own. The M0/M1 arms run the native
stack unchanged; their behavior is read from the training logs, and
mechanism prevalence (H1) is measured by Track A and the controller-arm
telemetry.
"""
