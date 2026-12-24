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

Boundary note: telemetry rows are emitted for every wired arm (M0-M4, M6)
at the expert-bias update boundary. M0/M1 carry zero-init expert bias as
measurement-only state (never updated, adapter raises if nonzero):
without it the pinned router provisions no bias/count buffers and no
telemetry rows would be staged, while an exact zero bias cannot change
Top-K selection or mixture weights. See launch_builder.EXPERT_BIAS_ARMS
for the full decision record.
"""
