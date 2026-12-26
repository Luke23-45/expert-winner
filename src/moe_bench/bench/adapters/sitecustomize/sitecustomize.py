"""torchrun worker bootstrap for the pinned-revision adapter.

Put this directory on ``PYTHONPATH`` when launching torchrun (the launcher
composes the environment) so every worker imports this module at interpreter
start and installs the guarded adapter before Megatron training begins.
Nothing happens unless ``MOE_BENCH_EXPERIMENT=1`` is set, so the same
PYTHONPATH is inert for native runs.
"""

import os

if os.environ.get("MOE_BENCH_EXPERIMENT") == "1" and "LOCAL_RANK" in os.environ:
    # Only install inside spawned torchrun worker processes (LOCAL_RANK is set),
    # never inside the torchrun launcher parent process.
    from moe_bench.bench.adapters import megatron_62c063f2 as _adapter

    _adapter.install()
