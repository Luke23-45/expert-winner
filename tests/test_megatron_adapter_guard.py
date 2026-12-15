"""CPU tests for the adapter skipped-step bias rollback guard.

Megatron finalizes grads (adapter updates expert bias) before the
optimizer checks fp16 overflow. On a skipped step weights do not move,
so the staged bias update must roll back and its telemetry row must be
discarded; on a successful step both commit exactly once.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(
    0, str(Path(__file__).resolve().parent.parent / "experiments" / "megatron_feedback")
)

import adapter


def _stage(module, snapshot, row):
    adapter._PENDING_BIAS.append(
        {"module": module, "snapshot": snapshot, "row": row}
    )


def setup_function():
    adapter._PENDING_BIAS.clear()
    adapter._SKIPPED_ROLLBACKS = 0


def test_skipped_step_rolls_back_bias_and_discards_telemetry():
    module = SimpleNamespace(
        expert_bias=torch.tensor([0.001, -0.001]),
        _cf_pending_rows=[],
        _cf_update_step=3,
    )
    _stage(module, torch.tensor([0.0, 0.0]), {"step": 4})
    resolved = adapter._resolve_pending_bias(update_successful=False)
    assert resolved == 1
    assert torch.equal(module.expert_bias, torch.tensor([0.0, 0.0]))
    assert module._cf_pending_rows == []
    assert module._cf_update_step == 3
    assert adapter._PENDING_BIAS == []
    assert adapter._SKIPPED_ROLLBACKS == 1


def test_successful_step_commits_bias_telemetry_and_counter():
    module = SimpleNamespace(
        expert_bias=torch.tensor([0.001, -0.001]),
        _cf_pending_rows=[],
        _cf_update_step=3,
    )
    _stage(module, torch.tensor([0.0, 0.0]), {"step": 4})
    resolved = adapter._resolve_pending_bias(update_successful=True)
    assert resolved == 1
    assert torch.equal(module.expert_bias, torch.tensor([0.001, -0.001]))
    assert module._cf_pending_rows == [{"step": 4}]
    assert module._cf_update_step == 4
    assert adapter._SKIPPED_ROLLBACKS == 0


def test_resolve_with_nothing_pending_is_noop():
    assert adapter._resolve_pending_bias(update_successful=True) == 0
    assert adapter._resolve_pending_bias(update_successful=False) == 0
    assert adapter._SKIPPED_ROLLBACKS == 0
