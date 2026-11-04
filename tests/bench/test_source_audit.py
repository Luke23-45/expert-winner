"""Gate-1 source audit against fixture checkouts."""

from __future__ import annotations

import pytest

from moe_bench.bench.adapters.source_audit import (
    SOURCE_ANCHORS,
    SourceAnchor,
    audit_pinned_source,
    gate_audit,
)
from moe_bench.data.errors import BenchError


def test_audit_passes_on_a_well_anchored_tree(tmp_path):
    for anchor in SOURCE_ANCHORS:
        target = tmp_path / anchor.relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\n".join(anchor.required_substrings) + "\n", encoding="utf-8")
    results = audit_pinned_source(tmp_path)
    gate_audit(results)  # must not raise
    assert all(result.passed for result in results)


def test_audit_fails_and_names_the_missing_anchors(tmp_path):
    for anchor in SOURCE_ANCHORS:
        target = tmp_path / anchor.relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        # Write all but one anchor substring. Drop the LONGEST: a shorter
        # substring may be contained in a longer one (e.g. 'expert_bias'
        # inside '_update_router_expert_bias'), so dropping the last
        # substring would leave it present and the audit would rightly pass.
        drop = max(
            range(len(anchor.required_substrings)),
            key=lambda i: len(anchor.required_substrings[i]),
        )
        kept = [
            s for i, s in enumerate(anchor.required_substrings) if i != drop
        ]
        target.write_text("\n".join(kept) + "\n", encoding="utf-8")
    results = audit_pinned_source(tmp_path)
    with pytest.raises(BenchError, match="audit failed"):
        gate_audit(results)
    for result in results:
        assert not result.passed
        # Every file is missing exactly one anchor (the dropped substring);
        # bare truthiness would also pass if a drop broke several anchors.
        assert len(result.missing) == 1


def test_audit_fails_on_a_missing_file(tmp_path):
    (tmp_path / "megatron").mkdir()
    results = audit_pinned_source(tmp_path)
    assert any("<file missing>" in result.missing for result in results)
    with pytest.raises(BenchError):
        gate_audit(results)


def test_audit_requires_the_checkout_root(tmp_path):
    with pytest.raises(BenchError, match="does not exist"):
        audit_pinned_source(tmp_path / "nowhere")


def test_custom_anchor_set(tmp_path):
    anchor = SourceAnchor(
        "custom.py", ("EXPECTED_MARKER",), "fixture-specific anchor"
    )
    (tmp_path / "custom.py").write_text("EXPECTED_MARKER = True\n", encoding="utf-8")
    results = audit_pinned_source(tmp_path, anchors=[anchor])
    gate_audit(results)
