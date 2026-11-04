"""Acceptance checks over the offline fixture build."""

from __future__ import annotations

import dataclasses

import pytest

from moe_bench.data import checks, jsonlio, paths
from moe_bench.data.errors import BuildStateError
from tests.conftest import FakeTokenizer, build_fake_dataset


@pytest.fixture(scope="module")
def completed(settings, tmp_path_factory):
    root = tmp_path_factory.mktemp("checks")
    from moe_bench.data import pipeline

    dataset = build_fake_dataset(
        root,
        settings,
        extra_rows={
            "sample/10BT/000_00000.parquet": [
                (f"chk-a-{i:02d}", f"check filler alpha {i}", 10 + i) for i in range(10)
            ],
            "sample/10BT/000_00001.parquet": [
                (f"chk-b-{i:02d}", f"check filler beta {i}", 12 + i) for i in range(10)
            ],
        },
    )
    pipeline.stage_build_documents(settings, dataset)
    pipeline.stage_assign_splits(settings, dataset)
    pipeline.stage_tokenize(settings, dataset, tokenizer=FakeTokenizer())
    pipeline.stage_build_order(settings, dataset, 17)
    pipeline.stage_pack(settings, dataset, 17)
    return settings, dataset


def test_all_applicable_checks_pass(completed):
    settings, dataset = completed
    results = checks.run_checks(settings, dataset)
    by_name = {result.name: result for result in results}
    passed, failed, skipped = checks.summarize(results)
    assert failed == 0
    assert skipped == 1  # token budget null
    assert by_name["token_budget_supplied"].status == checks.SKIPPED
    for name in (
        "source_files_verified",
        "build_identity_reproducible",
        "documents_identity",
        "splits_disjoint_and_audited",
        "tokenizer_identity",
        "packing_integrity",
        "paired_orders_consistent",
        "eval_disjoint_from_train",
    ):
        assert by_name[name].status == checks.PASS, (name, by_name[name].detail)


def test_budgeted_settings_pass_the_budget_check(completed):
    settings, dataset = completed
    budgeted = dataclasses.replace(
        settings,
        data=dataclasses.replace(settings.data, token_budget=50),
    )
    results = checks.run_checks(budgeted, dataset)
    by_name = {result.name: result for result in results}
    assert by_name["token_budget_supplied"].status == checks.PASS, (
        by_name["token_budget_supplied"].detail
    )
    passed, failed, _skipped = checks.summarize(results)
    assert failed == 0


def test_corrupted_shard_fails_source_check(completed):
    settings, dataset = completed
    shard = paths.raw_dir(dataset) / "sample/10BT/000_00000.parquet"
    original = shard.read_bytes()
    corrupted = original[:-1] + bytes([original[-1] ^ 0xFF])
    shard.write_bytes(corrupted)
    try:
        results = checks.run_checks(settings, dataset)
        by_name = {result.name: result for result in results}
        assert by_name["source_files_verified"].status == checks.FAIL
    finally:
        shard.write_bytes(original)


def test_tampered_build_identity_fails(completed):
    settings, dataset = completed
    build_dir = next((dataset / paths.BUILDS_DIR_NAME).iterdir())
    identity_path = build_dir / "build_identity.json"
    payload = jsonlio.read_json(identity_path)
    payload["rules"]["sequence_length"] = 999
    jsonlio.write_json_atomic(identity_path, payload)
    try:
        with pytest.raises(BuildStateError):
            # ensure_build_dir itself refuses the tampered directory...
            from moe_bench.data.pipeline import ensure_build_dir

            ensure_build_dir(settings, dataset)
        results = checks.run_checks(settings, dataset)
        by_name = {result.name: result for result in results}
        assert by_name["build_identity_reproducible"].status == checks.FAIL
    finally:
        payload["rules"]["sequence_length"] = 8
        jsonlio.write_json_atomic(identity_path, payload)


def test_raise_on_failure_reports_failures(completed):
    settings, dataset = completed
    results = checks.run_checks(settings, dataset)
    # raise_on_failure returns None on success; pinning the return beats
    # "must not raise", and the no-failure path is now explicit.
    assert all(result.status != checks.FAIL for result in results)
    assert checks.raise_on_failure(results) is None


def test_verify_is_read_only_and_never_creates_a_build(settings, tmp_path):
    """`data verify` must not mutate the tree it verifies."""
    from moe_bench.data import pipeline as data_pipeline

    dataset = build_fake_dataset(tmp_path, settings)
    # Source identity, acquisition, and tokenizer exist; no build has run.
    results = checks.run_checks(settings, dataset)
    by_name = {result.name: result for result in results}
    assert by_name["build_identity_reproducible"].status == checks.SKIPPED
    assert by_name["build_identity_reproducible"].detail.startswith("no build")
    assert not (dataset / "builds").exists()  # nothing was created
    assert data_pipeline.find_build_dirs(dataset) == []


def test_budget_check_fails_when_no_packing_covers_budget(completed):
    settings, dataset = completed
    budgeted = dataclasses.replace(
        settings,
        data=dataclasses.replace(settings.data, token_budget=10**9),
    )
    results = checks.run_checks(budgeted, dataset)
    by_name = {result.name: result for result in results}
    # FAIL path of the same check the budgeted test covers for PASS:
    # no train packing reaches a billion tokens.
    assert by_name["token_budget_supplied"].status == checks.FAIL
    assert "1000000000" in by_name["token_budget_supplied"].detail
