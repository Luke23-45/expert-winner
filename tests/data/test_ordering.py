"""Per-seed document order."""

from __future__ import annotations

import hashlib

import pytest

from moe_bench.data import hashing, jsonlio, paths, pipeline
from tests.conftest import build_fake_dataset


@pytest.fixture(scope="module")
def ordered(settings, tmp_path_factory):
    root = tmp_path_factory.mktemp("order")
    dataset = build_fake_dataset(root, settings)
    pipeline.stage_build_documents(settings, dataset)
    pipeline.stage_assign_splits(settings, dataset)
    manifests = {
        seed: pipeline.stage_build_order(settings, dataset, seed) for seed in (17, 18)
    }
    build_dir = next((dataset / paths.BUILDS_DIR_NAME).iterdir())
    return dataset, build_dir, manifests


def test_order_matches_independent_rule(ordered, settings):
    dataset, build_dir, manifests = ordered
    assignment = {
        row["document_id"]: row["split"]
        for row in jsonlio.iter_jsonl(build_dir / paths.SPLIT_ASSIGNMENT_FILENAME)
    }
    train_ids = [d for d, s in assignment.items() if s == "train"]
    for seed, manifest in manifests.items():
        assert manifest.document_count == len(train_ids)
        ordered_ids = [
            row["document_id"]
            for row in jsonlio.iter_jsonl(build_dir / manifest.order_file)
        ]
        expected = sorted(
            train_ids,
            key=lambda d: (
                hashlib.sha256(
                    (
                        settings.data.salts.order
                        + "\x00"
                        + str(seed)
                        + "\x00"
                        + d
                    ).encode("utf-8")
                ).digest(),
                d,
            ),
        )
        assert ordered_ids == expected


def test_ranks_are_contiguous(ordered):
    dataset, build_dir, manifests = ordered
    for seed, manifest in manifests.items():
        ranks = [
            row["rank"] for row in jsonlio.iter_jsonl(build_dir / manifest.order_file)
        ]
        assert ranks == list(range(len(ranks)))


def test_seeds_share_documents_but_may_reorder(ordered):
    dataset, build_dir, manifests = ordered
    sets = {
        seed: frozenset(
            row["document_id"]
            for row in jsonlio.iter_jsonl(build_dir / manifest.order_file)
        )
        for seed, manifest in manifests.items()
    }
    first = next(iter(sets.values()))
    for seed, id_set in sets.items():
        assert id_set == first
    # The old test never asserted the "may reorder" half. For this fixture
    # (7 train documents, seeds 17 vs 18) the orders do differ; pin that.
    orders = {
        seed: [
            row["document_id"]
            for row in jsonlio.iter_jsonl(build_dir / manifest.order_file)
        ]
        for seed, manifest in manifests.items()
    }
    order_lists = list(orders.values())
    assert len(order_lists) == 2
    assert order_lists[0] != order_lists[1]
