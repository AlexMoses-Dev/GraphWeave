"""Check split isolation, shortcut controls and frozen cluster assignment."""

from collections import Counter

import networkx as nx
import numpy as np
import pytest

from graph_prototypes.clustering import assign, select_hierarchy
from graph_prototypes.data import generate_dataset
from graph_prototypes.domain import from_record
from graph_prototypes.io import fingerprint
from graph_prototypes.metrics import DescriptorSpace, compare_samples, graph_metrics


def test_generation_is_balanced_repeatable_and_disjoint(tmp_path, config):
    config = {**config, "split_counts": [4, 2, 2]}
    a = generate_dataset(config, tmp_path / "a.json")
    b = generate_dataset(config, tmp_path / "b.json")
    assert a["content_hash"] == b["content_hash"] == fingerprint(a["records"])
    assert len(a["records"]) == 24
    for family in ("community", "hub", "small_world"):
        for split, count in zip(
            ("train", "validation", "test"), config["split_counts"], strict=True
        ):
            assert (
                sum(r["family"] == family and r["split"] == split for r in a["records"])
                == count
            )
    graphs = [from_record(r) for r in a["records"]]
    for i, g in enumerate(graphs):
        assert all(not nx.is_isomorphic(g, h) for h in graphs[:i])


def test_undefined_metric_policy_and_training_scaling():
    empty = graph_metrics(nx.empty_graph(5))
    assert empty["modularity"] is None
    assert np.isnan(empty["descriptor"][-1])
    train = np.stack(
        [
            graph_metrics(nx.path_graph(5))["descriptor"],
            graph_metrics(nx.complete_graph(5))["descriptor"],
        ]
    )
    space = DescriptorSpace().fit(train)
    mean = space.mean.copy()
    assert np.isfinite(space.transform(empty["descriptor"])).all()
    np.testing.assert_array_equal(space.mean, mean)
    assert compare_samples([empty], [], space)["status"] == "no_held_out_members"


def test_clustering_and_held_out_assignment(config):
    rng = np.random.default_rng(1)
    x = np.r_[rng.normal(-4, 0.1, (15, 3)), rng.normal(4, 0.1, (15, 3))]
    result = select_hierarchy(x, config, seed=1)
    assert len(result["centers"]) == 2
    assignments = assign(np.array([[-4, -4, -4], [4, 4, 4]]), result["centers"])
    assert assignments[0] != assignments[1]
    assert result["training_reassignment_disagreement"] == 0


def test_collapsed_latents_reported(config):
    result = select_hierarchy(np.ones((10, 3)), config)
    assert result["status"] == "collapsed"
    assert len(result["centers"]) == 1


def test_family_size_and_edge_counts_match_exactly_in_each_split(tmp_path, config):
    from graph_prototypes.metrics import confounder_audit

    dataset = generate_dataset(
        {**config, "split_counts": [12, 6, 6]}, tmp_path / "matched.json"
    )
    records = dataset["records"]
    for split in ("train", "validation", "test"):
        histograms = [
            Counter(
                (r["n"], len(r["edges"]))
                for r in records
                if r["split"] == split and r["family"] == family
            )
            for family in ("community", "hub", "small_world")
        ]
        assert histograms[0] == histograms[1] == histograms[2]
    audit = confounder_audit(records)
    assert audit["validation_balanced_accuracy_size_density"] == pytest.approx(1 / 3)
    assert not audit["shortcut_flag"]
