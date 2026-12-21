"""Check permutation invariance, graph boundaries and sampling."""

import networkx as nx
import numpy as np
import pytest
import torch

from graph_prototypes.domain import (
    DomainSchema,
    from_record,
    require_supported,
    to_record,
    validate_graph,
)
from graph_prototypes.model import DenseGraphVAE, batch_graphs, sample_adjacencies


@pytest.mark.parametrize(
    "graph",
    [
        nx.empty_graph(7),
        nx.cycle_graph(8),
        nx.path_graph(9),
        nx.disjoint_union(nx.path_graph(5), nx.empty_graph(3)),
    ],
)
def test_encoding_invariant_to_node_order_and_batch_padding(graph, config):
    model = DenseGraphVAE(config).eval()
    record = to_record(graph)
    a, n = batch_graphs([record], 50, torch.device("cpu"))
    expected = model.encode(a, n)[0]
    permutation = np.random.default_rng(4).permutation(len(graph))
    permuted = a.clone()
    permuted[0, : len(graph), : len(graph)] = a[0, permutation][:, permutation]
    torch.testing.assert_close(
        model.encode(permuted, n)[0], expected, atol=2e-5, rtol=2e-5
    )
    batch, counts = batch_graphs(
        [record, to_record(nx.path_graph(50))], 50, torch.device("cpu")
    )
    torch.testing.assert_close(
        model.encode(batch, counts)[0][:1], expected, atol=2e-5, rtol=2e-5
    )


def test_sampling_preserves_count_symmetry_and_isolates():
    probability = np.zeros((20, 20))
    samples = sample_adjacencies(probability, 3, 17)
    assert all(s.shape == (20, 20) and not s.any() for s in samples)
    probability[:] = 0.5
    one = sample_adjacencies(probability, 3, 17)
    two = sample_adjacencies(probability, 3, 17)
    for a, b in zip(one, two, strict=True):
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a, a.T)
        assert not np.diag(a).any()


@pytest.mark.parametrize(
    "field", ["directed", "weighted", "self_loops", "parallel_edges"]
)
def test_unsupported_schema_is_explicit(field):
    with pytest.raises(ValueError, match=field):
        require_supported(DomainSchema(**{field: True}))


def test_reject_attributes_and_bad_records():
    graph = nx.path_graph(4)
    graph.edges[0, 1]["weight"] = 0
    with pytest.raises(ValueError, match="attributes"):
        validate_graph(graph)
    for record in ({"n": 3, "edges": [[0, 3]]}, {"n": 3, "edges": [[0, 1], [1, 0]]}):
        with pytest.raises(ValueError):
            from_record(record)


def test_decoder_uses_requested_count(config):
    model = DenseGraphVAE(config)
    z = torch.zeros(1, config["latent"])
    assert model.decode(z, torch.tensor([20])).shape == (1, 50, 50)
    with pytest.raises(ValueError):
        model.decode(z, torch.tensor([51]))
