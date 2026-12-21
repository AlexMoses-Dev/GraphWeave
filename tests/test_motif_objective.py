"""Validate motif expectations against enumerated graphs."""

from itertools import product

import networkx as nx
import pytest
import torch

from graph_prototypes.domain import to_record
from graph_prototypes.model import DenseGraphVAE
from graph_prototypes.motif_objective import (
    fidelity_terms,
    motif_statistics,
    validate_weights,
    weighted_terms,
)
from graph_prototypes.training import evaluate_reconstruction


def test_expected_triangles_and_wedges_match_exact_bernoulli_enumeration():
    edges = [(0, 1), (0, 2), (1, 2)]
    weights = [0.2, 0.3, 0.4]
    p = torch.zeros(1, 3, 3, dtype=torch.float64)
    for (a, b), weight in zip(edges, weights):
        p[0, a, b] = p[0, b, a] = weight
    triangles = wedges = 0
    for bits in product((0, 1), repeat=3):
        graph = nx.Graph()
        graph.add_nodes_from(range(3))
        probability = 1
        for bit, edge, weight in zip(bits, edges, weights):
            probability *= weight if bit else 1 - weight
            if bit:
                graph.add_edge(*edge)
        triangles += probability * sum(nx.triangles(graph).values()) / 3
        wedges += probability * sum(d * (d - 1) / 2 for _, d in graph.degree())
    actual = motif_statistics(p, torch.tensor([3]))
    assert actual["triangles"].item() == pytest.approx(triangles)
    assert actual["expected_wedges"].item() == pytest.approx(wedges)
    assert actual["closure"].item() == pytest.approx(3 * triangles / wedges)
    # Ratio of expectations differs from expected sampled transitivity.
    assert actual["closure"].item() != pytest.approx(triangles)


def test_statistics_match_deterministic_graphs_and_zero_wedge_cases():
    graphs = [
        nx.empty_graph(1),
        nx.path_graph(4),
        nx.complete_graph(4),
        nx.star_graph(3),
    ]
    for graph in graphs:
        adj = torch.tensor(nx.to_numpy_array(graph)[None], dtype=torch.float64)
        result = motif_statistics(adj, torch.tensor([len(graph)]))
        assert result["triangles"].item() == pytest.approx(
            sum(nx.triangles(graph).values()) / 3
        )
        assert result["closure"].item() == pytest.approx(nx.transitivity(graph))


def test_fidelity_is_permutation_invariant_and_padding_has_no_gradient():
    torch.random.default_generator.manual_seed(1)
    logits = torch.randn(1, 7, 7, dtype=torch.float64, requires_grad=True)
    adj = torch.zeros_like(logits)
    adj[0, :4, :4] = torch.tensor(nx.to_numpy_array(nx.path_graph(4)))
    counts = torch.tensor([4])
    terms = fidelity_terms(logits, adj, counts)
    permutation = torch.tensor([2, 0, 3, 1, 4, 5, 6])
    altered = fidelity_terms(logits[:, permutation][:, :, permutation], adj, counts)
    for key in terms:
        torch.testing.assert_close(terms[key], altered[key])
    total = weighted_terms(
        terms, {"density": 0.1, "degree": 0.1, "triangles": 0.05, "closure": 0.1}
    ).sum()
    total.backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[0, :4, :4].abs().sum() > 0
    assert logits.grad[0, 4:, :].abs().sum() == 0
    assert logits.grad[0, :, 4:].abs().sum() == 0


def test_motif_gradient_matches_finite_differences():
    raw = torch.tensor(
        [[[0.0, 0.1, 0.6], [0.1, 0.0, -0.2], [0.6, -0.2, 0.0]]],
        dtype=torch.float64,
        requires_grad=True,
    )
    target = torch.tensor(
        nx.to_numpy_array(nx.path_graph(3))[None], dtype=torch.float64
    )

    def objective(value):
        return weighted_terms(
            fidelity_terms(value, target, torch.tensor([3])),
            {"triangles": 0.05, "closure": 0.1},
        ).sum()

    assert torch.autograd.gradcheck(objective, (raw,), eps=1e-6, atol=1e-5)


def test_common_validation_criterion_is_independent_of_training_weights(config):
    common = {"density": 0.1, "degree": 0.1, "triangles": 0.05, "closure": 0.1}
    settings = {**config, "selection_motif_weights": common}
    model = DenseGraphVAE(settings)
    records = [to_record(nx.cycle_graph(6))]
    control = evaluate_reconstruction(
        model, records, {**settings, "motif_weights": {}}, torch.device("cpu"), 17
    )
    treatment = evaluate_reconstruction(
        model, records, {**settings, "motif_weights": common}, torch.device("cpu"), 17
    )
    assert control["selection_score"] == treatment["selection_score"]
    assert control["selection_score"] == pytest.approx(
        control["mean_edge_bce"]
        + sum(common[k] * v for k, v in control["motif_terms"].items())
    )


@pytest.mark.parametrize(
    "weights", [{"unknown": 1}, {"triangles": -1}, {"closure": float("nan")}]
)
def test_invalid_weights_rejected(weights):
    with pytest.raises(ValueError):
        validate_weights(weights)


def test_checkpoint_selection_uses_common_structural_score(
    config, tmp_path, monkeypatch
):
    from graph_prototypes import training

    config = {
        **config,
        "max_nodes": 6,
        "epochs": 2,
        "warmup": 0,
        "batch_size": 2,
        "selection_motif_weights": {"triangles": 0.05},
    }
    calls = []

    def validation(*args, **kwargs):
        epoch = len(calls)
        calls.append(epoch)
        return {
            "mean_bce": 10.0 - epoch,
            "mean_edge_bce": 0.5 - 0.1 * epoch,
            "selection_score": 1.0 + epoch,
            "motif_terms": {
                "density": 0.0,
                "degree": 0.0,
                "triangles": 0.0,
                "closure": 0.0,
            },
            "kl_per_dimension": [0.0] * config["latent"],
            "matching_seconds": 0.0,
        }

    monkeypatch.setattr(training, "evaluate_reconstruction", validation)
    records = [
        to_record(nx.path_graph(5), split="train"),
        to_record(nx.cycle_graph(6), split="validation"),
    ]
    training.train_model(records, config, "vae", 11, torch.device("cpu"), tmp_path)
    saved = torch.load(tmp_path / "best.pt", map_location="cpu", weights_only=True)
    assert saved["epoch"] == 0  # Epoch 1 had better BCE, but a worse structural score.
