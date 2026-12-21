"""Compare approximate matching with known optima and verify gradients."""

import networkx as nx
import numpy as np
import torch

from graph_prototypes.domain import to_record
from graph_prototypes.matching import (
    align_target,
    exhaustive_best_score,
    reconstruction_loss,
)
from graph_prototypes.model import DenseGraphVAE, batch_graphs


def test_matching_objective_and_bce_agree():
    rng = np.random.default_rng(9)
    target = nx.to_numpy_array(nx.path_graph(5))
    logits = rng.normal(size=(5, 5))
    logits = (logits + logits.T) / 2
    np.fill_diagonal(logits, 0)
    aligned, permutation = align_target(target, logits, restarts=5, seed=2, refine=True)
    np.testing.assert_array_equal(aligned, target[np.ix_(permutation, permutation)])
    score = np.sum(aligned * logits)
    assert abs(score - exhaustive_best_score(target, logits)) < 1e-8
    upper = np.triu_indices(5, 1)
    bce = np.sum(np.logaddexp(0, logits[upper]) - aligned[upper] * logits[upper])
    assert abs(bce - (np.logaddexp(0, logits[upper]).sum() - score / 2)) < 1e-8


def test_permuted_known_graph_reconstruction():
    target = nx.to_numpy_array(nx.path_graph(6))
    permutation = np.array([2, 5, 0, 4, 1, 3])
    expected = target[np.ix_(permutation, permutation)]
    logits = 8 * expected - 4
    np.fill_diagonal(logits, 0)
    actual, _ = align_target(target, logits, restarts=8, seed=7, refine=True)
    np.testing.assert_array_equal(actual, expected)


def test_empty_and_single_node_matching():
    for n in (1, 5):
        target = np.zeros((n, n))
        aligned, _ = align_target(target, target)
        np.testing.assert_array_equal(aligned, target)


def test_loss_gradients_and_padding(config):
    model = DenseGraphVAE(config)
    adj, counts = batch_graphs([to_record(nx.path_graph(6))], 50, torch.device("cpu"))
    logits, _, _ = model(adj, counts, stochastic=False)
    logits.retain_grad()
    loss, per_pair, _ = reconstruction_loss(logits, adj, counts, config, 7)
    torch.testing.assert_close(loss / 15, per_pair)
    loss.mean().backward()
    assert logits.grad[0, :6, :6].abs().sum() > 0
    assert logits.grad[0, 6:, :].abs().sum() == 0
    assert logits.grad[0, :, 6:].abs().sum() == 0


def test_tiny_set_can_overfit(config):
    torch.random.default_generator.manual_seed(7)
    config = {**config, "max_nodes": 6}
    model = DenseGraphVAE(config)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    adj, counts = batch_graphs([to_record(nx.path_graph(6))], 6, torch.device("cpu"))
    losses = []
    for _ in range(35):
        optimizer.zero_grad()
        logits, _, _ = model(adj, counts, stochastic=False)
        loss, _, _ = reconstruction_loss(logits, adj, counts, config, 42)
        loss.mean().backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < losses[0] * 0.5
