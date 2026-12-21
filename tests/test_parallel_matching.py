"""Verify that worker scheduling preserves matching results."""

import numpy as np
import pytest
import torch

from graph_prototypes.matching import reconstruction_loss, shutdown_matching_workers


@pytest.mark.parametrize("refine", [False, True])
def test_parallel_matching_preserves_losses_and_gradients(monkeypatch, refine):
    rng = np.random.default_rng(19)
    raw = rng.normal(size=(5, 9, 9)).astype(np.float32)
    raw = (raw + raw.transpose(0, 2, 1)) / 2
    adj = np.zeros_like(raw)
    sizes = torch.tensor([5, 9, 6, 8, 7])
    for i, n in enumerate(sizes.tolist()):
        upper = np.triu(rng.random((n, n)) < 0.3, 1)
        adj[i, :n, :n] = upper | upper.T
    config = {
        "matching_restarts": 2,
        "matching_iterations": 15,
        "matching_refine": refine,
    }
    values = []
    try:
        for workers in (1, 2):
            monkeypatch.setenv("VGAE_MATCHING_WORKERS", str(workers))
            logits = torch.tensor(raw, requires_grad=True)
            total, edges, _ = reconstruction_loss(
                logits, torch.tensor(adj), sizes, config, 81
            )
            total.sum().backward()
            values.append((total.detach(), edges.detach(), logits.grad))
        for serial, parallel in zip(*values):
            torch.testing.assert_close(serial, parallel, rtol=0, atol=0)
    finally:
        shutdown_matching_workers()
