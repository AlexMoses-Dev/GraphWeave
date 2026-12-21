"""Check structural penalties and their effect on optimization."""

import torch

from graph_prototypes.matching import structural_loss


def test_structural_loss_is_permutation_invariant_and_ignores_padding():
    adj = torch.zeros(1, 6, 6)
    adj[0, 0, 1:4] = 1
    adj[0, 1:4, 0] = 1
    logits = torch.randn(1, 6, 6, requires_grad=True)
    counts = torch.tensor([4])
    density, degree = structural_loss(logits, adj, counts)
    permutation = torch.tensor([3, 1, 0, 2, 4, 5])
    other = structural_loss(logits, adj[:, permutation][:, :, permutation], counts)
    torch.testing.assert_close(density, other[0])
    torch.testing.assert_close(degree, other[1])
    changed = logits.detach().clone()
    changed[:, 4:, :] = 100
    changed[:, :, 4:] = -100
    # Ignore padding and self-loops on the target side too.
    dirty_target = adj.clone()
    dirty_target[:, 4:, :] = 1
    dirty_target[:, :, 4:] = 1
    dirty_target.diagonal(dim1=1, dim2=2).fill_(1)
    padded = structural_loss(changed, dirty_target, counts)
    torch.testing.assert_close(density, padded[0])
    torch.testing.assert_close(degree, padded[1])
    (density + degree).sum().backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[:, :4, :4].abs().sum() > 0
    assert logits.grad[:, 4:, :].abs().sum() == 0


def test_structural_loss_near_zero_for_correct_prediction():
    adj = torch.tensor([[[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]]])
    density, degree = structural_loss((2 * adj - 1) * 20, adj, torch.tensor([3]))
    assert (density + degree).item() < 1e-12


def test_validation_uses_common_matching_without_mutating_training_config(
    config, monkeypatch
):
    import networkx as nx

    from graph_prototypes import training
    from graph_prototypes.domain import to_record
    from graph_prototypes.model import DenseGraphVAE

    config = {
        **config,
        "evaluation_matching": {
            "matching_restarts": 2,
            "matching_iterations": 7,
            "matching_refine": True,
        },
    }
    original = training.reconstruction_loss
    captured = []

    def observe(logits, adj, counts, settings, seed):
        captured.append(settings)
        return original(logits, adj, counts, settings, seed)

    monkeypatch.setattr(training, "reconstruction_loss", observe)
    model = DenseGraphVAE(config)
    training.evaluate_reconstruction(
        model, [to_record(nx.path_graph(4))], config, torch.device("cpu"), 3
    )
    assert captured[0]["matching_restarts"] == 2
    assert captured[0]["matching_iterations"] == 7
    assert captured[0]["matching_refine"] is True
    assert "matching_refine" not in config
