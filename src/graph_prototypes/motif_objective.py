"""Differentiable conditional Bernoulli motif statistics; no sampled-edge gradients."""

import torch

from .matching import edge_mask, structural_loss

TERMS = ("density", "degree", "triangles", "closure")


def validate_weights(weights):
    if not isinstance(weights, dict) or set(weights) - set(TERMS):
        raise ValueError("Unknown structural-fidelity weight")
    if any(
        not isinstance(v, (int, float))
        or not torch.isfinite(torch.tensor(float(v)))
        or v < 0
        for v in weights.values()
    ):
        raise ValueError("Structural-fidelity weights must be finite and nonnegative")


def motif_statistics(probabilities, counts):
    """Estimate closure as a ratio of expected wedge counts."""
    p = probabilities * edge_mask(probabilities, counts)
    # Each triangle has three starting nodes and two directions.
    trace_cube = ((p @ p) * p.transpose(-1, -2)).sum((-1, -2))
    triangles = trace_cube / 6
    # Subtract walks that return along the same edge.
    ordered_wedges = (p.sum(-1).square() - p.square().sum(-1)).sum(-1).clamp(min=0)
    closure = torch.where(
        ordered_wedges > 1e-8,
        trace_cube / ordered_wedges.clamp(min=1e-8),
        torch.zeros_like(trace_cube),
    )
    return {
        "triangles": triangles,
        "closure": closure,
        "expected_wedges": ordered_wedges / 2,
    }


def fidelity_terms(logits, adjacency, counts):
    predicted = motif_statistics(logits.sigmoid(), counts)
    actual = motif_statistics(adjacency, counts)
    density, degree = structural_loss(logits, adjacency, counts)
    return {
        "density": density,
        "degree": degree,
        "triangles": (
            torch.log1p(predicted["triangles"]) - torch.log1p(actual["triangles"])
        ).square(),
        "closure": (predicted["closure"] - actual["closure"]).square(),
    }


def weighted_terms(terms, weights):
    return sum(
        (weights.get(key, 0) * value for key, value in terms.items()),
        torch.zeros_like(next(iter(terms.values()))),
    )
