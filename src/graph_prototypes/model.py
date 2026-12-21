"""Permutation-invariant graph encoder and size-conditioned dense decoder."""

import numpy as np
import torch
from torch import nn

from .domain import DomainSchema, adjacency, require_supported


def batch_graphs(records, max_nodes, device):
    arrays = np.zeros((len(records), max_nodes, max_nodes), dtype=np.float32)
    sizes = []
    for i, record in enumerate(records):
        n = record["n"]
        if n > max_nodes:
            raise ValueError("Graph exceeds model capacity")
        arrays[i, :n, :n] = adjacency(record)
        sizes.append(n)
    return torch.tensor(arrays, device=device), torch.tensor(sizes, device=device)


class DenseGraphVAE(nn.Module):
    """Pool node states into one code and condition edge predictions on graph size."""

    def __init__(self, config, schema=None):
        super().__init__()
        require_supported(schema or DomainSchema())
        self.max_nodes = config["max_nodes"]
        width = config["hidden"]
        self.input_layer = nn.Linear(2, width)
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU()
            )
            for _ in range(config["layers"])
        )
        self.epsilon = nn.Parameter(torch.zeros(config["layers"]))
        self.posterior = nn.Linear(2 * width + 1, 2 * config["latent"])
        rows, cols = torch.triu_indices(self.max_nodes, self.max_nodes, offset=1)
        self.register_buffer("rows", rows)
        self.register_buffer("cols", cols)
        hidden = config["decoder_hidden"]
        self.decoder = nn.Sequential(
            nn.Linear(config["latent"] + 1, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, len(rows)),
        )

    def encode(self, adj, counts):
        # Counts distinguish isolated vertices from padded rows.
        mask = torch.arange(adj.shape[1], device=adj.device)[None, :] < counts[:, None]
        degree = adj.sum(-1) / (counts[:, None] - 1).clamp(min=1)
        h = (
            self.input_layer(torch.stack([mask.float(), degree], dim=-1))
            * mask[..., None]
        )
        for eps, block in zip(self.epsilon, self.blocks, strict=True):
            h = block((1 + eps) * h + adj @ h) * mask[..., None]
        # Pooling removes dependence on node order.
        summed = h.sum(1)
        pooled = torch.cat(
            [summed, summed / counts[:, None], counts[:, None] / self.max_nodes], dim=-1
        )
        mean, logvar = self.posterior(pooled).chunk(2, dim=-1)
        return mean, logvar.clamp(-12, 8)

    def decode(self, z, counts):
        if torch.any((counts < 1) | (counts > self.max_nodes)):
            raise ValueError("Target count outside model capacity")
        values = self.decoder(torch.cat([z, counts[:, None] / self.max_nodes], dim=-1))
        logits = values.new_zeros((len(z), self.max_nodes, self.max_nodes))
        # Both directions share one prediction.
        logits[:, self.rows, self.cols] = values
        logits[:, self.cols, self.rows] = values
        return logits

    def forward(self, adj, counts, stochastic=True):
        mean, logvar = self.encode(adj, counts)
        z = (
            mean + torch.exp(0.5 * logvar) * torch.randn_like(mean)
            if stochastic
            else mean
        )
        return self.decode(z, counts), mean, logvar


def sample_adjacencies(probabilities, count, seed):
    rng = np.random.default_rng(seed)
    n = len(probabilities)
    if (
        probabilities.shape != (n, n)
        or not np.isfinite(probabilities).all()
        or np.any((probabilities < 0) | (probabilities > 1))
    ):
        raise ValueError("Invalid edge probability matrix")
    samples = []
    for _ in range(count):
        # Sample each pair once before mirroring it.
        upper = np.triu(rng.random((n, n)) < probabilities, 1)
        samples.append((upper | upper.T).astype(np.float32))
    return samples
