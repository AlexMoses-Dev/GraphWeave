"""Approximate QAP alignment with an objective consistent with BCE logits."""

import atexit
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations
from multiprocessing import get_context
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .matching_worker import align_job, align_target, initialize_worker

__all__ = [
    "align_target",
    "aligned_batch",
    "exhaustive_best_score",
    "matching_workers",
    "reconstruction_loss",
    "shutdown_matching_workers",
    "structural_loss",
]

_executor = None
_executor_workers = None


def shutdown_matching_workers():
    global _executor, _executor_workers
    if _executor is not None:
        _executor.shutdown(wait=True)
        _executor = None
        _executor_workers = None


def matching_workers():
    return max(
        1, min(int(os.environ.get("VGAE_MATCHING_WORKERS", "1")), os.cpu_count() or 1)
    )


def aligned_batch(host_adj, host_logits, sizes, config, seed):
    global _executor, _executor_workers
    # Seed by position so worker scheduling cannot change the result.
    jobs = [
        (
            host_adj[i, :n, :n],
            host_logits[i, :n, :n],
            config["matching_restarts"],
            seed + i,
            config["matching_iterations"],
            config.get("matching_refine", False),
            config.get("matching_isomorphism_shortcut", False),
        )
        for i, n in enumerate(sizes)
    ]
    workers = matching_workers()
    if workers == 1 or len(jobs) < 2:
        return [align_job(job) for job in jobs]
    if _executor is None or _executor_workers != workers:
        shutdown_matching_workers()
        _executor = ProcessPoolExecutor(
            max_workers=workers,
            mp_context=get_context("spawn"),
            initializer=initialize_worker,
        )
        _executor_workers = workers
    return list(_executor.map(align_job, jobs, chunksize=1))


atexit.register(shutdown_matching_workers)


def edge_mask(matrix, counts):
    """Keep pairs of real nodes and exclude self-loops."""
    indices = torch.arange(matrix.shape[-1], device=matrix.device)
    active = indices < counts[:, None]
    distinct = indices[:, None] != indices[None, :]
    return active[:, :, None] & active[:, None, :] & distinct


def reconstruction_loss(logits, adj, counts, config, seed):
    """Align detached predictions on CPU and differentiate through the original logits."""
    start = perf_counter()
    host_logits = logits.detach().cpu().numpy()
    host_adj = adj.detach().cpu().numpy()
    sizes = counts.detach().cpu().tolist()
    targets = np.zeros_like(host_adj)
    for i, (n, target) in enumerate(
        zip(sizes, aligned_batch(host_adj, host_logits, sizes, config, seed))
    ):
        targets[i, :n, :n] = target
    aligned = torch.tensor(targets, device=logits.device)
    matching_seconds = perf_counter() - start
    # Count each undirected edge once.
    mask = edge_mask(logits, counts).triu(diagonal=1)
    per_graph = (
        F.binary_cross_entropy_with_logits(logits, aligned, reduction="none") * mask
    ).sum((1, 2))
    pairs = mask.sum((1, 2)).clamp(min=1)
    return per_graph, per_graph / pairs, matching_seconds


def structural_loss(logits, adj, counts):
    """Permutation-invariant density and sorted expected-degree MSE per graph."""
    mask = edge_mask(logits, counts)
    neighbors = (counts[:, None] - 1).clamp(min=1)
    predicted = (logits.sigmoid() * mask).sum(-1) / neighbors
    actual = (adj * mask).sum(-1) / neighbors
    density = ((predicted.sum(-1) - actual.sum(-1)) / counts).square()
    # Sorting removes dependence on node labels.
    degree = (predicted.sort(dim=-1).values - actual.sort(dim=-1).values).square().sum(
        -1
    ) / counts
    return density, degree


def exhaustive_best_score(target, logits):
    if len(target) > 7:
        raise ValueError("Exhaustive audit is limited to seven nodes")
    return max(
        float(np.sum(logits * target[np.ix_(p, p)]))
        for p in permutations(range(len(target)))
    )
