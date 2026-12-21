"""CPU-only matching workers; no Torch or CUDA initialization in child processes."""

import numpy as np
from scipy.optimize import quadratic_assignment


def align_target(
    target,
    logits,
    restarts=3,
    seed=0,
    maxiter=30,
    refine=False,
    exact_isomorphism=False,
):
    """Search for a node permutation that improves agreement with predicted logits."""
    n = len(target)
    if restarts < 1:
        raise ValueError("At least one matching restart is required")
    if exact_isomorphism and n > 1:
        # If thresholded predictions are isomorphic to the target, an exact
        # mapping attains the unconstrained per-edge BCE minimum. Otherwise
        # retain the approximate matcher. Enabled explicitly by capacity tests.
        import networkx as nx

        predicted = logits >= 0
        np.fill_diagonal(predicted, False)
        if predicted.sum() == target.sum() and np.array_equal(
            np.sort(predicted.sum(0)), np.sort(target.sum(0))
        ):
            matcher = nx.isomorphism.GraphMatcher(
                nx.from_numpy_array(predicted), nx.from_numpy_array(target)
            )
            if matcher.is_isomorphic():
                permutation = np.array([matcher.mapping[i] for i in range(n)])
                return target[np.ix_(permutation, permutation)].copy(), permutation
    rng = np.random.default_rng(seed)
    best_perm = np.arange(n)
    best_score = float(np.sum(logits * target))
    if n > 1:
        for _ in range(restarts):
            result = quadratic_assignment(
                logits,
                target,
                method="faq",
                options={
                    "maximize": True,
                    "rng": rng,
                    "P0": "randomized",
                    "maxiter": maxiter,
                },
            )
            perm = result.col_ind
            if refine:
                result = quadratic_assignment(
                    logits,
                    target,
                    method="2opt",
                    options={
                        "maximize": True,
                        "rng": rng,
                        "partial_guess": np.column_stack([np.arange(n), perm]),
                    },
                )
                perm = result.col_ind
            score = float(np.sum(logits * target[np.ix_(perm, perm)]))
            if score > best_score:
                best_score, best_perm = score, perm
    return target[np.ix_(best_perm, best_perm)].copy(), best_perm


def initialize_worker():
    from threadpoolctl import threadpool_limits

    global _blas_limit
    _blas_limit = threadpool_limits(limits=1)


def align_job(job):
    return align_target(*job)[0]
