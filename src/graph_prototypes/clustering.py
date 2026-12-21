"""Training-only hierarchy selection and a declared nearest-center assignment."""

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import cdist
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)


def centers_for(x, labels):
    return np.stack([x[labels == group].mean(0) for group in np.unique(labels)])


def assign(x, centers):
    """Assign new observations to frozen centers in the training embedding space."""
    return cdist(x, centers).argmin(axis=1)


def compact_labels(labels):
    # Cluster IDs also index the center matrix.
    return np.unique(labels, return_inverse=True)[1]


def bootstrap_stability(x, labels, method, height, repeats, seed):
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(repeats):
        indices = rng.integers(0, len(x), len(x))
        boot = compact_labels(
            fcluster(linkage(x[indices], method=method), height, criterion="distance")
        )
        # Project the resampled partition to common training observations.
        predicted = assign(x, centers_for(x[indices], boot))
        scores.append(float(adjusted_rand_score(labels, predicted)))
    return float(np.mean(scores)) if scores else 0.0


def select_hierarchy(x, config, seed=0):
    if len(x) < 3:
        raise ValueError("Clustering requires at least three graphs")
    candidates = []
    trees = {}
    for method in ("ward", "average"):
        tree = linkage(x, method=method, metric="euclidean")
        trees[method] = tree
        positive = tree[:, 2][tree[:, 2] > 0]
        if not len(positive):
            continue
        low, high = np.quantile(positive, [0.1, 0.9])
        heights = np.unique(
            np.r_[
                np.linspace(low, high, 10),
                np.quantile(positive, [0.95, 0.98, 0.99]),
                np.nextafter(positive.max(), 0),
            ]
        )
        seen = set()
        for height in heights:
            labels = compact_labels(fcluster(tree, height, criterion="distance"))
            # Different heights can give the same partition.
            signature = tuple(labels.tolist())
            k = len(np.unique(labels))
            if k < 2 or k >= len(x) or signature in seen:
                continue
            seen.add(signature)
            sizes = np.bincount(labels)
            small_fraction = float(
                sizes[sizes < config["min_cluster_size"]].sum() / len(x)
            )
            # At this study's size, use all members: random subsampling can
            # omit a small cluster and make silhouette undefined.
            silhouette = float(silhouette_score(x, labels))
            candidates.append(
                {
                    "method": method,
                    "height": float(height),
                    "clusters": k,
                    "sizes": sizes.tolist(),
                    "silhouette": silhouette,
                    "small_member_fraction": small_fraction,
                    "selection_score": silhouette - small_fraction,
                    "labels": labels,
                }
            )
    if not candidates:
        return {
            "status": "collapsed",
            "method": "ward",
            "height": 0.0,
            "labels": np.zeros(len(x), dtype=int),
            "centers": x.mean(0, keepdims=True),
            "candidates": [],
            "trees": trees,
            "training_reassignment_disagreement": 0.0,
        }
    # Selection is label-free; bootstrap is reported for the top three candidates.
    ranked = sorted(candidates, key=lambda c: c["selection_score"], reverse=True)
    for i, candidate in enumerate(ranked):
        candidate["bootstrap_stability_ari"] = (
            bootstrap_stability(
                x,
                candidate["labels"],
                candidate["method"],
                candidate["height"],
                config["bootstrap_repeats"],
                seed,
            )
            if i < 3
            else None
        )
    chosen = ranked[0]
    centers = centers_for(x, chosen["labels"])
    return {
        "status": "ok",
        "method": chosen["method"],
        "height": chosen["height"],
        "labels": chosen["labels"],
        "centers": centers,
        "candidates": candidates,
        "trees": trees,
        "selection_rule": "maximize training silhouette minus fraction of members in undersized clusters; no family labels",
        "training_reassignment_disagreement": float(
            np.mean(assign(x, centers) != chosen["labels"])
        ),
    }


def label_diagnostics(truth, predicted):
    return {
        "ari": float(adjusted_rand_score(truth, predicted)),
        "nmi": float(normalized_mutual_info_score(truth, predicted)),
    }
