"""Structural summaries, train-fitted distances, and confounder audits."""

import networkx as nx
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score

from .domain import from_record

QUANTILES = np.linspace(0, 1, 5)
DESCRIPTOR_NAMES = (
    [f"degree_q{i}" for i in range(5)]
    + [f"clustering_q{i}" for i in range(5)]
    + [
        "transitivity",
        "component_fraction",
        "largest_component_fraction",
        "global_efficiency",
        "modularity",
    ]
)


def graph_metrics(graph):
    n = len(graph)
    degrees = np.array([d / max(1, n - 1) for _, d in graph.degree()])
    clustering = np.array(list(nx.clustering(graph).values()))
    components = list(nx.connected_components(graph))
    if graph.number_of_edges():
        communities = nx.community.louvain_communities(graph, seed=0)
        modularity = nx.community.modularity(graph, communities)
    else:
        modularity = None  # Undefined for edgeless graphs, not a measured zero.
    descriptor = np.r_[
        np.quantile(degrees, QUANTILES),
        np.quantile(clustering, QUANTILES),
        nx.transitivity(graph),
        len(components) / n,
        max(map(len, components)) / n,
        nx.global_efficiency(graph),
        np.nan if modularity is None else modularity,
    ]
    adjacency = nx.to_numpy_array(graph)
    degree = adjacency.sum(1)
    invroot = np.zeros(n)
    np.divide(1, np.sqrt(degree), out=invroot, where=degree > 0)
    laplacian = (
        np.diag((degree > 0).astype(float))
        - invroot[:, None] * adjacency * invroot[None, :]
    )
    spectrum = np.linalg.eigvalsh(laplacian)
    return {
        "descriptor": descriptor,
        "degree": degrees,
        "clustering": clustering,
        "spectrum": spectrum,
        "n": n,
        "density": nx.density(graph),
        "modularity": modularity,
    }


class DescriptorSpace:
    """Training-only imputation and scaling, with missingness exposed in artifacts."""

    def fit(self, values):
        values = np.asarray(values, float)
        self.mean = np.array(
            [
                np.mean(col[np.isfinite(col)]) if np.isfinite(col).any() else 0.0
                for col in values.T
            ]
        )
        filled = np.where(np.isfinite(values), values, self.mean)
        self.scale = filled.std(axis=0)
        self.keep = self.scale > 1e-8
        self.scale[~self.keep] = 1
        return self

    # Reuse training statistics for every held-out graph.
    def transform(self, values):
        values = np.asarray(values, float)
        filled = np.where(np.isfinite(values), values, self.mean)
        return ((filled - self.mean) / self.scale)[..., self.keep]

    def to_dict(self):
        return {
            "names": DESCRIPTOR_NAMES,
            "mean": self.mean,
            "scale": self.scale,
            "keep": self.keep,
            "undefined_policy": "training-mean imputation for distances; missing counts reported separately",
        }


def descriptor_medoid(values):
    return int(np.argmin(cdist(values, values).mean(axis=1)))


def compare_samples(sample_metrics, reference_metrics, space):
    if not reference_metrics:
        return {"status": "no_held_out_members", "reference_count": 0}
    sample_desc = np.array([m["descriptor"] for m in sample_metrics])
    ref_desc = np.array([m["descriptor"] for m in reference_metrics])
    sample_scaled, ref_scaled = space.transform(sample_desc), space.transform(ref_desc)
    cross_distances = cdist(sample_scaled, ref_scaled)
    distances = cross_distances.mean(axis=1)
    # Descriptive empirical energy distance; separate from single-prototype
    # quality and not a significance test or a diversity target for a medoid.
    energy = max(
        0.0,
        float(
            2 * cross_distances.mean()
            - cdist(sample_scaled, sample_scaled).mean()
            - cdist(ref_scaled, ref_scaled).mean()
        ),
    )
    # Per-graph, equal-weight reference means avoid weighting large graphs more.
    distribution = {}
    for key in ("degree", "clustering", "spectrum"):
        distribution[key + "_wasserstein_per_sample"] = [
            float(
                np.mean(
                    [wasserstein_distance(m[key], r[key]) for r in reference_metrics]
                )
            )
            for m in sample_metrics
        ]
    means = lambda a: [
        float(np.mean(c[np.isfinite(c)])) if np.isfinite(c).any() else None for c in a.T
    ]
    return {
        "status": "ok" if len(reference_metrics) >= 5 else "insufficient_evidence",
        "reference_count": len(reference_metrics),
        "descriptor_distance_per_sample": distances,
        "distance_mean": float(distances.mean()),
        "distance_std": float(distances.std()),
        "empirical_distribution_energy": energy,
        "sample_descriptor_means": means(sample_desc),
        "reference_descriptor_means": means(ref_desc),
        "sample_missing_counts": (~np.isfinite(sample_desc)).sum(0),
        "reference_missing_counts": (~np.isfinite(ref_desc)).sum(0),
        "sample_node_counts": [m["n"] for m in sample_metrics],
        "sample_densities": [m["density"] for m in sample_metrics],
        "reference_node_counts": [m["n"] for m in reference_metrics],
        "reference_densities": [m["density"] for m in reference_metrics],
        **distribution,
    }


def confounder_audit(records):
    features = np.array([[r["n"], nx.density(from_record(r))] for r in records])
    labels = np.array([r["family"] for r in records])
    train = np.array([r["split"] == "train" for r in records])
    validation = np.array([r["split"] == "validation" for r in records])
    classifier = RandomForestClassifier(
        n_estimators=100, max_depth=5, random_state=0, n_jobs=1
    )
    classifier.fit(features[train], labels[train])
    accuracy = float(
        balanced_accuracy_score(
            labels[validation], classifier.predict(features[validation])
        )
    )
    return {
        "validation_balanced_accuracy_size_density": accuracy,
        "chance": 1 / 3,
        "shortcut_flag": accuracy > 0.60,
        "interpretation": "Evaluation-only diagnostic; family labels are excluded from representation and cut selection. Residual generator shortcuts limit claims.",
    }
