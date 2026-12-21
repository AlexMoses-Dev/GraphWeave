"""Balanced synthetic data with topology deduplication before splitting."""

from collections import defaultdict

import networkx as nx
import numpy as np

from .domain import DomainSchema, to_record
from .io import fingerprint, save_json

FAMILIES = ("community", "hub", "small_world")
NODE_BINS = ((20, 29), (30, 39), (40, 50))
DEGREE_BINS = ((3.5, 5.0), (5.0, 7.5))


def topology_key(graph):
    return (
        len(graph),
        graph.number_of_edges(),
        tuple(sorted(d for _, d in graph.degree())),
        nx.weisfeiler_lehman_graph_hash(graph),
    )


def make_candidate(family, n, degree_bin, rng):
    seed = int(rng.integers(0, 2**31 - 1))
    if family == "hub":
        m = 2 if degree_bin == 0 else 3
        graph = nx.barabasi_albert_graph(n, m, seed=seed)
        params = {"m": m}
    elif family == "small_world":
        k = 4 if degree_bin == 0 else 6
        p = float(rng.uniform(0.05, 0.30))
        graph = nx.watts_strogatz_graph(n, k, p, seed=seed)
        # Match the BA edge budget m*(n-m). This is an explicitly modified
        # WS family, not a claim of sampling the unmodified WS distribution.
        m = k // 2
        edges = list(graph.edges())
        removed = rng.choice(len(edges), size=m * m, replace=False)
        graph.remove_edges_from([edges[i] for i in removed])
        params = {"k": k, "p": p, "uniform_edge_deletions": m * m}
    else:
        blocks = int(rng.integers(2, 5))
        sizes = rng.multinomial(n - 2 * blocks, rng.dirichlet(np.ones(blocks) * 4)) + 2
        m = 2 if degree_bin == 0 else 3
        target_degree = 2 * m * (n - m) / n
        ratio = float(rng.uniform(3, 7))
        within_pairs = float(np.sum(sizes * (sizes - 1)))
        between_pairs = n * (n - 1) - within_pairs
        outside = target_degree * n / (ratio * within_pairs + between_pairs)
        inside = min(0.95, outside * ratio)
        probs = np.full((blocks, blocks), outside)
        np.fill_diagonal(probs, inside)
        graph = nx.stochastic_block_model(sizes.tolist(), probs.tolist(), seed=seed)
        params = {"sizes": sizes.tolist(), "p_in": inside, "p_out": outside}
    # Generator metadata (including SBM block labels) belongs in provenance only.
    clean = nx.Graph()
    clean.add_nodes_from(range(n))
    clean.add_edges_from(graph.edges())
    perm = rng.permutation(n)
    clean = nx.relabel_nodes(clean, dict(enumerate(perm.tolist())))
    return clean, {"generator_seed": seed, "parameters": params}


def generate_dataset(config, destination):
    """Match node and edge counts across families within each split."""
    if (config["min_nodes"], config["max_nodes"]) != (20, 50):
        raise ValueError(
            "The balanced synthetic-v2 generator defines node bins for 20–50 nodes"
        )
    rng = np.random.default_rng(config["dataset_seed"])
    counts = config["split_counts"]
    total = sum(counts)
    # Share exact (node count, edge budget, split) quotas across families.
    # Retries preserve the quota instead of resampling nuisance variables.
    plan = []
    for index in range(total):
        node_bin, degree_bin = divmod(index % 6, 2)
        low, high = NODE_BINS[node_bin]
        plan.append((int(rng.integers(low, high + 1)), node_bin, degree_bin))
    split_order = rng.permutation(total)
    buckets = defaultdict(list)
    records, audit = [], {}
    for family in FAMILIES:
        accepted = []
        rejected_density = rejected_duplicate = attempts = 0
        for n, node_bin, degree_bin in plan:
            m = 2 if degree_bin == 0 else 3
            edge_budget = m * (n - m)
            for _ in range(10000):
                attempts += 1
                graph, provenance = make_candidate(family, n, degree_bin, rng)
                if graph.number_of_edges() != edge_budget:
                    rejected_density += 1
                    continue
                key = topology_key(graph)
                if any(nx.is_isomorphic(graph, other) for other in buckets[key]):
                    rejected_duplicate += 1
                    continue
                buckets[key].append(graph)
                accepted.append(
                    to_record(
                        graph,
                        family=family,
                        provenance=provenance,
                        cell=[node_bin, degree_bin],
                    )
                )
                break
            else:
                raise RuntimeError(
                    f"Unable to fill {family} cell {node_bin}/{degree_bin}; revise generator"
                )
        accepted = [accepted[i] for i in split_order]
        offset = 0
        for split, count in zip(("train", "validation", "test"), counts, strict=True):
            for record in accepted[offset : offset + count]:
                record["split"] = split
                record["id"] = f"{family}-{len(records):05d}"
                records.append(record)
            offset += count
        audit[family] = {
            "attempts": attempts,
            "density_rejections": rejected_density,
            "duplicate_rejections": rejected_duplicate,
        }
    result = {
        "schema": DomainSchema().to_dict(),
        "records": records,
        "audit": audit,
        "sampling_version": 2,
        "sampling": "exact shared node/edge-count quotas within each split; BA m=2/3, edge-budget-conditioned SBM mixture, uniformly edge-thinned WS",
        "seed": config["dataset_seed"],
        "content_hash": fingerprint(records),
    }
    save_json(destination, result)
    return result
