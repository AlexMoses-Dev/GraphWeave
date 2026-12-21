"""Domain declarations and an explicit capability boundary for the first model."""

from dataclasses import asdict, dataclass, field

import networkx as nx
import numpy as np


@dataclass(frozen=True)
class DomainSchema:
    name: str = "synthetic-structure"
    version: int = 1
    directed: bool = False
    weighted: bool = False
    self_loops: bool = False
    parallel_edges: bool = False
    node_attributes: dict = field(default_factory=dict)
    edge_attributes: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


def require_supported(schema):
    unsupported = [
        key
        for key in (
            "directed",
            "weighted",
            "self_loops",
            "parallel_edges",
            "node_attributes",
            "edge_attributes",
        )
        if getattr(schema, key)
    ]
    if unsupported:
        raise ValueError("DenseGraphVAE does not support: " + ", ".join(unsupported))


def validate_graph(graph, max_nodes=50):
    if graph.is_directed() or graph.is_multigraph():
        raise ValueError("This model requires a simple undirected graph")
    if not 1 <= len(graph) <= max_nodes:
        raise ValueError(f"Expected 1–{max_nodes} nodes")
    if nx.number_of_selfloops(graph):
        raise ValueError("Self-loops are unsupported by this model")
    if any(attrs for _, attrs in graph.nodes(data=True)) or any(
        attrs for *_, attrs in graph.edges(data=True)
    ):
        raise ValueError(
            "This model requires unattributed nodes and edges; attributes must not be silently discarded"
        )


def to_record(graph, **metadata):
    """Store the node count separately so isolated vertices survive serialization."""
    validate_graph(graph)
    graph = nx.convert_node_labels_to_integers(graph)
    return {
        "n": len(graph),
        "edges": sorted([sorted(edge) for edge in graph.edges]),
        **metadata,
    }


def from_record(record):
    graph = nx.Graph()
    n = record["n"]
    if not isinstance(n, int) or n < 1:
        raise ValueError("Invalid node count")
    # Edge lists alone lose isolated nodes.
    graph.add_nodes_from(range(n))
    seen = set()
    for edge in record["edges"]:
        if len(edge) != 2 or any(
            not isinstance(v, int) or not 0 <= v < n for v in edge
        ):
            raise ValueError("Invalid edge endpoint")
        key = tuple(sorted(edge))
        if key in seen:
            raise ValueError("Duplicate edge")
        seen.add(key)
        graph.add_edge(*edge)
    validate_graph(graph)
    return graph


def adjacency(record):
    return nx.to_numpy_array(
        from_record(record), nodelist=range(record["n"]), dtype=np.float32
    )
