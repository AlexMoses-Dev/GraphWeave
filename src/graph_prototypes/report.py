"""Headless saved plots and a concise experiment report."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from scipy.cluster.hierarchy import dendrogram

from .domain import from_record
from .io import read_json


def create_run_report(directory):
    """Render a completed run from disk without initializing a training job."""
    directory = Path(directory)
    evaluation = read_json(directory / "evaluation.json")
    history = read_json(directory / "history.json")
    clustering = read_json(directory / "clustering.json")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(
        [h["epoch"] + 1 for h in history],
        [h["validation_edge_bce"] for h in history],
        marker="o",
    )
    axes[0].set(
        xlabel="Epoch",
        ylabel="Validation BCE per pair",
        title="Reconstruction (approximate matching)",
    )
    dendrogram(
        np.array(clustering["trees"][clustering["method"]]),
        truncate_mode="lastp",
        p=20,
        ax=axes[1],
        no_labels=True,
    )
    axes[1].axhline(clustering["height"], color="red", linestyle="--")
    axes[1].set(title="Training hierarchy and chosen cut", ylabel="Merge distance")
    fig.tight_layout()
    fig.savefig(directory / "training.png", dpi=140)
    plt.close(fig)
    # Use the same sample index for each method.
    for cluster in evaluation["clusters"]:
        group = cluster["cluster"]
        samples = read_json(directory / "prototypes" / f"cluster-{group:03d}.json")
        fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))
        for ax, method in zip(
            axes, ("center", "nearest_latent", "actual_medoid", "density"), strict=True
        ):
            graph = from_record(samples[method][0]["graph"])
            nx.draw_networkx(
                graph,
                pos=nx.spring_layout(graph, seed=0),
                ax=ax,
                with_labels=False,
                node_size=24,
                width=0.5,
            )
            ax.set_title(method.replace("_", " "))
            ax.axis("off")
        fig.suptitle(f"Cluster {group}: first seeded sample (not best sample)")
        fig.tight_layout()
        fig.savefig(directory / "prototypes" / f"cluster-{group:03d}.png", dpi=140)
        plt.close(fig)
    lines = [
        "# Experiment results",
        "",
        "This report records one model/seed. A smoke run establishes execution, not scientific quality.",
        "",
        "![Training](training.png)",
        "",
        "## Held-out metrics",
        "",
        "| Split | Edge BCE | Latent ARI | Descriptor ARI | Size/density ARI |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for split in ("validation", "test"):
        c = evaluation["clustering"][split]
        lines.append(
            f"| {split} | {evaluation['reconstruction'][split]['mean_edge_bce']:.4f} | {c['latent']['ari']:.3f} | {c['descriptors']['ari']:.3f} | {c['size_density']['ari']:.3f} |"
        )
    lines += [
        "",
        "ARI uses generator labels for evaluation only. The cut is selected on training structure without these labels.",
        "",
        "## Prototype comparisons",
        "",
        "Positive center-minus-medoid values mean generated samples are worse under the declared descriptor distance.",
        "",
        "| Cluster | Training members | Target nodes | Test center-minus-medoid | Evidence |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for cluster in evaluation["clusters"]:
        delta = cluster["test_center_minus_medoid"]
        text = "n/a" if delta is None else f"{delta:.3f}"
        status = cluster["methods"]["center"]["test"]["status"]
        if cluster["exploratory"]:
            status += "; small training cluster"
        lines.append(
            f"| {cluster['cluster']} | {cluster['training_size']} | {cluster['target_nodes']} | {text} | {status} |"
        )
    for cluster in evaluation["clusters"]:
        group = cluster["cluster"]
        lines += ["", f"![Cluster {group}](prototypes/cluster-{group:03d}.png)"]
    lines += ["", "## Interpretation limits", ""] + [
        f"- {item}." for item in evaluation["limitations"]
    ]
    lines += [
        "",
        "Full per-sample metrics, undefined-value counts, spectral audits, probabilities, and graph edge lists are saved alongside this report.",
    ]
    (directory / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
