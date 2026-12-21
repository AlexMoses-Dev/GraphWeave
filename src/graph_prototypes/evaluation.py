"""Prototype generation, independent metrics, and reconstruction diagnostics."""

from pathlib import Path

import networkx as nx
import numpy as np
import torch

from .clustering import assign, label_diagnostics, select_hierarchy
from .domain import adjacency, from_record, to_record
from .io import save_json
from .matching import align_target, exhaustive_best_score, reconstruction_loss
from .metrics import DescriptorSpace, compare_samples, descriptor_medoid, graph_metrics
from .model import batch_graphs, sample_adjacencies
from .training import encode_records, evaluate_reconstruction


def safe_metrics(metrics):
    return {
        key: (
            [float(v) if np.isfinite(v) else None for v in value]
            if isinstance(value, np.ndarray)
            else value
        )
        for key, value in metrics.items()
    }


def matching_audit(seed=0):
    rng = np.random.default_rng(seed)
    cases = []
    for n in (3, 4, 5, 6, 7):
        a = np.triu(rng.random((n, n)) < 0.4, 1).astype(float)
        a += a.T
        logits = rng.normal(size=(n, n))
        logits = (logits + logits.T) / 2
        np.fill_diagonal(logits, 0)
        aligned, _ = align_target(a, logits, restarts=3, seed=seed)
        best = exhaustive_best_score(a, logits)
        cases.append(
            {
                "nodes": n,
                "objective": float(np.sum(aligned * logits)),
                "exact_optimum": best,
                "approximation_gap": max(0.0, best - float(np.sum(aligned * logits))),
            }
        )
    return cases


@torch.no_grad()
def reconstruction_diagnostics(model, records, config, device, seed):
    selected = records[: min(8, len(records))]
    adj, counts = batch_graphs(selected, model.max_nodes, device)
    mean, _ = model.encode(adj, counts)
    real = model.decode(mean, counts)
    # Swap codes while keeping the requested sizes fixed.
    shuffled = model.decode(mean.roll(1, 0), counts)
    actual_loss, _, _ = reconstruction_loss(real, adj, counts, config, seed)
    shuffled_loss, _, _ = reconstruction_loss(shuffled, adj, counts, config, seed)
    rows = []
    rng = np.random.default_rng(seed)
    for i, record in enumerate(selected):
        n = record["n"]
        original = adj[i, :n, :n].cpu().numpy()
        logits = real[i, :n, :n].cpu().numpy()
        scores, invariant_errors = [], []
        for repeat in range(3):
            permutation = rng.permutation(n)
            permuted = original[np.ix_(permutation, permutation)]
            padded = torch.zeros_like(adj[i : i + 1])
            padded[0, :n, :n] = torch.tensor(permuted, device=device)
            mu, _ = model.encode(padded, counts[i : i + 1])
            invariant_errors.append(float((mu[0] - mean[i]).abs().max()))
            aligned, _ = align_target(
                permuted,
                logits,
                config["matching_restarts"],
                seed + repeat,
                config["matching_iterations"],
            )
            upper = np.triu_indices(n, 1)
            scores.append(
                float(
                    np.sum(
                        np.logaddexp(0, logits[upper]) - aligned[upper] * logits[upper]
                    )
                )
            )
        refined, _ = align_target(
            original,
            logits,
            config["matching_restarts"] + 2,
            seed,
            config["matching_iterations"],
            refine=True,
        )
        upper = np.triu_indices(n, 1)
        rows.append(
            {
                "id": record["id"],
                "max_encoding_permutation_error": max(invariant_errors),
                "relabeling_bce": scores,
                "refined_bce": float(
                    np.sum(
                        np.logaddexp(0, logits[upper]) - refined[upper] * logits[upper]
                    )
                ),
            }
        )
    return {
        "real_code_mean_bce": float(actual_loss.mean()),
        "shuffled_code_mean_bce": float(shuffled_loss.mean()),
        "interpretation": "Small matched diagnostic subset; shuffled-code comparison is not a calibrated collapse test",
        "per_graph": rows,
    }


@torch.no_grad()
def prototype_probabilities(model, code, count, device):
    """Decode one graph at the cluster's target size."""
    latent = torch.as_tensor(code, device=device).unsqueeze(0)
    logits = model.decode(latent, torch.tensor([count], device=device))
    probabilities = logits[0, :count, :count].sigmoid().cpu().numpy()
    # A zero logit would give self-loops a 50% probability.
    np.fill_diagonal(probabilities, 0)
    return probabilities


@torch.no_grad()
def evaluate_run(model, records, config, device, directory, seed):
    """Fit clusters on training codes and score prototypes against held-out members."""
    directory = Path(directory)
    means, logvars = encode_records(model, records, config, device)
    np.savez_compressed(
        directory / "encodings.npz",
        mean=means,
        log_variance=logvars,
        ids=np.array([r["id"] for r in records]),
    )
    train_idx = np.array([i for i, r in enumerate(records) if r["split"] == "train"])
    all_metrics = [graph_metrics(from_record(r)) for r in records]
    all_descriptors = np.stack([m["descriptor"] for m in all_metrics])
    space = DescriptorSpace().fit(all_descriptors[train_idx])
    save_json(directory / "descriptor_space.json", space.to_dict())
    save_json(
        directory / "graph_metrics.json",
        [
            {"id": r["id"], **safe_metrics(m)}
            for r, m in zip(records, all_metrics, strict=True)
        ],
    )
    hierarchy = select_hierarchy(means[train_idx], config, seed)
    labels = hierarchy["labels"]
    centers = hierarchy["centers"]
    assignments = assign(means, centers)
    save_json(directory / "clustering.json", hierarchy)
    # Fit both controls on training data only, including their scaling.
    desc_hierarchy = select_hierarchy(
        space.transform(all_descriptors[train_idx]), config, seed
    )
    nuisance = np.array([[m["n"], m["density"]] for m in all_metrics])
    nuisance_mean = nuisance[train_idx].mean(0)
    nuisance_scale = nuisance[train_idx].std(0).clip(min=1e-8)
    nuisance_scaled = (nuisance - nuisance_mean) / nuisance_scale
    nuisance_hierarchy = select_hierarchy(nuisance_scaled[train_idx], config, seed)
    save_json(
        directory / "baseline_clustering.json",
        {
            "descriptors": desc_hierarchy,
            "size_density": nuisance_hierarchy,
            "size_density_mean": nuisance_mean,
            "size_density_scale": nuisance_scale,
        },
    )
    reconstruction, clustering_scores = {}, {}
    for split in ("validation", "test"):
        indices = [i for i, r in enumerate(records) if r["split"] == split]
        reconstruction[split] = evaluate_reconstruction(
            model, [records[i] for i in indices], config, device, seed=91000
        )
        truth = [records[i]["family"] for i in indices]
        clustering_scores[split] = {
            "latent": label_diagnostics(truth, assignments[indices]),
            "descriptors": label_diagnostics(
                truth,
                assign(
                    space.transform(all_descriptors[indices]), desc_hierarchy["centers"]
                ),
            ),
            "size_density": label_diagnostics(
                truth, assign(nuisance_scaled[indices], nuisance_hierarchy["centers"])
            ),
        }
    # Labels are introduced for reporting only after cut selection.
    for candidate in hierarchy["candidates"]:
        candidate["evaluation_only_family_scores"] = label_diagnostics(
            [records[i]["family"] for i in train_idx], candidate["labels"]
        )
    save_json(directory / "clustering.json", hierarchy)
    clusters = []
    sample_folder = directory / "prototypes"
    sample_folder.mkdir(exist_ok=True)
    for group in range(len(centers)):
        member_idx = train_idx[labels == group]
        cluster_records = [records[i] for i in member_idx]
        count = int(np.floor(np.median([r["n"] for r in cluster_records]) + 0.5))
        nearest_idx = int(
            member_idx[
                np.argmin(np.linalg.norm(means[member_idx] - centers[group], axis=1))
            ]
        )
        medoid_idx = int(
            member_idx[descriptor_medoid(space.transform(all_descriptors[member_idx]))]
        )
        # Hold graph size fixed when comparing codes.
        center_prob = prototype_probabilities(model, centers[group], count, device)
        nearest_prob = prototype_probabilities(model, means[nearest_idx], count, device)
        density = float(np.median([all_metrics[i]["density"] for i in member_idx]))
        np.savez_compressed(
            sample_folder / f"cluster-{group:03d}-probabilities.npz",
            center=center_prob,
            nearest=nearest_prob,
        )
        sampling_seed = seed * 100000 + group * 100
        methods = {
            "center": sample_adjacencies(center_prob, config["samples"], sampling_seed),
            "nearest_latent": sample_adjacencies(
                nearest_prob, config["samples"], sampling_seed
            ),
            "density": sample_adjacencies(
                np.full((count, count), density), config["samples"], sampling_seed
            ),
            "actual_medoid": [adjacency(records[medoid_idx])],
        }
        result = {
            "cluster": group,
            "training_size": len(member_idx),
            "target_nodes": count,
            "exploratory": len(member_idx) < config["min_cluster_size"],
            "sampling_seed": sampling_seed,
            "training_member_ids": [records[i]["id"] for i in member_idx],
            "nearest_latent_id": records[nearest_idx]["id"],
            "actual_medoid_id": records[medoid_idx]["id"],
            "methods": {},
        }
        # Compare every method against the same held-out members.
        references = {"validation": [], "test": []}
        for index in np.flatnonzero(assignments == group):
            split = records[index]["split"]
            if split in references:
                references[split].append(all_metrics[index])

        sample_artifact = {}
        for name, samples in methods.items():
            graphs = [nx.from_numpy_array(sample, edge_attr=None) for sample in samples]
            sampled_metrics = [graph_metrics(g) for g in graphs]
            sample_artifact[name] = [
                {"graph": to_record(g), "metrics": safe_metrics(m)}
                for g, m in zip(graphs, sampled_metrics, strict=True)
            ]
            result["methods"][name] = {
                split: compare_samples(sampled_metrics, members, space)
                for split, members in references.items()
            }
        for split in ("validation", "test"):
            center_result = result["methods"]["center"][split]
            baseline = result["methods"]["actual_medoid"][split]
            result[f"{split}_center_minus_medoid"] = (
                center_result["distance_mean"] - baseline["distance_mean"]
                if "distance_mean" in center_result
                else None
            )
        save_json(sample_folder / f"cluster-{group:03d}.json", sample_artifact)
        clusters.append(result)
        print(
            f"prototype cluster={group} members={len(member_idx)} target-n={count}",
            flush=True,
        )
    diagnostics = reconstruction_diagnostics(
        model, [r for r in records if r["split"] == "test"], config, device, seed
    )
    summary = {
        "reconstruction": reconstruction,
        "clustering": clustering_scores,
        "clustering_status": hierarchy["status"],
        "training_reassignment_disagreement": hierarchy[
            "training_reassignment_disagreement"
        ],
        "clusters": clusters,
        "diagnostics": diagnostics,
        "assignments": [
            {"id": r["id"], "cluster": int(c)}
            for r, c in zip(records, assignments, strict=True)
        ],
        "limitations": [
            "Matching is approximate",
            "Descriptor distance is not graph equivalence",
            "Fixed-count samples cannot reproduce cluster size variability",
            "Independent edge sampling may miss joint structure",
            "Three seeds measure optimization variability on one dataset",
        ],
    }
    save_json(directory / "evaluation.json", summary)
    return summary
