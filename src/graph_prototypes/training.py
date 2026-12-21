"""CPU/GPU training, atomic checkpoints, resumable epochs, and held-out scores."""

import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .io import save_json
from .matching import reconstruction_loss, structural_loss
from .model import DenseGraphVAE, batch_graphs
from .motif_objective import TERMS, fidelity_terms, validate_weights, weighted_terms


def atomic_checkpoint(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    # Keep the previous checkpoint until the new file is complete.
    torch.save(value, temporary)
    temporary.replace(path)


def seed_everything(seed, device):
    random.seed(seed)
    np.random.seed(seed)
    # CPU-only path deliberately never queries or seeds CUDA.
    torch.random.default_generator.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)


@torch.no_grad()
def evaluate_reconstruction(model, records, config, device, seed):
    model.eval()
    config = {**config, **config.get("evaluation_matching", {})}
    totals, per_edges, kl_values, times = [], [], [], []
    motif_values = {key: [] for key in TERMS}
    measure_motifs = bool(
        config.get("selection_motif_weights") or config.get("motif_weights")
    )
    for start in range(0, len(records), config["batch_size"]):
        adj, sizes = batch_graphs(
            records[start : start + config["batch_size"]], model.max_nodes, device
        )
        logits, mean, logvar = model(adj, sizes, stochastic=False)
        total, edge, elapsed = reconstruction_loss(
            logits, adj, sizes, config, seed + start
        )
        totals.extend(total.cpu().tolist())
        per_edges.extend(edge.cpu().tolist())
        kl_values.extend(
            (0.5 * (mean.square() + logvar.exp() - 1 - logvar)).cpu().tolist()
        )
        times.append(elapsed)
        if measure_motifs:
            terms = fidelity_terms(logits, adj, sizes)
            for key, value in terms.items():
                motif_values[key].extend(value.cpu().tolist())
        if config.get("log_every_batches") and (
            (start // config["batch_size"] + 1) % config["log_every_batches"] == 0
            or start + config["batch_size"] >= len(records)
        ):
            print(
                f"    evaluation {min(start + config['batch_size'], len(records))}/{len(records)} | edge BCE={np.mean(per_edges):.5f} | matching={sum(times):.1f}s",
                flush=True,
            )
    result = {
        "bce_per_graph": totals,
        "bce_per_edge": per_edges,
        "mean_bce": float(np.mean(totals)),
        "mean_edge_bce": float(np.mean(per_edges)),
        "kl_per_dimension": np.mean(kl_values, axis=0).tolist(),
        "matching_seconds": sum(times),
    }
    if measure_motifs:
        result["motif_terms"] = {
            key: float(np.mean(value)) for key, value in motif_values.items()
        }
        weights = config.get("selection_motif_weights", {})
        result["selection_score"] = result["mean_edge_bce"] + sum(
            weights.get(key, 0) * value for key, value in result["motif_terms"].items()
        )
    return result


def train_model(records, config, variant, seed, device, directory):
    """Resume from the last epoch and select weights using validation scores."""
    validate_weights(config.get("motif_weights", {}))
    validate_weights(config.get("selection_motif_weights", {}))
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    train = [r for r in records if r["split"] == "train"]
    validation = [r for r in records if r["split"] == "validation"]
    seed_everything(seed, device)
    model = DenseGraphVAE(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    history, start_epoch, best, stale = [], 0, float("inf"), 0
    last_path = directory / "last.pt"
    if last_path.exists():
        checkpoint = torch.load(last_path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        history, start_epoch = checkpoint["history"], checkpoint["epoch"] + 1
        best, stale = checkpoint["best"], checkpoint["stale"]
        print(
            f"Resuming after epoch {start_epoch}: best validation selection score={best:.5f}, patience={stale}/{config['patience']}",
            flush=True,
        )
        # Model setup consumes random numbers, so restore sampling last.
        torch.set_rng_state(checkpoint["torch_rng"].cpu())
        if device.type == "cuda" and checkpoint.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all([s.cpu() for s in checkpoint["cuda_rng"]])
    for epoch in range(start_epoch, config["epochs"]):
        if stale >= config["patience"]:
            print(
                f"Early stop: {stale} eligible epochs without improvement; restoring best checkpoint.",
                flush=True,
            )
            break
        model.train()
        order = np.random.default_rng(seed + epoch).permutation(len(train))
        beta = min(1.0, epoch / max(1, config["warmup"])) if variant == "vae" else 0.0
        started = perf_counter()
        loss_sum, matching_time = 0.0, 0.0
        component_totals = np.zeros(4)
        motif_totals = np.zeros(len(TERMS))
        seen = 0
        print(
            f"{variant} seed={seed} epoch {epoch + 1}/{config['epochs']} | beta={beta:.3f} | training {len(train)} graphs",
            flush=True,
        )
        for start in range(0, len(order), config["batch_size"]):
            batch = [train[i] for i in order[start : start + config["batch_size"]]]
            adj, sizes = batch_graphs(batch, model.max_nodes, device)
            optimizer.zero_grad(set_to_none=True)
            logits, mean, logvar = model(adj, sizes, stochastic=variant == "vae")
            recon, edge_bce, elapsed = reconstruction_loss(
                logits, adj, sizes, config, seed + epoch * len(train) + start
            )
            kl = 0.5 * (mean.square() + logvar.exp() - 1 - logvar).sum(-1)
            density, degree = (
                structural_loss(logits, adj, sizes)
                if config.get("structural_weight", 0)
                else (torch.zeros_like(recon), torch.zeros_like(recon))
            )
            pairs = sizes * (sizes - 1) / 2
            auxiliary = config.get("structural_weight", 0) * pairs * (density + degree)
            motif = (
                fidelity_terms(logits, adj, sizes)
                if config.get("motif_weights") or config.get("selection_motif_weights")
                else None
            )
            if motif is not None:
                auxiliary = auxiliary + pairs * weighted_terms(
                    motif, config.get("motif_weights", {})
                )
                density, degree = motif["density"], motif["degree"]
            loss = (recon + beta * kl + auxiliary).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
            # Weight the last batch by its actual size.
            loss_sum += float(loss.detach()) * len(batch)
            matching_time += elapsed
            component_totals += np.array(
                [
                    float(edge_bce.detach().sum()),
                    float(kl.detach().sum()),
                    float(density.detach().sum()),
                    float(degree.detach().sum()),
                ]
            )
            seen += len(batch)
            if motif is not None:
                motif_totals += np.array(
                    [float(motif[key].detach().sum()) for key in TERMS]
                )
            batch_number = start // config["batch_size"] + 1
            if batch_number % config.get("log_every_batches", 25) == 0 or seen == len(
                train
            ):
                edge_bce, mean_kl, density_mse, degree_mse = component_totals / seen
                print(
                    f"  train {seen}/{len(train)} ({100 * seen / len(train):.0f}%) | edge BCE={edge_bce:.4f} KL={mean_kl:.2f} | density MSE={density_mse:.5f} degree MSE={degree_mse:.5f} | elapsed={perf_counter() - started:.1f}s matching={matching_time:.1f}s",
                    flush=True,
                )
                if motif is not None:
                    print(
                        "    fidelity terms: "
                        + ", ".join(
                            f"{key}={value:.5f}"
                            for key, value in zip(TERMS, motif_totals / seen)
                        ),
                        flush=True,
                    )
        print(
            f"  validating {len(validation)} graphs with fixed evaluation matcher...",
            flush=True,
        )
        # Use the same matching starts across epochs.
        val = evaluate_reconstruction(model, validation, config, device, seed=81000)
        elapsed_epoch = perf_counter() - started
        row = {
            "epoch": epoch,
            "beta": beta,
            "train_loss": loss_sum / seen,
            "validation_bce": val["mean_bce"],
            "validation_edge_bce": val["mean_edge_bce"],
            "kl_per_dimension": val["kl_per_dimension"],
            "seconds": elapsed_epoch,
            "matching_seconds": matching_time + val["matching_seconds"],
        }
        row["train_components"] = dict(
            zip(
                ("edge_bce", "kl", "density_mse", "degree_mse"),
                (component_totals / seen).tolist(),
            )
        )
        if config.get("motif_weights") or config.get("selection_motif_weights"):
            row["train_motif_terms"] = dict(zip(TERMS, (motif_totals / seen).tolist()))
        if "motif_terms" in val:
            row["validation_motif_terms"] = val["motif_terms"]
            row["validation_selection_score"] = val["selection_score"]
            print(
                f"  validation structural selection score={val['selection_score']:.5f} | {val['motif_terms']}",
                flush=True,
            )
        history.append(row)
        # VAE checkpoints compete only after warm-up, unless the run is shorter.
        eligible = (
            epoch >= min(config["warmup"], config["epochs"] - 1) or variant == "ae"
        )
        selection_score = (
            val["selection_score"]
            if config.get("selection_motif_weights")
            else val["mean_bce"]
        )
        improved = eligible and selection_score < best
        if improved:
            best, stale = selection_score, 0
            atomic_checkpoint(
                directory / "best.pt",
                {
                    "model": model.state_dict(),
                    "config": config,
                    "variant": variant,
                    "seed": seed,
                    "epoch": epoch,
                    "schema_version": 1,
                    "model_version": 1,
                },
            )
        elif eligible:
            stale += 1
        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "history": history,
            "best": best,
            "stale": stale,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all()
            if device.type == "cuda"
            else None,
        }
        atomic_checkpoint(last_path, checkpoint)
        save_json(directory / "history.json", history)
        print(
            f"{variant} seed={seed} epoch={epoch + 1}/{config['epochs']} val-edge-BCE={val['mean_edge_bce']:.4f} val-total-BCE={val['mean_bce']:.2f} | {'NEW BEST' if improved else 'warm-up' if not eligible else 'no improvement'} | patience={stale}/{config['patience']} | seconds={elapsed_epoch:.1f}",
            flush=True,
        )
    model.load_state_dict(
        torch.load(directory / "best.pt", map_location=device, weights_only=True)[
            "model"
        ]
    )
    return model, history


@torch.no_grad()
def encode_records(model, records, config, device):
    model.eval()
    means, logvars = [], []
    for start in range(0, len(records), config["batch_size"]):
        adj, counts = batch_graphs(
            records[start : start + config["batch_size"]], model.max_nodes, device
        )
        mean, logvar = model.encode(adj, counts)
        means.append(mean.cpu().numpy())
        logvars.append(logvar.cpu().numpy())
    return np.concatenate(means), np.concatenate(logvars)
