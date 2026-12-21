"""Experiment orchestration and reproducibility manifest."""

import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .data import generate_dataset
from .domain import DomainSchema, require_supported
from .evaluation import evaluate_run, matching_audit
from .io import file_hash, fingerprint, read_json, save_json
from .metrics import confounder_audit
from .report import create_run_report
from .training import train_model


def validate_config(config):
    for key in (
        "hidden",
        "latent",
        "decoder_hidden",
        "layers",
        "batch_size",
        "epochs",
        "patience",
        "matching_restarts",
        "matching_iterations",
        "samples",
        "threads",
        "min_cluster_size",
    ):
        if not isinstance(config.get(key), int) or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if len(config["split_counts"]) != 3 or min(config["split_counts"]) < 2:
        raise ValueError(
            "Three split counts of at least two graphs per family are required"
        )
    if not config["seeds"] or len(set(config["seeds"])) != len(config["seeds"]):
        raise ValueError("Provide distinct experiment seeds")
    if not config["variants"] or not set(config["variants"]) <= {"vae", "ae"}:
        raise ValueError("Variants must be vae and/or ae")
    if (
        config["warmup"] < 0
        or config["bootstrap_repeats"] < 0
        or config["learning_rate"] <= 0
    ):
        raise ValueError("Invalid training or bootstrap settings")


def source_hash():
    """Include every package module in the checkpoint compatibility check."""
    root = Path(__file__).parent
    return fingerprint({p.name: file_hash(p) for p in sorted(root.glob("*.py"))})


def run_experiment(config_path, output, device_name, allow_confounded=False):
    """Verify run identity before resuming any training or evaluation."""
    config = read_json(config_path)
    validate_config(config)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(config["threads"])
    device = torch.device(device_name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Select --device cpu.")
        # Intentionally executed only by an explicitly requested CUDA run.
        x = torch.ones((4, 4), device=device, requires_grad=True)
        (x @ x).sum().backward()
        torch.cuda.synchronize()
    packages = {
        p: version(p)
        for p in ("torch", "numpy", "scipy", "networkx", "scikit-learn", "matplotlib")
    }
    identity = {
        "config": config,
        "source_hash": source_hash(),
        "packages": packages,
        "device": device_name,
        "allow_confounded_data": allow_confounded,
    }
    manifest_path = output / "manifest.json"
    # Check compatibility before loading any checkpoints.
    if manifest_path.exists():
        previous = read_json(manifest_path)
        if previous["identity"] != identity:
            raise ValueError(
                "Output belongs to different code/config/dependencies/device. Use a new --output directory to preserve results."
            )
    else:
        save_json(
            manifest_path,
            {
                "identity": identity,
                "python": platform.python_version(),
                "platform": platform.platform(),
                "cuda_build": torch.version.cuda,
                "gpu": torch.cuda.get_device_name()
                if device.type == "cuda"
                else "not queried (CPU-only)",
                "schema": DomainSchema().to_dict(),
            },
        )
    dataset_path = output / "dataset.json"
    if dataset_path.exists():
        dataset = read_json(dataset_path)
        if fingerprint(dataset["records"]) != dataset["content_hash"]:
            raise ValueError("Dataset fingerprint mismatch")
    else:
        print("Generating and deduplicating synthetic graphs...", flush=True)
        dataset = generate_dataset(config, dataset_path)
    require_supported(DomainSchema(**dataset["schema"]))
    save_json(
        output / "dataset_fingerprint.json",
        {
            "file_sha256": file_hash(dataset_path),
            "content_hash": dataset["content_hash"],
        },
    )
    audit = confounder_audit(dataset["records"])
    save_json(output / "data_audit.json", audit)
    print(
        f"Size/density validation accuracy: {audit['validation_balanced_accuracy_size_density']:.3f} (chance 0.333)",
        flush=True,
    )
    if (
        audit["shortcut_flag"]
        and sum(config["split_counts"]) >= 100
        and not allow_confounded
    ):
        raise RuntimeError(
            "Strong size/density shortcut detected. Inspect data_audit.json and revise the data policy, or explicitly use --allow-confounded-data for an exploratory run."
        )
    save_json(output / "matching_audit.json", matching_audit())
    results = []
    for variant in config["variants"]:
        for seed in config["seeds"]:
            directory = output / f"{variant}-seed-{seed}"
            complete = directory / "complete.json"
            if complete.exists():
                print(f"Skipping completed {directory.name}", flush=True)
                results.append(read_json(complete))
                continue
            started = perf_counter()
            model, history = train_model(
                dataset["records"], config, variant, seed, device, directory
            )
            evaluation = evaluate_run(
                model, dataset["records"], config, device, directory, seed
            )
            create_run_report(directory)
            valid = [
                c
                for c in evaluation["clusters"]
                if c["test_center_minus_medoid"] is not None
            ]
            # Weight clusters by their held-out membership.
            total_members = sum(
                c["methods"]["center"]["test"]["reference_count"] for c in valid
            )
            weighted_delta = (
                sum(
                    c["test_center_minus_medoid"]
                    * c["methods"]["center"]["test"]["reference_count"]
                    for c in valid
                )
                / total_members
                if total_members
                else None
            )
            result = {
                "variant": variant,
                "seed": seed,
                "test_edge_bce": evaluation["reconstruction"]["test"]["mean_edge_bce"],
                "test_latent_ari": evaluation["clustering"]["test"]["latent"]["ari"],
                "test_center_minus_medoid": weighted_delta,
                "seconds_this_invocation": perf_counter() - started,
                "epochs": len(history),
                "first_epoch_seconds": history[0]["seconds"],
                "report": str(directory / "report.md"),
            }
            save_json(complete, result)
            results.append(result)
    aggregate = {}
    for variant in config["variants"]:
        runs = [r for r in results if r["variant"] == variant]
        aggregate[variant] = {}
        for key in ("test_edge_bce", "test_latent_ari", "test_center_minus_medoid"):
            values = [r[key] for r in runs if r[key] is not None]
            aggregate[variant][key] = {
                "mean": float(np.mean(values)) if values else None,
                "std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                "runs": len(values),
            }
    save_json(
        output / "summary.json",
        {
            "runs": results,
            "aggregate": aggregate,
            "data_audit": audit,
            "seed_interpretation": "optimization variability with a fixed dataset",
        },
    )
    lines = [
        "# Experiment summary",
        "",
        "CPU smoke results do not establish scientific quality. Full experiments include three training seeds on one frozen dataset.",
        "",
        f"Size/density shortcut flagged: {audit['shortcut_flag']}",
        "",
        "| Model | Seed | Test edge BCE | Test latent ARI | Center minus medoid |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in results:
        delta = row["test_center_minus_medoid"]
        delta_text = "n/a" if delta is None else f"{delta:.3f}"
        lines.append(
            f"| [{row['variant']}]({row['variant']}-seed-{row['seed']}/report.md) | {row['seed']} | {row['test_edge_bce']:.4f} | {row['test_latent_ari']:.3f} | {delta_text} |"
        )
    lines += [
        "",
        "Positive center-minus-medoid means generated prototypes are worse under the declared descriptor distance. See summary.json for variation across seeds and each run for per-cluster evidence.",
    ]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Finished. Report: {output / 'report.md'}", flush=True)
