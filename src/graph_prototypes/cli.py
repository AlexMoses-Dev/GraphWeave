"""Run reproducible experiments; CPU is the safe default."""

import argparse
import os
from pathlib import Path


def main():
    """Parse commands before loading numerical libraries so CPU runs can hide CUDA."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser(
        "run",
        help="Generate, train, evaluate, and report; resume compatible checkpoints",
    )
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    run.add_argument(
        "--allow-confounded-data",
        action="store_true",
        help="Continue despite size/density shortcut warning; result remains flagged",
    )
    report = sub.add_parser(
        "report", help="Regenerate plots/report from saved results without training"
    )
    report.add_argument("directory", type=Path)
    args = parser.parse_args()
    # Set visibility before importing modules that load PyTorch.
    if args.command == "report" or args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    else:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if args.command == "report":
        from .report import create_run_report

        create_run_report(args.directory)
        return
    from .experiment import run_experiment

    run_experiment(args.config, args.output, args.device, args.allow_confounded_data)


if __name__ == "__main__":
    main()
