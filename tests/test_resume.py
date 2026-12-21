"""Compare resumed and uninterrupted training under identical seeds."""

import networkx as nx
import pytest
import torch

from graph_prototypes import training
from graph_prototypes.domain import to_record


@pytest.mark.parametrize("structural_weight", [0, 0.1, "motif"])
def test_interrupted_training_resumes_identically_on_cpu(
    tmp_path, config, monkeypatch, structural_weight
):
    config = {
        **config,
        "max_nodes": 6,
        "epochs": 3,
        "warmup": 1,
        "batch_size": 2,
        "structural_weight": 0 if structural_weight == "motif" else structural_weight,
    }
    if structural_weight == "motif":
        weights = {"density": 0.1, "degree": 0.1, "triangles": 0.05, "closure": 0.1}
        config.update(motif_weights=weights, selection_motif_weights=weights)
    records = [
        to_record(nx.path_graph(5), split="train"),
        to_record(nx.cycle_graph(6), split="train"),
        to_record(nx.star_graph(4), split="validation"),
    ]

    def forbidden(*args, **kwargs):
        raise AssertionError("CPU training touched CUDA")

    monkeypatch.setattr(torch.cuda, "is_available", forbidden)
    # Distinct functions avoid colliding in PyTorch's lazy Dynamo rule registry.
    monkeypatch.setattr(
        torch.cuda,
        "manual_seed_all",
        lambda *args, **kwargs: forbidden(*args, **kwargs),
    )
    full, _ = training.train_model(
        records, config, "vae", 12, torch.device("cpu"), tmp_path / "full"
    )
    original = training.atomic_checkpoint

    def interrupt(path, checkpoint):
        original(path, checkpoint)
        if path.name == "last.pt" and checkpoint["epoch"] == 0:
            raise InterruptedError("simulated interruption")

    monkeypatch.setattr(training, "atomic_checkpoint", interrupt)
    with pytest.raises(InterruptedError):
        training.train_model(
            records, config, "vae", 12, torch.device("cpu"), tmp_path / "resumed"
        )
    monkeypatch.setattr(training, "atomic_checkpoint", original)
    resumed, history = training.train_model(
        records, config, "vae", 12, torch.device("cpu"), tmp_path / "resumed"
    )
    assert len(history) == 3
    for name, value in full.state_dict().items():
        torch.testing.assert_close(resumed.state_dict()[name], value, rtol=0, atol=0)
