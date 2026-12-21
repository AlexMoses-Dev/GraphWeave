"""Shared CPU isolation and the small experiment configuration."""

import os

# Tests must never reserve GPU memory, even after a CUDA wheel is installed.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

from pathlib import Path

import pytest
import torch

from graph_prototypes.io import read_json

torch.set_num_threads(2)


@pytest.fixture
def config():
    return read_json(Path(__file__).parents[1] / "configs" / "smoke.json")
