"""Shared paths, Lab 1 helpers and small utilities for Lab 3."""

import copy
import csv
import sys
from pathlib import Path

import torch

LAB3 = Path(__file__).resolve().parents[1]
LAB1 = LAB3.parent / "Lab1"
sys.path.insert(0, str(LAB1 / "src"))
sys.path.insert(0, str(LAB3))

from model import (  # noqa: E402
    ConvNet,
    environment_info,
    file_sha256,
    load_model,
    seed_everything,
    write_json,
)

__all__ = [
    "LAB1",
    "LAB3",
    "ConvNet",
    "EmbeddingNet",
    "environment_info",
    "file_sha256",
    "load_model",
    "seed_everything",
    "snapshot",
    "write_json",
    "write_rows",
]


class EmbeddingNet(torch.nn.Module):
    """ConvNet without its classifier, plus Linear(512, dim) and L2 normalisation."""

    def __init__(self, backbone=None, dim=512):
        super().__init__()
        backbone = backbone or ConvNet()
        self.features, self.pool = backbone.features, backbone.pool
        self.head = torch.nn.Linear(512, dim)

    def forward(self, x):
        embedding = self.head(self.pool(self.features(x)).flatten(1))
        return torch.nn.functional.normalize(embedding, dim=1)


def snapshot(model):
    return {k: v.detach().clone() for k, v in copy.deepcopy(model.state_dict()).items()}


def write_rows(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
