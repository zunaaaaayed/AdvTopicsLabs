"""Shared paths, Lab 1 helpers and small I/O utilities for Lab 2."""

import csv
import sys
from pathlib import Path

import torch

LAB1 = Path(__file__).resolve().parents[2] / "Lab1"
LAB2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB1 / "src"))

from model import (  # noqa: E402
    ConvNet,
    environment_info,
    evaluate,
    file_sha256,
    load_model,
    make_loaders,
    seed_everything,
    write_json,
)

DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}

__all__ = [
    "ConvNet",
    "DTYPES",
    "LAB1",
    "LAB2",
    "environment_info",
    "evaluate",
    "file_sha256",
    "load_model",
    "make_loaders",
    "seed_everything",
    "write_json",
    "write_rows",
]


def write_rows(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
