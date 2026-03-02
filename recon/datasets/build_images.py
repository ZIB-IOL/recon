from __future__ import annotations

import json
import os
from typing import Any

import numpy as np

from recon.datasets.images import create_dataset


def _load_cfg(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _to_int_keyed_map(d: dict) -> dict[int, float]:
    return {int(k): float(v) for k, v in d.items()}


def _resolve_path(root: str, p: str) -> str:
    if os.path.isabs(p):
        return p
    return os.path.normpath(os.path.join(root, p))


def build_images_dataset_from_config(config_path: str) -> None:
    """Build rotated MNIST/Fashion datasets as specified by a dataset config JSON."""
    cfg = _load_cfg(config_path)
    np.random.seed(int(cfg.get("seed", 0)))

    scratch_root = cfg.get("scratch_root", ".")
    inputs_root = cfg.get("inputs_root", scratch_root)
    outputs_root = cfg.get("outputs_root", scratch_root)
    dataset = cfg["dataset"]
    dist_cfg = cfg["distribution"]

    if dist_cfg["type"] == "uniform_by_class":
        theta_map = _to_int_keyed_map(dist_cfg["theta_deg"])
        distribution = {"type": "uniform", "params": {lbl: {"theta": float(theta_map[lbl])} for lbl in range(10)}}
    elif dist_cfg["type"] == "gaussian_by_class":
        mean_map = _to_int_keyed_map(dist_cfg["mean_deg"])
        std_map = _to_int_keyed_map(dist_cfg["std_deg"])
        distribution = {
            "type": "gaussian",
            "params": {lbl: {"mean": float(mean_map[lbl]), "std": float(std_map[lbl])} for lbl in range(10)},
        }
    else:
        raise ValueError(f"Unknown distribution.type: {dist_cfg['type']}")

    outs = cfg["outputs"]
    train_out = _resolve_path(outputs_root, outs["train_pkl"])
    test_out = _resolve_path(outputs_root, outs["test_pkl"])

    if dataset == "mnist":
        ins = cfg["inputs"]
        train_amat = _resolve_path(inputs_root, ins["train_amat"])
        test_amat = _resolve_path(inputs_root, ins["test_amat"])
        create_dataset(path_dataset=train_amat, path_save=train_out, distribution=distribution, dataset="mnist", train=True)
        create_dataset(path_dataset=test_amat, path_save=test_out, distribution=distribution, dataset="mnist", train=False)
    elif dataset == "fashion_mnist":
        create_dataset(path_dataset=None, path_save=train_out, distribution=distribution, dataset="fashion_mnist", train=True)
        create_dataset(path_dataset=None, path_save=test_out, distribution=distribution, dataset="fashion_mnist", train=False)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

