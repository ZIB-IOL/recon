from __future__ import annotations

import argparse
import os
from argparse import Namespace
from datetime import datetime

import numpy as np
import torch
import wandb


def normalize_angle_degrees_tensor(angle_deg, center_deg):
    """Normalize angle tensor to be relative to center tensor, wrapping to (-180, 180]."""
    diff_deg = angle_deg - center_deg
    diff_rad = torch.deg2rad(diff_deg)
    normalized_diff_rad = torch.atan2(torch.sin(diff_rad), torch.cos(diff_rad))
    return torch.rad2deg(normalized_diff_rad)


def config_to_str(config) -> str:
    attrs = vars(config)
    string_val = "Config: -----\n"
    string_val += "\n".join("%s: %s" % item for item in attrs.items())
    string_val += "\n----------"
    return string_val


def extract_dataset_name(path_test: str) -> str:
    """Extract dataset name from a test-path filename."""
    filename = os.path.basename(path_test)
    dataset_name = filename.replace("_test.pkl", "") if "pkl" in filename else filename.replace("_test.amat", "")
    valid_datasets = ["mnist", "mnist6090", "fashion_mnist", "fashion_gaussian_x3"]
    if dataset_name not in valid_datasets:
        raise ValueError(f"Unknown dataset: {dataset_name}. Must be one of: {valid_datasets}")
    return dataset_name


def setup_experiment_dir(config) -> str:
    """Create and setup an experiment directory."""
    while True:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:19]
        random_id = np.random.randint(1000, 3000)
        path_save = os.path.join(config.scratch_root, "saves", f"exp_{timestamp}_{random_id}")
        try:
            os.makedirs(path_save, exist_ok=False)
            break
        except FileExistsError:
            continue
    return path_save


def save_checkpoint(
    model,
    config,
    save_dir: str,
    checkpoint_name: str = "last",
    log_wandb: bool = True,
):
    """Save model state and config in the checkpoint schema."""
    checkpoint: dict[str, object] = {}
    checkpoint["model_state"] = model.module.state_dict() if isinstance(model, torch.nn.DataParallel) else model.state_dict()
    checkpoint["config"] = vars(config) if isinstance(config, argparse.Namespace) else config
    model_path = os.path.join(save_dir, f"{checkpoint_name}_model.pt")
    torch.save(checkpoint, model_path)
    if log_wandb:
        wandb.save(model_path, policy="now")


def load_model_standalone(module, checkpoint_path: str):
    """Load a model and config from a checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config_dict = checkpoint["config"]
    config = Namespace(**config_dict)

    state_dict = checkpoint["model_state"]
    state_dict = {k.replace("model.", ""): v for k, v in state_dict.items()}

    model = module(hparams=config)
    model.load_state_dict(state_dict, strict=False)

    if hasattr(model, "to_device"):
        model = model.to_device()
    model.eval()
    return model, config


def setup_model(module, config):
    """Initialize model on device and optionally load a checkpoint."""
    model = module(config)
    model = model.to_device()

    if getattr(config, "checkpoint_path", None):
        checkpoint = torch.load(config.checkpoint_path, map_location="cpu")
        state_dict = checkpoint["model_state"]
        state_dict = {k.replace("model.", ""): v for k, v in state_dict.items()}

        if not getattr(config, "load_full_model", False):
            state_dict = {
                k: v
                for k, v in state_dict.items()
                if "theta_function" not in k and "gamma_predictor" not in k
            }

        model.load_state_dict(state_dict, strict=False)

        if not getattr(config, "load_full_model", False):
            model.encoder.eval()
            model.decoder.eval()
            model.theta_function.train()

    return model


def log_metrics(metrics: dict, prefix: str):
    """Log metrics to W&B (if initialized)."""
    prefixed_metrics = {f"{prefix}/{k}": v for k, v in metrics.items()}
    wandb.log(prefixed_metrics)

