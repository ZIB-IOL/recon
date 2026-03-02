from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path
from typing import Any


def flatten_wandb_sweep_config(raw_cfg: dict[str, Any]) -> dict[str, Any]:
    """Convert W&B-sweep-style dicts into a plain dict.

    Accepts either:
    - Plain JSON: {"lr": 1e-3, ...}
    - W&B sweep: {"lr": {"value": 1e-3, ...}, ...}
    """
    flat: dict[str, Any] = {}
    for key, val in raw_cfg.items():
        if isinstance(val, dict) and "value" in val:
            flat[key] = val["value"]
        else:
            flat[key] = val
    return flat


def load_json_config(path: str | Path, *, flatten_wandb: bool = True) -> dict[str, Any]:
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    if flatten_wandb and isinstance(raw, dict):
        return flatten_wandb_sweep_config(raw)
    if not isinstance(raw, dict):
        raise TypeError(f"Expected JSON object at {p}, got {type(raw).__name__}")
    return raw


def update_namespace(ns: Namespace, overrides: dict[str, Any]) -> Namespace:
    for k, v in overrides.items():
        setattr(ns, k, v)
    return ns

