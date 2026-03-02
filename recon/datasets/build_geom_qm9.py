from __future__ import annotations

import json
import os
import random
from typing import Any

import numpy as np

from recon.geom.data import data_processing as dp
from recon.geom.data.matrix_fisher import create_axis_aligned_F
from recon.geom.process_geom import align_dataset


def _load_cfg(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_geom_qm9_dataset_from_config(config_path: str) -> None:
    """Build GEOM/QM9 dataset + aligned gt_aligned_{split}.pt from a config JSON."""
    cfg = _load_cfg(config_path)

    seed = int(cfg.get("seed", 0))
    random.seed(seed)
    np.random.seed(seed)

    scratch_root = cfg.get("scratch_root", ".")
    dataset_root = os.path.join(scratch_root, "datasets")

    print(f"[geom-builder] config: {config_path}")
    print(f"[geom-builder] scratch_root: {scratch_root}")

    filt = cfg["filters"]
    min_n = int(filt["min_n_conformers"])
    max_n = filt.get("max_n_conformers", None)
    rmsd = float(filt["rmsd_threshold_angstrom"])
    print(f"[geom-builder] filters: min_n_conformers={min_n} max_n_conformers={max_n} rmsd={rmsd}")

    # Inputs
    summary_path = os.path.join(scratch_root, cfg["inputs"]["summary_qm9_json"])
    print(f"[geom-builder] reading summary: {summary_path}")
    with open(summary_path, "r", encoding="utf-8") as f:
        qm9_summary = json.load(f)

    subset_paths = dp.filter_by_n_of_conformers(
        qm9_summary,
        min_n_conformers=min_n,
        max_n_conformers=max_n,
        dataset_root=dataset_root,
    )
    print(f"[geom-builder] subset pickle files: {len(subset_paths)}")

    # Augmentation F matrices
    aug = cfg["augmentation"]["matrix_fisher"]
    axes = list(aug["axes"])
    main_s = float(aug["main_s"])
    other_s = float(aug["other_s"])
    F_matrices = [create_axis_aligned_F(ax, main_s=main_s, other_s=other_s) for ax in axes]
    print(f"[geom-builder] augmentation axes={axes} main_s={main_s} other_s={other_s}")

    # Output dirs
    out_dataset_dir = os.path.join(scratch_root, cfg["outputs"]["dataset_dir"])
    os.makedirs(out_dataset_dir, exist_ok=True)
    print(f"[geom-builder] writing base dataset to: {out_dataset_dir}")

    graph_cfg = cfg["graph_construction"]
    dp.create_dataset(
        subset_paths,
        path_save=out_dataset_dir,
        min_n_conformers=min_n,
        rmsd_threshold=rmsd,
        F_matrices=F_matrices,
        radius=float(graph_cfg["radius"]),
        lmax_attr=int(graph_cfg["lmax_attr"]),
    )

    # Align splits for benchmark/training
    canon_dir = os.path.join(scratch_root, cfg["outputs"]["canonicalization_benchmark_dir"])
    os.makedirs(canon_dir, exist_ok=True)
    prefix = cfg["outputs"].get("aligned_prefix", "gt_aligned")
    print(f"[geom-builder] aligning splits into: {canon_dir} (prefix={prefix})")

    base = os.path.basename(out_dataset_dir.rstrip("/"))
    for split in ("train", "val", "test"):
        in_path = os.path.join(out_dataset_dir, f"{base}_{split}.pt")
        out_path = os.path.join(canon_dir, f"{prefix}_{split}.pt")
        align_dataset(in_path, out_path, lmax_attr=int(graph_cfg["lmax_attr"]))

