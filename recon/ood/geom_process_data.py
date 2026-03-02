from __future__ import annotations

import os
from collections import defaultdict

import numpy as np
import torch
from scipy.stats import special_ortho_group
from torch_geometric.data import Data
from tqdm import tqdm

from recon.geom.data.data_processing import get_O3_attr


def angle_of_rotation(R_batch: torch.Tensor) -> torch.Tensor:
    if R_batch.ndim == 2:
        R_batch_proc = R_batch.unsqueeze(0)
    elif R_batch.ndim == 3 and R_batch.shape[1:] == (3, 3):
        R_batch_proc = R_batch
    else:
        raise ValueError(f"Input tensor must be of shape (N, 3, 3) or (3,3), got {R_batch.shape}")

    trace = torch.einsum("bii->b", R_batch_proc)
    angle_rad = torch.acos(torch.clamp((trace - 1.0) / 2.0, -1.0 + 1e-7, 1.0 - 1e-7))
    angles_deg = torch.rad2deg(angle_rad)
    return angles_deg.squeeze() if R_batch.ndim == 2 else angles_deg


def generate_ood_dataset(
    *,
    base_dataset_path: str,
    output_dataset_path: str,
    likelihood_score_threshold: float = 96.0,
    lmax_attr: int = 3,
):
    print(f"Using lmax_attr: {lmax_attr}")
    print(f"Loading base dataset from: {base_dataset_path}")

    base_dataset = torch.load(base_dataset_path)
    if not isinstance(base_dataset, list) or not all(isinstance(d, Data) for d in base_dataset):
        raise TypeError("Base dataset should be a list of torch_geometric.data.Data objects.")
    print(f"Loaded {len(base_dataset)} data points (conformers) from base dataset.")

    conformers_by_smiles = defaultdict(list)
    skipped_count = 0
    for d in tqdm(base_dataset, desc="Validating conformers"):
        required = ["smiles", "pos", "R_sample", "F_matrix", "x", "edge_index"]
        if not hasattr(d, "smiles") or not d.smiles:
            skipped_count += 1
            continue
        missing = [a for a in required if not hasattr(d, a)]
        if missing:
            skipped_count += 1
            continue

        if not isinstance(d.R_sample, torch.Tensor):
            try:
                d.R_sample = torch.tensor(d.R_sample, dtype=torch.float)
            except Exception:
                skipped_count += 1
                continue
        if not isinstance(d.F_matrix, torch.Tensor):
            try:
                d.F_matrix = torch.tensor(d.F_matrix, dtype=torch.float)
            except Exception:
                skipped_count += 1
                continue

        if d.R_sample.shape != (3, 3) or d.F_matrix.shape != (3, 3):
            skipped_count += 1
            continue

        conformers_by_smiles[d.smiles].append(d)

    if skipped_count:
        print(f"Skipped {skipped_count} conformers during validation.")

    all_ood_data_objects = []
    ood_samples_count = 0
    id_samples_count = 0

    for smiles, confs in tqdm(conformers_by_smiles.items(), desc="Processing molecules"):
        num = len(confs)
        if num == 0:
            continue
        rng = np.random.default_rng(0)
        rng.shuffle(confs)

        if num == 1:
            id_split = []
            ood_split = confs
        else:
            split_idx = num // 2
            id_split = confs[:split_idx]
            ood_split = confs[split_idx:]

        # ID samples
        for d in id_split:
            pos_id = d.pos.clone().cpu()
            R_id = d.R_sample.clone().cpu().float()
            F_true = d.F_matrix.clone().cpu().float()
            x_base = d.x.clone().cpu()
            edge_index = d.edge_index.clone().cpu()

            edge_attr, node_attr, edge_dist = get_O3_attr(pos_id, edge_index, lmax_attr=lmax_attr)
            angle_applied_deg = angle_of_rotation(R_id)

            id_samples_count += 1
            all_ood_data_objects.append(
                Data(
                    x=x_base,
                    pos=pos_id,
                    edge_index=edge_index,
                    edge_attr=edge_attr,
                    node_attr=node_attr,
                    additional_message_features=edge_dist,
                    F_true_canonical=F_true,
                    R_applied_to_canonical=R_id,
                    gt_is_ood=torch.tensor(False, dtype=torch.bool),
                    smiles=smiles,
                    original_R_sample=R_id,
                    angle_ood_deg=angle_applied_deg,
                )
            )

        # OOD candidates
        for d in ood_split:
            pos_base = d.pos.clone().cpu()
            R_sample_base = d.R_sample.clone().cpu().float()
            F_true = d.F_matrix.clone().cpu().float()
            x_base = d.x.clone().cpu()
            edge_index = d.edge_index.clone().cpu()

            coords_aligned = pos_base @ R_sample_base
            R_ood_np = special_ortho_group.rvs(3)
            R_ood = torch.tensor(R_ood_np, dtype=torch.float, device="cpu")
            pos_ood = coords_aligned @ R_ood.T

            edge_attr, node_attr, edge_dist = get_O3_attr(pos_ood, edge_index, lmax_attr=lmax_attr)
            angle_ood_deg = angle_of_rotation(R_ood)

            likelihood_score = torch.trace(F_true.T @ R_ood)
            is_ood = (likelihood_score < likelihood_score_threshold).item()
            if is_ood:
                ood_samples_count += 1
            else:
                id_samples_count += 1

            all_ood_data_objects.append(
                Data(
                    x=x_base,
                    pos=pos_ood,
                    edge_index=edge_index,
                    edge_attr=edge_attr,
                    node_attr=node_attr,
                    additional_message_features=edge_dist,
                    F_true_canonical=F_true,
                    R_applied_to_canonical=R_ood,
                    gt_is_ood=torch.tensor(is_ood, dtype=torch.bool),
                    smiles=smiles,
                    original_R_sample=R_sample_base,
                    angle_ood_deg=angle_ood_deg,
                )
            )

    print(f"Generated {len(all_ood_data_objects)} total samples.")
    print(f"OOD labeled: {ood_samples_count}")
    print(f"ID labeled: {id_samples_count}")

    out_dir = os.path.dirname(output_dataset_path)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    torch.save(all_ood_data_objects, output_dataset_path)
    print(f"Saved OOD dataset to: {output_dataset_path}")

