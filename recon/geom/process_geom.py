from __future__ import annotations

import os
from tqdm import tqdm

import torch
from torch_geometric.data import Data

from recon.geom.data.data_processing import get_O3_attr

LMAX_DEFAULT = 3


def align_dataset(in_path: str, out_path: str, lmax_attr: int = LMAX_DEFAULT):
    """Revert rotations in conformers back to canonical orientation."""
    print(f"Loading augmented dataset from: {in_path}")
    data_list: list[Data] = torch.load(in_path)
    if not isinstance(data_list, list) or not all(isinstance(d, Data) for d in data_list):
        raise TypeError("Expected a list of torch_geometric.data.Data objects.")
    print(f"  {len(data_list)} conformers loaded.")

    aligned_data: list[Data] = []
    skipped = 0

    for d in tqdm(data_list, desc="Aligning conformers"):
        if not hasattr(d, "pos") or not hasattr(d, "edge_index"):
            skipped += 1
            continue
        if hasattr(d, "R_sample"):
            R_applied = torch.as_tensor(d.R_sample, dtype=torch.float)
        else:
            skipped += 1
            continue

        pos_rot = d.pos.cpu().float()
        if R_applied.shape != (3, 3):
            skipped += 1
            continue

        pos_aligned = pos_rot @ R_applied
        edge_attr, node_attr, edge_dist = get_O3_attr(pos_aligned, d.edge_index, lmax_attr=lmax_attr)

        new_data = Data(
            x=d.x.clone(),
            pos=pos_aligned,
            edge_index=d.edge_index.clone(),
            edge_attr=edge_attr,
            node_attr=node_attr,
            additional_message_features=edge_dist,
            F_true=getattr(d, "F_true", None),
            R_sample=getattr(d, "R_sample", None),
            smiles=getattr(d, "smiles", None),
        )

        aligned_data.append(new_data)

    print(f"Aligned {len(aligned_data)} conformers (skipped {skipped}).")

    out_dir = os.path.dirname(out_path)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    torch.save(aligned_data, out_path)
    print(f"Saved aligned dataset to: {out_path}")

