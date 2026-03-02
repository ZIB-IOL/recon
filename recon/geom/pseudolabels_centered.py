from __future__ import annotations

import gc
import os
import time
from typing import Optional

import numpy as np
import torch
import wandb
from torch_geometric.loader import DataLoader

from recon.geom.data.matrix_fisher import estimate_matrix_fisher


def compute_pseudolabels(
    encoder,
    dataset_path: str,
    *,
    device: str = "cuda",
    output_path: Optional[str] = None,
    n_neighbors: int = 25,
    save_dataset: bool = False,
    output_suffix: str = "ssl",
    log_wandb: bool = True,
    batch_size: int = 256,
    max_dataset_chunk: int = 2000,
):
    """Compute centered (RECON) pseudolabels for GEOM/QM9.

    Stores per-sample:
    - `F_pseudolabel`: 3x3 Matrix-Fisher parameter matrix (reoriented)
    - `R_mode`: 3x3 centering transform Γ̂

    Notes:
    - Computes centered pseudolabels and stores both `F_pseudolabel` and `R_mode`.
    """
    dataset = torch.load(dataset_path)
    dataset_size = len(dataset)

    encoder.eval()

    num_chunks = (dataset_size + max_dataset_chunk - 1) // max_dataset_chunk

    # ---------------- PHASE 1: embeddings + rotations ----------------
    total_start_time = time.time()
    phase1_start_time = time.time()
    if torch.cuda.is_available():
        try:
            torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass

    all_embeddings = []
    all_rotations = []

    for chunk_idx in range(num_chunks):
        start_idx = chunk_idx * max_dataset_chunk
        end_idx = min((chunk_idx + 1) * max_dataset_chunk, dataset_size)
        chunk_dataset = dataset[start_idx:end_idx]
        chunk_dataloader = DataLoader(chunk_dataset, batch_size=batch_size, shuffle=False)

        chunk_embeddings = []
        chunk_rotations = []
        with torch.no_grad():
            for batch in chunk_dataloader:
                if hasattr(batch, "x_atom"):
                    batch.x = batch.x_atom
                batch = batch.to(device)
                z_inv, R_out, _t = encoder(batch)
                chunk_embeddings.append(z_inv.cpu())
                chunk_rotations.append(R_out.cpu())
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        chunk_embeddings = torch.cat(chunk_embeddings, dim=0)
        chunk_rotations = torch.cat(chunk_rotations, dim=0)
        all_embeddings.append(chunk_embeddings)
        all_rotations.append(chunk_rotations)

        del chunk_embeddings, chunk_rotations
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    all_embeddings = torch.cat(all_embeddings, dim=0)  # [N, d]
    all_rotations = torch.cat(all_rotations, dim=0)    # [N, 3, 3]

    phase1_time_s = time.time() - phase1_start_time
    peak_mem_bytes = 0
    if torch.cuda.is_available():
        try:
            peak_mem_bytes = torch.cuda.max_memory_allocated()
        except Exception:
            peak_mem_bytes = 0
    if log_wandb:
        wandb.log(
            {
                "pseudolabels/phase1_time_s": phase1_time_s,
                "pseudolabels/phase1_peak_mem_gb": peak_mem_bytes / 1e9,
            }
        )

    # ---------------- PHASE 2: kNN + MF estimation ----------------
    phase2_start = time.time()
    norm_embeddings = all_embeddings / all_embeddings.norm(dim=1, keepdim=True)
    all_rot_np = all_rotations.numpy()

    for chunk_idx in range(num_chunks):
        start_idx = chunk_idx * max_dataset_chunk
        end_idx = min((chunk_idx + 1) * max_dataset_chunk, dataset_size)
        chunk_norm_embeddings = norm_embeddings[start_idx:end_idx]

        # cosine distance = 1 - sim
        distance_matrix = torch.zeros(end_idx - start_idx, len(norm_embeddings))
        batch_size_sim = 512
        for i in range(0, chunk_norm_embeddings.size(0), batch_size_sim):
            end_i = min(i + batch_size_sim, chunk_norm_embeddings.size(0))
            chunk_batch = chunk_norm_embeddings[i:end_i]
            sim = torch.mm(chunk_batch, norm_embeddings.t())
            distance_matrix[i:end_i] = 1.0 - sim

        # mask self
        mask = torch.zeros_like(distance_matrix, dtype=torch.bool)
        for i in range(distance_matrix.shape[0]):
            mask[i, start_idx + i] = True
        distance_matrix.masked_fill_(mask, 2.0)

        _, nn_indices = torch.topk(distance_matrix, n_neighbors, dim=1, largest=False)
        nn_indices_np = nn_indices.cpu().numpy()

        for i in range(end_idx - start_idx):
            neighbor_indices = nn_indices_np[i]
            neighbor_rotations = all_rot_np[neighbor_indices]
            try:
                F_est, R_mode = estimate_matrix_fisher(neighbor_rotations)
                reoriented = np.matmul(neighbor_rotations, R_mode.T)
                F_est_reoriented, _ = estimate_matrix_fisher(reoriented)
            except Exception as e:
                print(f"Error estimating MF for sample {start_idx + i}: {e}")
                F_est_reoriented = np.eye(3)
                R_mode = np.eye(3)

            dataset[start_idx + i].F_pseudolabel = torch.tensor(F_est_reoriented, dtype=torch.float32)
            dataset[start_idx + i].R_mode = torch.tensor(R_mode, dtype=torch.float32)

        del distance_matrix, mask, nn_indices, nn_indices_np
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    phase2_time_s = time.time() - phase2_start
    total_time_s = time.time() - total_start_time
    if log_wandb:
        wandb.log(
            {
                "pseudolabels/phase2_time_s": phase2_time_s,
                "pseudolabels/total_time_s": total_time_s,
            }
        )

    if save_dataset:
        save_to = output_path if output_path is not None else dataset_path.replace(".pt", f"_{output_suffix}.pt")
        os.makedirs(os.path.dirname(save_to) or ".", exist_ok=True)
        torch.save(dataset, save_to)
        return save_to

    return output_path

