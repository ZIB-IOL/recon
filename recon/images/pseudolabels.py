from __future__ import annotations

import time

import numpy as np
import torch
import wandb
from scipy.stats import circmean
from tqdm import tqdm


def compute_embeddings_and_rotations(model, dataloader):
    """Compute invariant embeddings and predicted rotations for all elements."""
    print("Computing embeddings for the training dataset")
    embeddings_list = []
    rotations_list = []
    labels_list = []
    indices_list = []

    model.eval()
    with torch.no_grad():
        for batch_data in tqdm(dataloader):
            x, label, b_indices = batch_data
            x = x.to(model.device)
            emb, v = model.encoder(x)
            rot = model.get_rotation_matrix(v)
            degrees = model.get_degrees(rot).squeeze()
            embeddings_list.append(emb.detach().cpu())
            rotations_list.append(degrees.detach().cpu())
            labels_list.append(label.cpu())
            indices_list.append(b_indices.cpu())

    all_embeddings = torch.cat(embeddings_list, dim=0)
    all_rotations = torch.cat(rotations_list, dim=0)
    all_labels = torch.cat(labels_list, dim=0)
    all_indices = torch.cat(indices_list, dim=0)
    return all_embeddings, all_rotations, all_labels, all_indices


def compute_pairwise_distances(embeddings):
    """Compute pairwise cosine distances between embeddings."""
    norm_embeddings = embeddings / embeddings.norm(dim=1, keepdim=True)
    cosine_sim = torch.mm(norm_embeddings, norm_embeddings.t())
    distance_matrix = 1.0 - cosine_sim
    distance_matrix.fill_diagonal_(2.0)
    return distance_matrix


def calculate_circular_mean_degrees(angles_degrees):
    """Calculates the circular mean for angles given in degrees."""
    if not isinstance(angles_degrees, np.ndarray):
        angles_degrees = np.array(angles_degrees)
    if angles_degrees.size == 0:
        return 0.0
    angles_radians = np.radians(angles_degrees)
    mean_radians = circmean(angles_radians + 1e-9, high=np.pi, low=-np.pi)
    mean_degrees = np.degrees(mean_radians)
    if np.isnan(mean_degrees):
        return 0.0
    return mean_degrees


def normalize_angle_degrees(angle, center):
    """Normalize angle to be relative to center, handling wrap-around (-180 to 180)."""
    diff = angle - center
    normalized_diff = np.degrees(np.arctan2(np.sin(np.radians(diff)), np.cos(np.radians(diff))))
    return normalized_diff


def _estimate_theta(angles_centered: np.ndarray, estimator_choice: str) -> float:
    """Estimate θ from centered angles with the selected estimator."""
    if angles_centered.size == 0:
        return 0.0

    try:
        abs_angles = np.abs(angles_centered)
        mean_abs = np.mean(abs_angles)
        std_abs = np.std(abs_angles)
        threshold = mean_abs + 2 * (std_abs + 1e-6)
        angles_no_outliers = angles_centered[abs_angles <= threshold]
        angles_use = angles_no_outliers
        if angles_use.size == 0:
            return 0.0

        if estimator_choice == "moments_outliers":
            return float(np.sqrt(max(0.0, 3 * np.var(angles_use))))
        if estimator_choice == "gaussian_no_outliers":
            return float(np.std(angles_use))
        raise ValueError(f"Unknown estimator: {estimator_choice}")
    except Exception as e:
        print(f"Estimator error: {e}")
        return 0.0


def generate_pseudolabels(
    model,
    dataloader,
    config,
    *,
    print_debug: bool = False,
):
    """Generate θ/γ pseudolabels for training (images, centered/RECON only)."""
    total_start_time = time.time()

    if torch.cuda.is_available():
        try:
            torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass

    phase1_start_time = time.time()
    embeddings, rotations, labels, indices = compute_embeddings_and_rotations(model, dataloader)
    phase1_time_s = time.time() - phase1_start_time

    peak_mem_bytes = 0
    if torch.cuda.is_available():
        try:
            peak_mem_bytes = torch.cuda.max_memory_allocated()
        except Exception:
            peak_mem_bytes = 0
    print(f"[Timing] Phase 1 (embeddings + rotations) took {phase1_time_s:.2f}s; "
          f"peak GPU memory {peak_mem_bytes/1e9:.3f} GB")
    if getattr(config, "log_wandb", False):
        wandb.log({
            "pseudolabels_img/phase1_time_s": phase1_time_s,
            "pseudolabels_img/phase1_peak_mem_gb": peak_mem_bytes / 1e9,
        })

    num_samples = embeddings.shape[0]
    rotations_np = rotations.numpy()

    print("Step 2: Computing pairwise distances and finding neighbors…")
    phase2_start_time = time.time()
    distances = compute_pairwise_distances(embeddings)
    _, nn_indices = torch.topk(distances, config.n_nearest_neig, dim=-1, largest=False)
    nn_indices = nn_indices.cpu().numpy()

    try:
        labels_np = labels.numpy()
        hit_rates = []
        for i in range(num_samples):
            neigh = nn_indices[i]
            if len(neigh) == 0:
                hit_rates.append(0.0)
                continue
            same = np.sum(labels_np[neigh] == labels_np[i])
            hit_rates.append(float(same) / float(len(neigh)))
        hit_rates = np.asarray(hit_rates, dtype=float)
        hit_mean = float(np.mean(hit_rates)) if hit_rates.size > 0 else 0.0
        hit_std = float(np.std(hit_rates)) if hit_rates.size > 0 else 0.0
        print(f"[Hit rate] Average: {hit_mean:.3f} ± {hit_std:.3f} over {len(hit_rates)} samples")
        if getattr(config, "log_wandb", False):
            wandb.log({
                "pseudolabels/hit_rate_mean": hit_mean,
                "pseudolabels/hit_rate_std": hit_std,
            })
    except Exception as _e_hr:
        print(f"Hit rate computation failed: {_e_hr}")

    print(f"Step 3: Calculating pseudolabels (mode=centered, estimator={config.estimator})…")
    theta_list, gamma_list = [], []

    for i in tqdm(range(num_samples)):
        neighbor_ids = nn_indices[i]

        theta_param, gamma_angle = 0.0, 0.0
        if len(neighbor_ids) > 0:
            neighbor_angles = rotations_np[neighbor_ids]
            gamma_angle = calculate_circular_mean_degrees(neighbor_angles)
            centered = np.array([normalize_angle_degrees(a, gamma_angle) for a in neighbor_angles])
            theta_param = _estimate_theta(centered, config.estimator)

        theta_list.append(theta_param)
        gamma_list.append(float(gamma_angle))

    phase2_time_s = time.time() - phase2_start_time
    print(f"[Timing] Phase 2 (k-NN + pseudolabel estimation) took {phase2_time_s:.2f}s")
    if getattr(config, "log_wandb", False):
        wandb.log({"pseudolabels_img/phase2_time_s": phase2_time_s})

    theta_tensor = torch.tensor(theta_list, dtype=torch.float32)
    gamma_tensor = torch.tensor(gamma_list, dtype=torch.float32)

    print("Step 4: Reordering pseudolabels…")
    _, inverse_indices = indices.sort()
    theta_tensor = theta_tensor[inverse_indices]
    gamma_tensor = gamma_tensor[inverse_indices]

    if print_debug:
        print("--- Pseudolabel Debug Info ---")
        print(f"Gamma sample: {gamma_tensor[:10].tolist()}")
        print(f"Theta sample: {theta_tensor[:10].tolist()}")
        print("-----------------------------")

    total_time_s = time.time() - total_start_time
    print(f"[Timing] Total pseudolabel computation time: {total_time_s:.2f}s")
    if getattr(config, "log_wandb", False):
        wandb.log({"pseudolabels_img/total_time_s": total_time_s})

    return theta_tensor, gamma_tensor

