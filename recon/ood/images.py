from __future__ import annotations

import os
import random
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import accuracy_score, roc_auc_score

from recon.utils.checkpoints import normalize_angle_degrees_tensor


def set_global_seed(seed: int, deterministic: bool = True) -> None:
    try:
        os.environ["PYTHONHASHSEED"] = str(seed)
    except Exception:
        pass
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True)
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
        except Exception:
            pass


@dataclass(frozen=True)
class OODImagesResult:
    auc_roc: float
    accuracy: float


@torch.no_grad()
def evaluate_ood_images_centered(
    model,
    ood_dataloader,
    config,
    device: torch.device,
    *,
    dataset_name: str = "mnist",
    alpha: float = 1.0,
    beta: float = 0.0,
) -> OODImagesResult:
    """OOD pose detection (images) using centered/RECON scoring only."""
    model.eval().to(device)

    all_scores = []
    all_gt_anomalies = []
    all_pred_anomalies = []

    # Dataset-specific thresholds for GT OOD label
    if dataset_name == "mnist":
        angle_range_0_4 = float(getattr(config, "angle_range_0_4", 60.0))
        angle_range_5_9 = float(getattr(config, "angle_range_5_9", 90.0))
    elif dataset_name == "fashion_mnist":
        std_0_2 = float(getattr(config, "fashion_std_0_2", 0.0))
        std_3_5 = float(getattr(config, "fashion_std_3_5", 32.0))
        std_6_9 = float(getattr(config, "fashion_std_6_9", 64.0))
        std_multiplier = float(getattr(config, "ood_std_multiplier", 2.0))
        std0_threshold = float(getattr(config, "fashion_std0_ood_threshold", 5.0))
    else:
        raise ValueError(f"Unknown dataset_name: {dataset_name}")

    for rotated_x, true_labels, applied_angles in ood_dataloader:
        rotated_x = rotated_x.to(device)
        true_labels = true_labels.to(device)
        applied_angles = applied_angles.to(device)

        _emb, v = model.encoder(rotated_x)
        rot_matrix = model.get_rotation_matrix(v)
        g_rel_deg = model.get_degrees(rot_matrix).squeeze()
        pred_gamma_deg = model.gamma_predictor(rotated_x).squeeze()
        pred_theta_deg = torch.abs(model.theta_function(rotated_x).squeeze())

        g_abs_deg = normalize_angle_degrees_tensor(g_rel_deg, pred_gamma_deg)
        anomaly_scores = torch.abs(g_abs_deg)
        thresh = alpha * pred_theta_deg + beta

        pred_anomaly = (anomaly_scores > thresh).int()

        gt_anomaly = torch.zeros_like(true_labels)
        if dataset_name == "mnist":
            for i in range(len(true_labels)):
                label = int(true_labels[i].item())
                angle = float(applied_angles[i].item())
                if 0 <= label <= 4:
                    gt_anomaly[i] = int(abs(angle) > angle_range_0_4)
                else:
                    gt_anomaly[i] = int(abs(angle) > angle_range_5_9)
        else:
            for i in range(len(true_labels)):
                label = int(true_labels[i].item())
                angle = float(applied_angles[i].item())
                abs_angle = abs(angle)
                if 0 <= label <= 2:
                    gt_anomaly[i] = int(abs_angle > std0_threshold)
                elif 3 <= label <= 5:
                    gt_anomaly[i] = int(abs_angle > std_multiplier * std_3_5)
                else:
                    gt_anomaly[i] = int(abs_angle > std_multiplier * std_6_9)

        all_scores.append(anomaly_scores.cpu())
        all_gt_anomalies.append(gt_anomaly.cpu())
        all_pred_anomalies.append(pred_anomaly.cpu())

    all_scores_np = torch.cat(all_scores).numpy()
    all_gt_np = torch.cat(all_gt_anomalies).numpy()
    all_pred_np = torch.cat(all_pred_anomalies).numpy()

    auc = float("nan")
    if len(np.unique(all_gt_np)) >= 2:
        auc = float(roc_auc_score(all_gt_np, all_scores_np))
    acc = float(accuracy_score(all_gt_np, all_pred_np))
    return OODImagesResult(auc_roc=auc, accuracy=acc)

