from __future__ import annotations

import os
import random
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import accuracy_score, roc_auc_score
from torch_geometric.loader import DataLoader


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
class OODGeomResult:
    auc_roc: float
    best_accuracy: float
    best_threshold_raw_trace: float


@torch.no_grad()
def evaluate_ood_geom_centered(
    ie_encoder_model,
    centering_predictor_model,
    matrix_fisher_predictor_model,
    ood_dataloader,
    device: torch.device,
    *,
    threshold_grid: int = 200,
) -> OODGeomResult:
    """3D OOD detection (centered/RECON only), without plotting."""
    ie_encoder_model.eval().to(device)
    centering_predictor_model.eval().to(device)
    matrix_fisher_predictor_model.eval().to(device)

    all_pred_trace_scores_raw = []
    all_gt_anomalies = []

    for batch_data in ood_dataloader:
        batch_data = batch_data.to(device)
        _z_inv, R_relative_psi, _t = ie_encoder_model(batch_data)
        R_predicted_gamma = centering_predictor_model(batch_data)
        F_params_pred = matrix_fisher_predictor_model(batch_data)

        g_abs = torch.matmul(R_relative_psi, R_predicted_gamma.transpose(-1, -2))
        trace_scores = torch.einsum("bij,bij->b", F_params_pred, g_abs)

        all_pred_trace_scores_raw.append(trace_scores.cpu())
        data_list = batch_data.to_data_list()
        labels_batch = torch.tensor(
            [int(d.gt_is_ood.item() if isinstance(d.gt_is_ood, torch.Tensor) else d.gt_is_ood) for d in data_list],
            dtype=torch.int64,
        )
        all_gt_anomalies.append(labels_batch)

    raw_scores = torch.cat(all_pred_trace_scores_raw).numpy()
    gt = torch.cat(all_gt_anomalies).numpy()

    auc = float("nan")
    if len(np.unique(gt)) >= 2:
        auc = float(roc_auc_score(gt, -raw_scores))

    best_accuracy = 0.0
    best_threshold = float("nan")

    if raw_scores.size > 0:
        mn = float(np.min(raw_scores))
        mx = float(np.max(raw_scores))
        if mn == mx:
            candidates = np.array([mn], dtype=float)
        else:
            candidates = np.linspace(mn, mx, num=int(threshold_grid))
        for thr in candidates:
            pred = (raw_scores < thr).astype(int)
            acc = float(accuracy_score(gt, pred))
            if acc >= best_accuracy:
                best_accuracy = acc
                best_threshold = float(thr)

    return OODGeomResult(auc_roc=auc, best_accuracy=best_accuracy, best_threshold_raw_trace=best_threshold)


def load_ood_dataset(path: str, *, batch_size: int = 1024, shuffle: bool = False):
    """Load a list-of-Data OOD dataset and return a DataLoader."""
    ood_dataset_list = torch.load(path, map_location="cpu")
    for i, data_obj in enumerate(ood_dataset_list):
        if not hasattr(data_obj, "gt_is_ood"):
            raise ValueError(f"Data object at index {i} is missing 'gt_is_ood'.")
        if not isinstance(data_obj.gt_is_ood, torch.Tensor):
            data_obj.gt_is_ood = torch.tensor(data_obj.gt_is_ood)
        data_obj.gt_is_ood = data_obj.gt_is_ood.long()
    return DataLoader(ood_dataset_list, batch_size=batch_size, shuffle=shuffle)

