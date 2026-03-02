from __future__ import annotations

import argparse

import torch

from recon.geom.models import CenteringPredictor, IEEncoder, MatrixFisherPredictor
from recon.ood.geom import evaluate_ood_geom_centered, load_ood_dataset, set_global_seed
from recon.utils.checkpoints import load_model_standalone


def main() -> None:
    ap = argparse.ArgumentParser(description="OOD pose detection (GEOM/QM9, centered/RECON only).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ie_encoder_checkpoint_path", type=str, required=True)
    ap.add_argument("--centering_predictor_checkpoint_path", type=str, required=True)
    ap.add_argument("--matrix_fisher_predictor_checkpoint_path", type=str, required=True)
    ap.add_argument("--ood_dataset_path", type=str, required=True)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch_size", type=int, default=1024)
    args = ap.parse_args()

    set_global_seed(int(args.seed))
    device = torch.device(args.device)

    ie_encoder, _ = load_model_standalone(IEEncoder, args.ie_encoder_checkpoint_path)
    centering, _ = load_model_standalone(CenteringPredictor, args.centering_predictor_checkpoint_path)
    mf, _ = load_model_standalone(MatrixFisherPredictor, args.matrix_fisher_predictor_checkpoint_path)

    loader = load_ood_dataset(args.ood_dataset_path, batch_size=int(args.batch_size), shuffle=False)
    res = evaluate_ood_geom_centered(ie_encoder, centering, mf, loader, device)
    print(f"AUC-ROC: {res.auc_roc:.4f}")
    print(f"Best accuracy: {res.best_accuracy:.4f}")
    print(f"Best threshold (raw trace): {res.best_threshold_raw_trace:.6f}")


if __name__ == "__main__":
    main()

