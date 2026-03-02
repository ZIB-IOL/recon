from __future__ import annotations

import argparse

import torch

from recon.images.models import SSLSym
from recon.images.data import load_data_configuration, mnist_dataloader
from recon.ood.images import evaluate_ood_images_centered, set_global_seed
from recon.utils.checkpoints import load_model_standalone


def main() -> None:
    ap = argparse.ArgumentParser(description="OOD pose detection (images, centered/RECON only).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--checkpoint_path", type=str, required=True, help="Path to SSLSym checkpoint.")
    ap.add_argument("--data_path_test", type=str, default="datasets/mnist/mnist_test.amat",
                    help="Test data path relative to scratch_root (default: upright MNIST test set).")
    ap.add_argument("--dataset_name", type=str, default="mnist", choices=["mnist", "fashion_mnist"])
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--ood_alpha", type=float, default=1.0)
    ap.add_argument("--ood_beta", type=float, default=0.0)
    args = ap.parse_args()

    set_global_seed(int(args.seed), deterministic=False)
    device = torch.device(args.device)

    model, config = load_model_standalone(SSLSym, args.checkpoint_path)
    model.to(device).eval()
    if not hasattr(config, "scratch_root"):
        config.scratch_root = "."
    if args.data_path_test is not None:
        config.path_test = args.data_path_test

    load_data_configuration(config, dataset_name=args.dataset_name)
    ood_loader = mnist_dataloader(stage="ood_eval", train=False, shuffle=False, dataset_name=args.dataset_name)

    res = evaluate_ood_images_centered(
        model,
        ood_loader,
        config,
        device,
        dataset_name=args.dataset_name,
        alpha=float(args.ood_alpha),
        beta=float(args.ood_beta),
    )
    print(f"AUC-ROC: {res.auc_roc:.4f}")
    print(f"Accuracy: {res.accuracy:.4f}")


if __name__ == "__main__":
    main()

