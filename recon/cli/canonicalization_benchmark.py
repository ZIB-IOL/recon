"""Canonicalization benchmark.

Train a ResNet-18 classifier on upright MNIST / FashionMNIST (no augmentations),
then evaluate on a rotated test set under three conditions:

1. No canonicalization (baseline)
2. IE-AE canonicalization (relative pose only — maps to arbitrary canonical)
3. RECON canonicalization (absolute pose — recovers upright canonical)

For MNIST the classifier is trained on the 12k .amat training split (same data
used throughout the paper), NOT the full 60k torchvision MNIST.
"""
from __future__ import annotations

import argparse
import os
import random
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.datasets as dsets
import torchvision.models as models
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from tqdm import tqdm

from recon.canonicalization.images import canonicalize_ieae_images, canonicalize_recon_images
from recon.images.data import MNISTBase, load_data_configuration, mnist_dataloader
from recon.images.models import SSLSym
from recon.utils.checkpoints import load_model_standalone


class PKLDataset(torch.utils.data.Dataset):
    """Dataset backed by an (N, 785) pickle: 784 pixel values + 1 label column."""

    def __init__(self, path: str):
        arr = pd.read_pickle(path).to_numpy()
        self.x = arr[:, :-1].reshape(len(arr), 1, 28, 28).astype(np.float32)
        self.y = arr[:, -1].astype(int)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return torch.from_numpy(self.x[idx]), int(self.y[idx])


def _create_resnet18(in_channels: int = 1, num_classes: int = 10) -> nn.Module:
    model = models.resnet18(weights=None)
    if in_channels != 3:
        orig = model.conv1
        model.conv1 = nn.Conv2d(
            in_channels, orig.out_channels,
            kernel_size=orig.kernel_size, stride=orig.stride,
            padding=orig.padding, bias=orig.bias is not None,
        )
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def _train_classifier(
    net: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 50,
    lr: float = 1e-3,
    ckpt_path: str | None = None,
) -> float:
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(net.parameters(), lr=lr)
    best_acc = 0.0

    for _ep in tqdm(range(epochs), desc="Training classifier"):
        net.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            criterion(net(xb), yb).backward()
            optimizer.step()

        val_acc = _evaluate(net, val_loader, device)
        if val_acc > best_acc:
            best_acc = val_acc
            if ckpt_path:
                torch.save(net.state_dict(), ckpt_path)

    return best_acc


@torch.no_grad()
def _evaluate(
    net: nn.Module,
    loader: DataLoader,
    device: torch.device,
    ssl_model=None,
    mode: str = "none",
) -> float:
    net.eval()
    correct = total = 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        if mode == "ieae" and ssl_model is not None:
            xb = canonicalize_ieae_images(xb, ssl_model)
        elif mode == "recon" and ssl_model is not None:
            xb = canonicalize_recon_images(xb, ssl_model)
        correct += (net(xb).argmax(dim=1) == yb).sum().item()
        total += yb.size(0)
    return 100.0 * correct / total


def _set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main() -> None:
    ap = argparse.ArgumentParser(description="Canonicalization benchmark on rotated image datasets.")
    ap.add_argument("--dataset_name", choices=["mnist", "fashion_mnist"], default="mnist")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rotated_test_pkl", required=True,
                    help="Path to rotated test .pkl (e.g. mnist6090_test.pkl).")
    ap.add_argument("--ssl_checkpoint", required=True,
                    help="Path to SSLSym checkpoint (.pt).")
    ap.add_argument("--classifier_checkpoint", default=None,
                    help="Path to a pre-trained ResNet-18 classifier. "
                         "If not given, a new one is trained on upright data.")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out_dir", default="./canon_benchmark_out")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--path_train", type=str, default="datasets/mnist/mnist_train.amat",
                    help="Upright MNIST training data relative to scratch_root (12k .amat).")
    ap.add_argument("--path_test", type=str, default="datasets/mnist/mnist_test.amat",
                    help="Upright MNIST test data relative to scratch_root (50k .amat).")
    ap.add_argument("--scratch_root", type=str, default=".",
                    help="Root path prepended to dataset paths.")
    args = ap.parse_args()

    _set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device)

    ssl_model, _ = load_model_standalone(SSLSym, args.ssl_checkpoint)
    ssl_model.to(device).eval()

    if args.dataset_name == "mnist":
        cfg = SimpleNamespace(
            path_train=args.path_train,
            path_test=args.path_test,
            scratch_root=args.scratch_root,
            batch_sz=args.batch_size,
            batch_sz_ssl=args.batch_size,
        )
        load_data_configuration(cfg, dataset_name="mnist")
        train_loader, val_loader = mnist_dataloader(
            stage="pretrain", train=True, shuffle=True, dataset_name="mnist",
        )
        upright_test_ds = MNISTBase(stage="pretrain", train=False)
        upright_test_loader = DataLoader(
            upright_test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2,
        )
    else:
        transform = transforms.ToTensor()
        data_root = os.path.join(args.scratch_root, "fashion_mnist_data")
        ds_train_full = dsets.FashionMNIST(root=data_root, train=True, download=True, transform=transform)
        ds_test_upright = dsets.FashionMNIST(root=data_root, train=False, download=True, transform=transform)
        gen = torch.Generator().manual_seed(args.seed)
        train_size = int(0.9 * len(ds_train_full))
        val_size = len(ds_train_full) - train_size
        train_ds, val_ds = random_split(ds_train_full, [train_size, val_size], generator=gen)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)
        upright_test_loader = DataLoader(
            ds_test_upright, batch_size=args.batch_size, shuffle=False, num_workers=2,
        )

    rotated_test_loader = DataLoader(
        PKLDataset(args.rotated_test_pkl),
        batch_size=args.batch_size, shuffle=False, num_workers=2,
    )

    net = _create_resnet18(in_channels=1, num_classes=10).to(device)
    if args.classifier_checkpoint and os.path.exists(args.classifier_checkpoint):
        net.load_state_dict(torch.load(args.classifier_checkpoint, map_location=device))
        print(f"Loaded classifier from {args.classifier_checkpoint}")
    else:
        ckpt_path = os.path.join(args.out_dir, "best_classifier.pt")
        best_val = _train_classifier(
            net, train_loader, val_loader, device,
            epochs=args.epochs, lr=args.lr, ckpt_path=ckpt_path,
        )
        print(f"Trained classifier (best val accuracy: {best_val:.2f}%)")
        net.load_state_dict(torch.load(ckpt_path, map_location=device))

    acc_upright = _evaluate(net, upright_test_loader, device)
    print(f"\nUpright test accuracy:  {acc_upright:.2f}%")

    print("\nRotated test accuracy:")
    for mode in ["none", "ieae", "recon"]:
        acc = _evaluate(net, rotated_test_loader, device, ssl_model=ssl_model, mode=mode)
        print(f"  {mode:>5s}: {acc:.2f}%")


if __name__ == "__main__":
    main()
