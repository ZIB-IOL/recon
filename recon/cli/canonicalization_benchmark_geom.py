"""GEOM/QM9 canonicalization benchmark.

Train a GCN classifier on aligned (canonical) GEOM-QM9 conformers using SMILES
as class labels, then evaluate on the rotated test set under:

1. No canonicalization (baseline)
2. IE-AE canonicalization (relative pose only)
3. RECON canonicalization (absolute pose)

The training data should be gt-aligned conformers (produced by the dataset builder),
and the test data should be the augmented (rotated) conformers.
"""
from __future__ import annotations

import argparse
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, global_mean_pool
from tqdm import tqdm

from recon.geom.data.data_processing import get_O3_attr
from recon.geom.models import CenteringPredictor, IEEncoder
from recon.utils.checkpoints import load_model_standalone


def _set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _build_smiles_map(data_list: list) -> dict[str, int]:
    """Build SMILES -> integer label map from a dataset."""
    smiles_set = sorted({d.smiles for d in data_list if hasattr(d, "smiles")})
    return {s: i for i, s in enumerate(smiles_set)}


def _prepare_for_classification(data_list: list, smiles_map: dict, expected_dim: int | None):
    """Attach classification labels and feature copies to each graph."""
    processed = []
    for d in data_list:
        if not hasattr(d, "smiles") or d.smiles not in smiles_map:
            continue
        if not hasattr(d, "node_attr"):
            continue
        if expected_dim is not None and d.node_attr.shape[1] != expected_dim:
            continue
        d.x_atom = d.x.clone()
        d.x_cls = d.node_attr.float()
        d.y = torch.tensor([smiles_map[d.smiles]], dtype=torch.long)
        processed.append(d)
    return processed


class _GraphClassifier(nn.Module):
    def __init__(self, in_dim: int, num_classes: int, hidden_gcn: int = 128,
                 hidden_mlp: int = 64, num_layers: int = 4, dropout: float = 0.1):
        super().__init__()
        self.convs = nn.ModuleList([GCNConv(in_dim, hidden_gcn)])
        for _ in range(num_layers - 1):
            self.convs.append(GCNConv(hidden_gcn, hidden_gcn))
        self.mlp = nn.Sequential(
            nn.Linear(hidden_gcn, hidden_mlp), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_mlp, num_classes),
        )

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        for conv in self.convs:
            x = torch.relu(conv(x, edge_index))
        x = global_mean_pool(x, batch)
        return self.mlp(x).squeeze()


def _rotate_positions_batch(pos, R, batch_idx):
    R_nodes = R[batch_idx]
    return torch.matmul(pos.unsqueeze(1), R_nodes).squeeze(1)


@torch.no_grad()
def _canonicalize_ieae(batch, ie_encoder):
    if getattr(batch, "batch", None) is None:
        batched = Batch.from_data_list([batch])
        _, R_rel, _ = ie_encoder(batched)
        batch_idx = torch.zeros(batch.pos.size(0), dtype=torch.long, device=batch.pos.device)
    else:
        batched = batch
        _, R_rel, _ = ie_encoder(batched)
        batch_idx = batched.batch
    out = batch.clone()
    out.pos = _rotate_positions_batch(batch.pos, R_rel, batch_idx)
    if hasattr(batch, "x_atom"):
        out.x_atom = batch.x_atom.clone()
    return out


@torch.no_grad()
def _canonicalize_recon(batch, ie_encoder, centering_pred):
    if getattr(batch, "batch", None) is None:
        batched = Batch.from_data_list([batch])
        _, R_rel, _ = ie_encoder(batched)
        R_gamma = centering_pred(batched)
        batch_idx = torch.zeros(batch.pos.size(0), dtype=torch.long, device=batch.pos.device)
    else:
        batched = batch
        _, R_rel, _ = ie_encoder(batched)
        R_gamma = centering_pred(batched)
        batch_idx = batched.batch
    R_abs = torch.matmul(R_rel, R_gamma)
    out = batch.clone()
    out.pos = _rotate_positions_batch(batch.pos, R_abs, batch_idx)
    if hasattr(batch, "x_atom"):
        out.x_atom = batch.x_atom.clone()
    return out


def _train_classifier(model, loader, val_loader, device, epochs=50, lr=1e-3, ckpt_path=None):
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    best_val = 0.0
    for ep in tqdm(range(epochs), desc="Training GCN classifier"):
        model.train()
        for data in loader:
            data = data.to(device)
            data.x = data.x_cls
            optimizer.zero_grad()
            criterion(model(data), data.y.squeeze()).backward()
            optimizer.step()
        val_acc = _evaluate(model, val_loader, device)
        if val_acc > best_val:
            best_val = val_acc
            if ckpt_path:
                torch.save(model.state_dict(), ckpt_path)
    return best_val


@torch.no_grad()
def _evaluate(model, loader, device, ie_encoder=None, centering_pred=None, mode="none"):
    model.eval()
    correct = total = 0
    for data in loader:
        data = data.to(device)
        data.x = data.x_atom

        if mode == "ieae" and ie_encoder is not None:
            data = _canonicalize_ieae(data, ie_encoder)
        elif mode == "recon" and ie_encoder is not None and centering_pred is not None:
            data = _canonicalize_recon(data, ie_encoder, centering_pred)

        edge_attr, node_attr, edge_dist = get_O3_attr(data.pos, data.edge_index, lmax_attr=3)
        data.x = node_attr.float()

        if torch.isnan(data.x).any() or torch.isinf(data.x).any():
            continue

        preds = model(data).argmax(dim=1)
        correct += (preds == data.y.squeeze()).sum().item()
        total += data.y.size(0)
    return 100.0 * correct / total if total > 0 else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description="GEOM/QM9 canonicalization benchmark.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train_dataset", required=True,
                    help="Path to gt-aligned training .pt (list of PyG Data).")
    ap.add_argument("--val_dataset", required=True,
                    help="Path to gt-aligned validation .pt.")
    ap.add_argument("--test_dataset", required=True,
                    help="Path to augmented (rotated) test .pt.")
    ap.add_argument("--ie_encoder_ckpt", required=True,
                    help="Path to IEEncoder checkpoint (.pt).")
    ap.add_argument("--centering_ckpt", required=True,
                    help="Path to CenteringPredictor checkpoint (.pt).")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--classifier_checkpoint", default=None,
                    help="Path to a pre-trained GCN classifier (skip training).")
    ap.add_argument("--out_dir", default="./geom_benchmark_out")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    _set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device)

    raw_train = torch.load(args.train_dataset, map_location="cpu")
    raw_val = torch.load(args.val_dataset, map_location="cpu")
    raw_test = torch.load(args.test_dataset, map_location="cpu")

    smiles_map = _build_smiles_map(raw_train)
    print(f"SMILES classes: {len(smiles_map)}")

    node_dim = next((d.node_attr.shape[1] for d in raw_train if hasattr(d, "node_attr")), None)
    if node_dim is None:
        raise ValueError("Could not determine node feature dimension from training set.")

    train_ds = _prepare_for_classification(raw_train, smiles_map, node_dim)
    val_ds = _prepare_for_classification(raw_val, smiles_map, node_dim)
    test_ds = _prepare_for_classification(raw_test, smiles_map, node_dim)
    print(f"Samples: train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size)

    num_classes = len(smiles_map)
    model = _GraphClassifier(in_dim=node_dim, num_classes=num_classes).to(device)

    if args.classifier_checkpoint and os.path.exists(args.classifier_checkpoint):
        model.load_state_dict(torch.load(args.classifier_checkpoint, map_location=device))
        print(f"Loaded classifier from {args.classifier_checkpoint}")
    else:
        ckpt_path = os.path.join(args.out_dir, "best_gcn_classifier.pt")
        best_val = _train_classifier(
            model, train_loader, val_loader, device,
            epochs=args.epochs, lr=args.lr, ckpt_path=ckpt_path,
        )
        print(f"Trained classifier (best val accuracy: {best_val:.2f}%)")
        model.load_state_dict(torch.load(ckpt_path, map_location=device))

    ie_encoder, _ = load_model_standalone(IEEncoder, args.ie_encoder_ckpt)
    centering_pred, _ = load_model_standalone(CenteringPredictor, args.centering_ckpt)
    ie_encoder.to(device).eval()
    centering_pred.to(device).eval()

    print("\nRotated test accuracy:")
    for mode in ["none", "ieae", "recon"]:
        acc = _evaluate(model, test_loader, device, ie_encoder, centering_pred, mode=mode)
        print(f"  {mode:>5s}: {acc:.2f}%")


if __name__ == "__main__":
    main()
