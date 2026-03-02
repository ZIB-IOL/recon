from __future__ import annotations

import os

import numpy as np
import pandas as pd
import torch
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.datasets import FashionMNIST


def load_data_configuration(config, dataset_name: str = "mnist"):
    """Configure global settings for datasets and dataloaders."""
    if dataset_name == "mnist":
        MNISTBase.configure(config)
    load_data_configuration.batch_sz = config.batch_sz
    load_data_configuration.batch_sz_ssl = config.batch_sz_ssl


class MNISTBase(Dataset):
    """Pickle/amat based MNIST-like dataset used by the paper."""

    @classmethod
    def configure(cls, config):
        cls.path_train = config.path_train
        cls.path_test = config.path_test
        cls.scratch_root = getattr(config, "scratch_root", ".")

    def __init__(self, stage, train, pseudolabels_theta=None, pseudolabels_gamma=None):
        self.stage = stage
        self.train = train

        base_path = self.__class__.scratch_root
        path = self.__class__.path_train if self.train else self.__class__.path_test
        full_path = os.path.join(base_path, path)

        self.data = (pd.read_pickle(full_path).to_numpy() if ".pkl" in path else np.loadtxt(full_path))
        self.x = self.data[:, :-1].reshape(len(self.data), 1, 28, 28)
        self.y = self.data[:, -1]
        self.num_classes = len(np.unique(self.y))

        if self.stage == "ssl":
            if pseudolabels_theta is None or pseudolabels_gamma is None:
                raise ValueError("Both theta and gamma pseudolabels are required for SSL stage.")
            if len(pseudolabels_theta) != len(self.x) or len(pseudolabels_gamma) != len(self.x):
                raise ValueError(
                    f"Pseudolabel length mismatch: Expected {len(self.x)}, got Theta={len(pseudolabels_theta)}, Gamma={len(pseudolabels_gamma)}"
                )
            self.pseudolabels_theta = pseudolabels_theta
            self.pseudolabels_gamma = pseudolabels_gamma

    def __len__(self):
        return len(self.x)

    def __getitem__(self, index):
        x = torch.from_numpy(self.x[index]).float()
        y = torch.tensor(self.y[index], dtype=torch.long)

        if self.stage == "ood_eval":
            applied_angle = torch.empty(1).uniform_(-180.0, 180.0).item()
            rotated_x = TF.rotate(x, angle=applied_angle, interpolation=TF.InterpolationMode.BILINEAR)
            return rotated_x, y, torch.tensor(applied_angle).float()

        if self.stage == "ssl":
            theta_label = self.pseudolabels_theta[index].float()
            gamma_label = self.pseudolabels_gamma[index].float()
            return x, y, theta_label, gamma_label

        if self.stage == "compute_pseudolabels":
            return x, y, index

        return x, y


class FashionMNISTOODDataset(Dataset):
    """FashionMNIST dataset for OOD evaluation with on-the-fly rotations."""

    def __init__(self, train=False, scratch_root="."):
        self.train = train
        self.scratch_root = scratch_root
        fashion_data_path = os.path.join(self.scratch_root, "fashion_mnist_data")

        transform = transforms.Compose([transforms.ToTensor()])
        self.dataset = FashionMNIST(root=fashion_data_path, train=self.train, download=True, transform=transform)
        self.x = torch.stack([item[0] for item in self.dataset])
        self.y = torch.stack([torch.tensor(item[1]) for item in self.dataset]).long()
        self.num_classes = 10

    def __len__(self):
        return len(self.x)

    def __getitem__(self, index):
        x = self.x[index]
        y = self.y[index]
        applied_angle = torch.empty(1).uniform_(-180.0, 180.0).item()
        rotated_x = TF.rotate(x, angle=applied_angle, interpolation=TF.InterpolationMode.BILINEAR)
        return rotated_x, y, torch.tensor(applied_angle).float()


def mnist_dataloader(
    stage,
    train,
    pseudolabels_theta=None,
    pseudolabels_gamma=None,
    shuffle=True,
    dataset_name="mnist",
    *,
    num_workers: int = 4,
):
    """Return dataloaders for the images pipeline."""
    if not hasattr(load_data_configuration, "batch_sz"):
        raise RuntimeError("Data not configured! Call load_data_configuration first.")

    if stage == "ood_eval" and dataset_name == "fashion_mnist":
        scratch_root = getattr(MNISTBase, "scratch_root", ".")
        dataset = FashionMNISTOODDataset(train=False, scratch_root=scratch_root)
    else:
        if dataset_name == "fashion_mnist" and stage != "ood_eval":
            raise ValueError(f"FashionMNIST is only supported for 'ood_eval' stage currently, not '{stage}'.")
        dataset = MNISTBase(stage, train, pseudolabels_theta, pseudolabels_gamma)

    if stage in {"pretrain", "ssl"}:
        generator = torch.Generator().manual_seed(42)
        train_size = int(0.8 * len(dataset))
        val_size = len(dataset) - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size], generator=generator)
        batch_size = load_data_configuration.batch_sz if stage == "pretrain" else load_data_configuration.batch_sz_ssl
        train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
        val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        return train_loader, val_loader

    if stage in {"compute_pseudolabels", "ood_eval"}:
        batch_size = load_data_configuration.batch_sz_ssl if hasattr(load_data_configuration, "batch_sz_ssl") else load_data_configuration.batch_sz
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        return dataloader

    raise ValueError(f"Unknown stage for dataloader: {stage}")

