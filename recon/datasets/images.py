from __future__ import annotations

import os

import numpy as np
import pandas as pd
from PIL import Image
from torchvision.datasets import FashionMNIST
from torchvision.transforms import Resize, ToTensor


def create_dataset(
    path_dataset: str | None = None,
    path_save: str | None = None,
    distribution=None,
    dataset: str = "mnist",
    train: bool = True,
):
    """Create rotated MNIST/FashionMNIST pickles
    """
    if distribution is None:
        raise ValueError("distribution must be provided")
    if path_save is None:
        raise ValueError("path_save must be provided")

    print(f"[dataset] building {dataset} ({'train' if train else 'test'}) -> {path_save}")

    if dataset == "mnist":
        if path_dataset is None:
            raise ValueError("path_dataset must be provided for dataset='mnist'")
        print(f"[dataset] reading MNIST amat from {path_dataset}")
        data = np.loadtxt(path_dataset)
        img_array_raw = data[:, :-1].reshape(len(data), 28, 28)
        labels_array_raw = data[:, -1].astype(int)
    elif dataset == "fashion_mnist":
        print("[dataset] downloading/loading FashionMNIST via torchvision")
        fashion_mnist = FashionMNIST(root="./data", train=train, download=True)
        img_array_raw = fashion_mnist.data.numpy()
        labels_array_raw = fashion_mnist.targets.numpy().astype(int)
    else:
        raise ValueError("Dataset must be either 'mnist' or 'fashion_mnist'")

    resize28 = Resize(28)
    to_tensor = ToTensor()

    data_by_label: dict[int, list[np.ndarray]] = {i: [] for i in range(10)}
    for img, y in zip(img_array_raw, labels_array_raw):
        data_by_label[int(y)].append(img)

    total_n = len(labels_array_raw)
    x_out = np.empty((total_n, 28 * 28), dtype=np.float32)
    y_out = np.empty((total_n,), dtype=np.int64)
    out_idx = 0

    for label in range(10):
        imgs = data_by_label[label]
        n_samples = len(imgs)
        if n_samples == 0:
            continue
        print(f"[dataset] label {label}: {n_samples} samples")

        if distribution["type"] == "uniform":
            theta = float(distribution["params"][label]["theta"])
            rotations = np.random.uniform(-theta, theta, n_samples)
        elif distribution["type"] == "gaussian":
            mean = float(distribution["params"][label]["mean"])
            std = float(distribution["params"][label]["std"])
            rotations = np.random.normal(mean, std, n_samples)
        else:
            raise ValueError(f"Unknown distribution type: {distribution['type']}")

        for img, rotation in zip(imgs, rotations):
            img_rot = Image.fromarray(img)
            img_rot = to_tensor(resize28(img_rot.rotate(float(rotation), Image.BILINEAR))).reshape(28 * 28).numpy()
            x_out[out_idx] = img_rot.astype(np.float32, copy=False)
            y_out[out_idx] = int(label)
            out_idx += 1

    if out_idx != total_n:
        # Should not happen, but keep the output consistent if it does.
        x_out = x_out[:out_idx]
        y_out = y_out[:out_idx]

    save_dir = os.path.dirname(path_save) or "."
    os.makedirs(save_dir, exist_ok=True)
    df = pd.DataFrame(x_out)
    df["labels"] = y_out
    df.to_pickle(path_save)
    print(f"[dataset] saved: {path_save}")

