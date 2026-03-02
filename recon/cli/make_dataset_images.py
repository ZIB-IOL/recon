from __future__ import annotations

import argparse

from recon.datasets.build_images import build_images_dataset_from_config


def main() -> None:
    ap = argparse.ArgumentParser(description="Build rotated MNIST/Fashion datasets for RECON.")
    ap.add_argument("--config", required=True, help="Path to configs/datasets/images/*.json")
    args = ap.parse_args()
    build_images_dataset_from_config(args.config)


if __name__ == "__main__":
    main()

