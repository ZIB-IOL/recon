from __future__ import annotations

import argparse

from recon.datasets.build_geom_qm9 import build_geom_qm9_dataset_from_config


def main() -> None:
    ap = argparse.ArgumentParser(description="Build GEOM/QM9 dataset for RECON.")
    ap.add_argument("--config", required=True, help="Path to configs/datasets/geom/*.json")
    args = ap.parse_args()
    build_geom_qm9_dataset_from_config(args.config)


if __name__ == "__main__":
    main()

