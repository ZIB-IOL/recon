from __future__ import annotations

import argparse

from recon.ood.geom_process_data import generate_ood_dataset


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate OOD GEOM/QM9 dataset (RECON).")
    ap.add_argument("--base_dataset_path", type=str, required=True)
    ap.add_argument("--output_dataset_path", type=str, required=True)
    ap.add_argument("--likelihood_score_threshold", type=float, default=96.0)
    ap.add_argument("--lmax_attr", type=int, default=3)
    args = ap.parse_args()

    generate_ood_dataset(
        base_dataset_path=args.base_dataset_path,
        output_dataset_path=args.output_dataset_path,
        likelihood_score_threshold=float(args.likelihood_score_threshold),
        lmax_attr=int(args.lmax_attr),
    )


if __name__ == "__main__":
    main()

