# [ICLR'26] RECON: Robust Symmetry Discovery via Explicit Canonical Orientation Normalization

[**Alonso Urbano**](https://alonsourbano.com)<sup>1</sup>, [David W. Romero](https://www.davidwromero.xyz)<sup>2</sup>, [Max Zimmer](https://maxzimmer.org)<sup>1</sup>, [Sebastian Pokutta](https://www.pokutta.com)<sup>1,3</sup>

<sup>1</sup> Zuse Institute Berlin (ZIB) &nbsp; <sup>2</sup> Cartesia AI &nbsp; <sup>3</sup> Technische Universität Berlin

Minimal reproduction codebase for the paper.

## Citation

```bibtex
@misc{urbano2026reconrobustsymmetrydiscovery,
      title={RECON: Robust symmetry discovery via Explicit Canonical Orientation Normalization}, 
      author={Alonso Urbano and David W. Romero and Max Zimmer and Sebastian Pokutta},
      year={2026},
      eprint={2505.13289},
      archivePrefix={arXiv},
      primaryClass={cs.LG}
}
```

## Layout

- `recon/`: Python package (images + GEOM/QM9 + OOD + test-time canonicalization).
- `configs/`: JSON configs for dataset building and training runs.

## Installation

```bash
conda env create -f environment.yml
conda activate recon
pip install -e .
```

All dataset paths in configs and CLI defaults use `scratch_root` (defaults to `"."`).
Set it to wherever your data lives, e.g. `--scratch_root /data/myuser` or edit the
JSON configs directly. Dataset paths like `datasets/mnist_processed/mnist6090_train.pkl`
are resolved relative to `scratch_root`.

## Datasets (build)

Images:

```bash
python3 -m recon.cli.make_dataset_images \
  --config configs/datasets/images/mnist6090.json
```

FashionMNIST variant:

```bash
python3 -m recon.cli.make_dataset_images \
  --config configs/datasets/images/fashion_gaussian_x3.json
```

GEOM/QM9:

```bash
python3 -m recon.cli.make_dataset_geom_qm9 \
  --config configs/datasets/geom/geom_rmsd1.5_n64_F3axes.json
```

## Training

Images (MNIST default):

```bash
python3 -m recon.cli.train_images \
  --config_path configs/train/images/mnist_ssl_default.json
```

Images (Fashion default):

```bash
python3 -m recon.cli.train_images \
  --config_path configs/train/images/fashion_ssl_default.json
```

GEOM/QM9 (default):

```bash
python3 -m recon.cli.train_geom \
  --config_path configs/train/geom/geom_ssl_default.json
```

## OOD pose detection

Images (uses the upright MNIST test set by default for on-the-fly random rotations):

```bash
python3 -m recon.cli.ood_images \
  --checkpoint_path /path/to/best_theta_model.pt \
  --dataset_name mnist
```

The `--data_path_test` flag defaults to `datasets/mnist/mnist_test.amat` (relative to
`scratch_root`). This must be the vanilla test set; random rotations are applied on the
fly during evaluation.

GEOM/QM9:

First build an OOD dataset from an ID GEOM dataset:

```bash
python3 -m recon.cli.make_ood_geom_dataset \
  --base_dataset_path /path/to/id_dataset.pt \
  --output_dataset_path /path/to/ood_dataset.pt
```

```bash
python3 -m recon.cli.ood_geom \
  --ie_encoder_checkpoint_path /path/to/pretrain_best_encoder_model.pt \
  --centering_predictor_checkpoint_path /path/to/ssl_best_model_Gamma_model.pt \
  --matrix_fisher_predictor_checkpoint_path /path/to/ssl_best_model_F_model.pt \
  --ood_dataset_path /path/to/ood_dataset.pt
```

## Test-time canonicalization

### Images

Train a ResNet-18 on upright MNIST 12k (no augmentations), then evaluate on a rotated
test set under no canonicalization, IE-AE, and RECON:

```bash
python3 -m recon.cli.canonicalization_benchmark \
  --dataset_name mnist \
  --rotated_test_pkl /path/to/mnist6090_test.pkl \
  --ssl_checkpoint /path/to/best_theta_model.pt \
  --scratch_root /path/to/data_root \
  --out_dir ./canon_benchmark_out
```

To skip classifier training and reuse a saved checkpoint:

```bash
python3 -m recon.cli.canonicalization_benchmark \
  --dataset_name mnist \
  --rotated_test_pkl /path/to/mnist6090_test.pkl \
  --ssl_checkpoint /path/to/best_theta_model.pt \
  --classifier_checkpoint ./canon_benchmark_out/best_classifier.pt \
  --scratch_root /path/to/data_root \
  --out_dir ./canon_benchmark_out
```

### GEOM/QM9

Train a GCN on gt-aligned GEOM-QM9 conformers (SMILES classification), then evaluate
on the augmented (rotated) test set:

```bash
python3 -m recon.cli.canonicalization_benchmark_geom \
  --train_dataset /path/to/gt_aligned_train.pt \
  --val_dataset /path/to/gt_aligned_val.pt \
  --test_dataset /path/to/augmented_test.pt \
  --ie_encoder_ckpt /path/to/pretrain_best_encoder_model.pt \
  --centering_ckpt /path/to/ssl_best_model_Gamma_model.pt \
  --out_dir ./geom_benchmark_out
```

To skip classifier training:

```bash
python3 -m recon.cli.canonicalization_benchmark_geom \
  --train_dataset /path/to/gt_aligned_train.pt \
  --val_dataset /path/to/gt_aligned_val.pt \
  --test_dataset /path/to/augmented_test.pt \
  --ie_encoder_ckpt /path/to/pretrain_best_encoder_model.pt \
  --centering_ckpt /path/to/ssl_best_model_Gamma_model.pt \
  --classifier_checkpoint ./geom_benchmark_out/best_gcn_classifier.pt \
  --out_dir ./geom_benchmark_out
```
