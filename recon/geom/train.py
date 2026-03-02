from __future__ import annotations

import argparse
import os

import numpy as np
import pytorch_lightning as pl
import torch
import wandb

from recon.geom.training_phases import (
    evaluate_ssl_model,
    run_pretrain_phase,
    run_pseudolabel_phase,
    run_ssl_phase,
)
from recon.utils.checkpoints import setup_experiment_dir
from recon.utils.config import load_json_config, update_namespace


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="RECON training (GEOM/QM9)")

    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--debug", action="store_true", default=False)
    parser.add_argument("--grad_clip_norm", type=float, default=1.0)
    parser.add_argument(
        "--train_phases",
        type=str,
        nargs="+",
        default=["pretrain_phase", "pseudolabel_computation", "ssl_phase"],
        choices=["pretrain_phase", "pseudolabel_computation", "ssl_phase"],
    )

    parser.add_argument("--scheduler_type", type=str, default="cosine")
    parser.add_argument("--scheduler_factor", type=float, default=0.1)
    parser.add_argument("--scheduler_warmup_epochs", type=int, default=5)

    scratch_root_default = "."
    parser.add_argument("--scratch_root", type=str, default=scratch_root_default)
    parser.add_argument("--path_dataset", type=str, default=os.path.join(scratch_root_default, "datasets"))
    parser.add_argument("--dataset_name", type=str, default="geom_rmsd1.5_n200_F1")

    # IE-AE pretrain
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_sz", type=int, default=32)
    parser.add_argument("--pretrain_epochs", default=50, type=int)
    parser.add_argument("--num_layers", default=5, type=int)
    parser.add_argument("--norm", type=str, default="instance", choices=["batch", "instance"])
    parser.add_argument("--hidden_dim_decoder", default=256, type=int)
    parser.add_argument("--d_inv", default=256, type=int)
    parser.add_argument("--d_inv_proj", default=256, type=int)
    parser.add_argument("--d_eq", default=32, type=int)
    parser.add_argument("--hidden_irreps", default="100x0e + 64x1o + 16x2e + 8x3o", type=str)
    parser.add_argument("--num_res_blocks", default=4, type=int)
    parser.add_argument("--dropout_prob", default=0.0, type=float)
    parser.add_argument("--loss_weight_pretrain", type=float, default=1.0)
    parser.add_argument("--loss_weight_group", type=float, default=0.5)
    parser.add_argument("--max_num_nodes", type=int, default=29)

    # Pseudolabels
    parser.add_argument("--encoder_checkpoint", type=str, default=None)
    parser.add_argument("--n_neighbors", type=int, default=25)
    parser.add_argument("--save_dataset", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--pseudolabel_batch_size", type=int, default=256)
    parser.add_argument("--max_dataset_chunk", type=int, default=2000)

    # SSL
    parser.add_argument("--ssl_epochs", type=int, default=50)
    parser.add_argument("--ssl_lr", type=float, default=1e-4)
    parser.add_argument("--ssl_batch_sz", type=int, default=32)
    parser.add_argument("--ssl_hidden_dim", type=int, default=256)
    parser.add_argument("--ssl_loss_type", type=str, default="mse", choices=["mse", "frobenius"])
    parser.add_argument("--ssl_num_layers", type=int, default=3)
    parser.add_argument("--ssl_hidden_irreps", type=str, default="50x0e + 16x1o + 8x2e + 4x3o")
    parser.add_argument("--ssl_norm", type=str, default="batch")
    parser.add_argument("--ssl_gamma_loss_weight", type=float, default=1.0)

    # Logging
    parser.add_argument("--wandb_mode", type=str, default="online", choices=["online", "offline"])
    parser.add_argument("--log_wandb", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--log_every", type=int, default=50)

    parser.add_argument("--config_path", type=str, default=None)
    return parser


def main():
    torch.set_default_dtype(torch.float32)
    parser = build_argparser()
    config = parser.parse_args()

    if getattr(config, "config_path", None):
        overrides = load_json_config(config.config_path, flatten_wandb=True)
        config = update_namespace(config, overrides)

    if config.seed == -1:
        config.seed = np.random.randint(0, 100000)
    pl.seed_everything(config.seed)

    if config.debug:
        torch.autograd.set_detect_anomaly(True)
        os.environ["WANDB_MODE"] = "dryrun"

    if config.log_wandb:
        wandb.init(project="ssl-sym", config=vars(config), mode=config.wandb_mode)
    else:
        os.environ["WANDB_DISABLED"] = "true"
        wandb.init(mode="disabled")

    config.path_save = setup_experiment_dir(config)
    print(f"Running training phases: {config.train_phases}")

    encoder = None
    if "pretrain_phase" in config.train_phases:
        encoder, decoder = run_pretrain_phase(config)
        config.encoder_checkpoint = os.path.join(config.path_save, "pretrain_best_encoder_model.pt")

    if "pseudolabel_computation" in config.train_phases:
        pseudolabel_path = run_pseudolabel_phase(config, encoder)
        config.pseudolabels_path = pseudolabel_path

    if "ssl_phase" in config.train_phases:
        matrix_fisher_predictor, _centering_predictor = run_ssl_phase(config)
        evaluate_ssl_model(matrix_fisher_predictor, config, device="cuda")


if __name__ == "__main__":
    main()

