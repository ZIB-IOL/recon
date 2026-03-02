from __future__ import annotations

import argparse
import os
from pprint import pformat

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
import wandb

from recon.images.data import load_data_configuration, mnist_dataloader
from recon.images.models import SSLSym
from recon.images.pseudolabels import generate_pseudolabels
from recon.lr_schedulers import construct_scheduler
from recon.utils.checkpoints import config_to_str, log_metrics, save_checkpoint, setup_experiment_dir, setup_model
from recon.utils.config import load_json_config, update_namespace


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()

    parser.add_argument("--in_channels", default=1, type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--debug", action="store_true", default=False)

    parser.add_argument("--scheduler_type", type=str, default="cosine")
    parser.add_argument("--scheduler_factor", type=float, default=0.1)
    parser.add_argument("--scheduler_warmup_epochs", type=int, default=5)

    scratch_root_default = "."
    parser.add_argument("--scratch_root", type=str, default=scratch_root_default)
    parser.add_argument(
        "--path_train",
        type=str,
        default=os.path.join(scratch_root_default, "datasets", "mnist_processed", "mnist60_train.pkl"),
    )
    parser.add_argument(
        "--path_test",
        type=str,
        default=os.path.join(scratch_root_default, "datasets", "mnist_processed", "mnist60_test.pkl"),
    )

    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--batch_sz", type=int, default=240)
    parser.add_argument("--hidden_dim", default=128, type=int)
    parser.add_argument("--emb_dim", default=32, type=int)
    parser.add_argument("--pretrain_epochs", default=3, type=int)

    parser.add_argument("--checkpoint_path", type=str, default=None)
    # W&B agent passes booleans as `--flag=False`; support both flag-style and explicit values.
    parser.add_argument("--load_full_model", nargs="?", const=True, default=False, type=_parse_bool)

    parser.add_argument("--ssl_epochs", default=150, type=int)
    parser.add_argument("--lr_theta", default=0.0001, type=float)
    parser.add_argument("--hidden_dim_theta", default=64, type=int)
    parser.add_argument("--emb_dim_theta", default=100, type=int)
    parser.add_argument("--batch_sz_ssl", default=100, type=int)
    parser.add_argument("--n_nearest_neig", default=30, type=int)
    parser.add_argument(
        "--estimator",
        type=str,
        choices=["moments_outliers", "gaussian_no_outliers", "moments", "gaussian"],
        default="moments_outliers",
    )

    parser.add_argument("--gamma_loss_weight", type=float, default=1.0)

    parser.add_argument("--wandb_mode", type=str, default="online")
    parser.add_argument("--log_wandb", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--log_every", type=int, default=50)

    parser.add_argument("--config_path", type=str, default=None)
    return parser


def run_pretrain(net, config):
    params_pretrain = list(net.encoder.parameters()) + list(net.decoder.parameters())
    optimizer_pretrain = torch.optim.Adam(params_pretrain, lr=config.lr)

    train_dataloader, val_dataloader = mnist_dataloader(stage="pretrain", train=True, shuffle=True)

    config.iters_per_train_epoch = len(train_dataloader)
    scheduler_pretrain = construct_scheduler(
        optimizer=optimizer_pretrain,
        scheduler_type=config.scheduler_type,
        scheduler_warmup_epochs=config.scheduler_warmup_epochs,
        iters_per_train_epoch=config.iters_per_train_epoch,
        scheduler_factor=config.scheduler_factor,
        lr=config.lr,
    )

    print("Starting pre-training phase")
    best_validation = float("inf")
    train_iterations = 0

    for epoch_pretrain in range(config.pretrain_epochs):
        print("Pre-training epoch", epoch_pretrain)
        net.train()

        for x, _ in train_dataloader:
            x = x.to(net.device)
            recon, _, _ = net(x)
            recon_loss = F.mse_loss(recon, x)

            optimizer_pretrain.zero_grad()
            recon_loss.backward()
            optimizer_pretrain.step()

            if ((train_iterations % config.log_every) == 0) or (train_iterations == 0):
                metrics = {"epoch": epoch_pretrain, "reconst_loss": recon_loss.item(), "lr": optimizer_pretrain.param_groups[0]["lr"]}
                print(pformat(metrics))
                log_metrics(metrics, prefix="pretrain/train")

            train_iterations += 1
        scheduler_pretrain.step()

        print("Validation step")
        net.eval()
        running_recon_loss = []
        for x, _ in val_dataloader:
            x = x.to(net.device)
            with torch.no_grad():
                recon, _, _ = net(x)
                recon_loss = F.mse_loss(recon, x)
                running_recon_loss.append(recon_loss.item())

        val_metrics = {"reconst_loss": np.mean(running_recon_loss)}
        print(pformat(val_metrics))
        log_metrics(val_metrics, prefix="pretrain/val")

        print(f"Previous best validation loss: {best_validation:.7f}")
        if float(val_metrics["reconst_loss"]) < best_validation:
            best_validation = float(val_metrics["reconst_loss"])
            save_checkpoint(model=net, config=config, save_dir=config.path_save, checkpoint_name="pretrain_best", log_wandb=config.log_wandb)

        save_checkpoint(model=net, config=config, save_dir=config.path_save, checkpoint_name="pretrain_last", log_wandb=config.log_wandb)


def run_ssl(net, theta_pseudolabels, gamma_pseudolabels, config):
    train_dataloader, val_dataloader = mnist_dataloader(
        stage="ssl",
        train=True,
        shuffle=True,
        pseudolabels_theta=theta_pseudolabels,
        pseudolabels_gamma=gamma_pseudolabels,
    )

    print(f"SSL mode: centered (RECON). Gamma loss weight = {config.gamma_loss_weight}")

    combined_params = list(net.theta_function.parameters())
    if getattr(config, "gamma_loss_weight", 1.0) > 0:
        combined_params += list(net.gamma_predictor.parameters())
    else:
        net.gamma_predictor.eval()
        for p in net.gamma_predictor.parameters():
            p.requires_grad = False

    optimizer_ssl = torch.optim.Adam(combined_params, lr=config.lr_theta)

    config.iters_per_train_epoch = len(train_dataloader)
    scheduler_ssl = construct_scheduler(
        optimizer=optimizer_ssl,
        scheduler_type=config.scheduler_type,
        scheduler_warmup_epochs=config.scheduler_warmup_epochs,
        iters_per_train_epoch=config.iters_per_train_epoch,
        scheduler_factor=config.scheduler_factor,
        lr=config.lr_theta,
    )

    print("Starting SSL phase")
    best_theta_loss = float("inf")
    best_gamma_loss = float("inf")
    train_iterations = 0

    gamma_loss_weight = getattr(config, "gamma_loss_weight", 1.0)
    print(f"Using Gamma loss weight: {gamma_loss_weight}")

    if not config.load_full_model:
        if hasattr(net.theta_function, "_initialize_weights"):
            net.theta_function._initialize_weights()
        if hasattr(net.gamma_predictor, "_initialize_weights"):
            net.gamma_predictor._initialize_weights()

    for epoch_ssl in range(config.ssl_epochs):
        print(f"SSL Epoch {epoch_ssl}")
        net.train()

        for x, _, p_theta, p_gamma in train_dataloader:
            optimizer_ssl.zero_grad()
            x = x.to(net.device)
            p_theta = p_theta.to(net.device)
            p_gamma = p_gamma.to(net.device)

            theta_pred = net.theta_function(x).squeeze()

            if gamma_loss_weight > 0.0:
                gamma_angle_pred = net.gamma_predictor(x).squeeze()
            else:
                gamma_angle_pred = torch.zeros(x.size(0), device=x.device)

            theta_loss = F.mse_loss(theta_pred, p_theta)

            if gamma_loss_weight > 0.0:
                diff = gamma_angle_pred - p_gamma
                diff_rad = torch.deg2rad(diff)
                wrapped_diff_rad = torch.atan2(torch.sin(diff_rad), torch.cos(diff_rad))
                wrapped_diff_deg = torch.rad2deg(wrapped_diff_rad)
                gamma_loss = F.mse_loss(wrapped_diff_deg, torch.zeros_like(wrapped_diff_deg))
            else:
                gamma_loss = torch.tensor(0.0, device=x.device)

            total_loss = theta_loss + gamma_loss_weight * gamma_loss
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(combined_params, max_norm=1.0)
            optimizer_ssl.step()

            train_iterations += 1

            if ((train_iterations % config.log_every) == 0) or (train_iterations == 0):
                metrics = {
                    "epoch": epoch_ssl,
                    "total_loss": total_loss.item(),
                    "theta_loss": theta_loss.item(),
                    "gamma_loss": gamma_loss.item(),
                    "lr_ssl": optimizer_ssl.param_groups[0]["lr"],
                }
                print(pformat(metrics))
                log_metrics(metrics, prefix="ssl/train")

        scheduler_ssl.step()

        net.eval()
        running_loss_theta = []
        running_loss_gamma = []

        with torch.no_grad():
            for x, _, p_theta, p_gamma in val_dataloader:
                x = x.to(net.device)
                p_theta = p_theta.to(net.device)
                p_gamma = p_gamma.to(net.device)

                theta_pred = net.theta_function(x).squeeze()
                gamma_angle_pred = net.gamma_predictor(x).squeeze() if gamma_loss_weight > 0.0 else torch.zeros(x.size(0), device=x.device)

                theta_loss = F.mse_loss(theta_pred, p_theta)

                if gamma_loss_weight > 0.0:
                    diff = gamma_angle_pred - p_gamma
                    diff_rad = torch.deg2rad(diff)
                    wrapped_diff_rad = torch.atan2(torch.sin(diff_rad), torch.cos(diff_rad))
                    wrapped_diff_deg = torch.rad2deg(wrapped_diff_rad)
                    gamma_loss = F.mse_loss(wrapped_diff_deg, torch.zeros_like(wrapped_diff_deg))
                else:
                    gamma_loss = torch.tensor(0.0, device=x.device)

                running_loss_theta.append(theta_loss.item())
                running_loss_gamma.append(gamma_loss.item())

        val_loss_theta = np.mean(running_loss_theta)
        val_loss_gamma = np.mean(running_loss_gamma)
        val_metrics = {"theta_loss": val_loss_theta, "gamma_loss": val_loss_gamma}
        print(pformat(val_metrics))
        log_metrics(val_metrics, prefix="ssl/val")

        save_best_theta = False
        save_best_gamma = False
        if val_loss_theta < best_theta_loss:
            best_theta_loss = val_loss_theta
            save_best_theta = True
        if val_loss_gamma < best_gamma_loss:
            best_gamma_loss = val_loss_gamma
            save_best_gamma = True

        if save_best_theta:
            save_checkpoint(model=net, config=config, save_dir=config.path_save, checkpoint_name="ssl_sym_best_theta", log_wandb=config.log_wandb)
        if save_best_gamma:
            save_checkpoint(model=net, config=config, save_dir=config.path_save, checkpoint_name="ssl_sym_best_gamma", log_wandb=config.log_wandb)

        save_checkpoint(model=net, config=config, save_dir=config.path_save, checkpoint_name="ssl_sym_last", log_wandb=config.log_wandb)


def main():
    torch.multiprocessing.set_sharing_strategy("file_system")

    parser = build_argparser()
    # Config precedence: config file provides defaults; CLI/W&B sweep overrides win.
    partial, _unknown = parser.parse_known_args()
    if getattr(partial, "config_path", None):
        overrides = load_json_config(partial.config_path, flatten_wandb=True)
        parser.set_defaults(**overrides)
    config = parser.parse_args()

    config.theta_out_dim = 1

    if config.seed == -1:
        config.seed = np.random.randint(0, 100000)
    pl.seed_everything(config.seed)

    if config.debug:
        torch.autograd.set_detect_anomaly(True)
        os.environ["WANDB_MODE"] = "dryrun"

    if config.log_wandb:
        wandb.init(project="ssl-sym", config=config, mode=config.wandb_mode)
    else:
        os.environ["WANDB_DISABLED"] = "true"
        wandb.init(mode="disabled")

    config.path_save = setup_experiment_dir(config)
    load_data_configuration(config)
    print(f"Config: {config_to_str(config)}")

    net = setup_model(SSLSym, config)
    print(f"Model: {net}")

    if config.checkpoint_path is None:
        run_pretrain(net, config)
        config.checkpoint_path = os.path.join(config.path_save, "pretrain_best_model.pt")
        config.load_full_model = False
        net = setup_model(SSLSym, config)

    print("Generating pseudolabels")
    pseudolabel_dataloader = mnist_dataloader(stage="compute_pseudolabels", train=True, shuffle=False)

    theta_pseudolabels, gamma_pseudolabels = generate_pseudolabels(
        net, pseudolabel_dataloader, config, print_debug=getattr(config, "debug", False),
    )

    run_ssl(net, theta_pseudolabels, gamma_pseudolabels, config)

if __name__ == "__main__":
    main()

