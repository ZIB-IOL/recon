from __future__ import annotations

import os
from pprint import pformat

import numpy as np
import torch
import wandb
from torch_geometric.loader import DataLoader

from recon.geom.loss import compute_losses, train_step_standard
from recon.geom.models import CenteringPredictor, IEDecoder, IEEncoder, MatrixFisherPredictor
from recon.geom.pseudolabels import compute_pseudolabels
from recon.geom.utils import initialize_ieae
from recon.lr_schedulers import construct_scheduler
from recon.utils.checkpoints import load_model_standalone, save_checkpoint


def run_pretrain(encoder, decoder, config):
    params_pretrain = list(encoder.parameters()) + list(decoder.parameters())
    optimizer = torch.optim.Adam(params_pretrain, lr=config.lr)

    dataset_train = torch.load(os.path.join(config.path_dataset, f"{config.dataset_name}_train.pt"))
    dataset_val = torch.load(os.path.join(config.path_dataset, f"{config.dataset_name}_val.pt"))

    train_dataloader = DataLoader(dataset_train, batch_size=config.batch_sz, shuffle=True)
    val_dataloader = DataLoader(dataset_val, batch_size=config.batch_sz, shuffle=False)

    config.iters_per_train_epoch = len(train_dataloader)
    scheduler_pretrain = construct_scheduler(
        optimizer=optimizer,
        scheduler_type=config.scheduler_type,
        scheduler_warmup_epochs=config.scheduler_warmup_epochs,
        iters_per_train_epoch=config.iters_per_train_epoch,
        scheduler_factor=config.scheduler_factor,
        lr=config.lr,
    )

    best_validation_pos = float("inf")
    train_iterations = 0

    for epoch in range(config.pretrain_epochs):
        encoder.train()
        decoder.train()

        for data in train_dataloader:
            data = data.to("cuda")
            optimizer.zero_grad()

            _total_loss, pos_loss, atom_loss, relative_loss, _had_error = train_step_standard(
                encoder, decoder, data, config, optimizer
            )

            if (train_iterations % config.log_every == 0) or (train_iterations == 0):
                metrics = {
                    "epoch": epoch + 1,
                    "iteration": train_iterations,
                    "total_loss": pos_loss.item() + atom_loss.item() + relative_loss.item(),
                    "pos_loss": pos_loss.item(),
                    "atom_loss": atom_loss.item(),
                    "relative_loss": relative_loss.item(),
                    "lr": optimizer.param_groups[0]["lr"],
                }
                print(pformat(metrics))
                if config.log_wandb:
                    wandb.log({"pretrain/train/" + k: v for k, v in metrics.items()})

            train_iterations += 1

        scheduler_pretrain.step()

        encoder.eval()
        decoder.eval()
        running_losses = {"pos_loss": []}
        with torch.no_grad():
            for data in val_dataloader:
                data = data.to("cuda")
                _total, pos_loss, _atom_loss, _rel_loss = compute_losses(
                    encoder=encoder,
                    decoder=decoder,
                    data=data,
                    max_num_nodes=config.max_num_nodes,
                    loss_weight_pretrain=config.loss_weight_pretrain,
                    loss_weight_group=config.loss_weight_group,
                )
                running_losses["pos_loss"].append(pos_loss.item())

        val_pos = float(np.mean(running_losses["pos_loss"]))
        val_metrics = {"pos_loss": val_pos}
        print(pformat(val_metrics))

        if val_pos < best_validation_pos:
            best_validation_pos = val_pos
            save_checkpoint(
                model=encoder,
                config=config,
                save_dir=config.path_save,
                checkpoint_name="pretrain_best_encoder",
                log_wandb=config.log_wandb,
            )
            save_checkpoint(
                model=decoder,
                config=config,
                save_dir=config.path_save,
                checkpoint_name="pretrain_best_decoder",
                log_wandb=config.log_wandb,
            )

        save_checkpoint(
            model=encoder,
            config=config,
            save_dir=config.path_save,
            checkpoint_name="pretrain_last_encoder",
            log_wandb=config.log_wandb,
        )
        save_checkpoint(
            model=decoder,
            config=config,
            save_dir=config.path_save,
            checkpoint_name="pretrain_last_decoder",
            log_wandb=config.log_wandb,
        )


def run_pretrain_phase(config):
    encoder, decoder = initialize_ieae(config, device="cuda")
    run_pretrain(encoder, decoder, config)
    return encoder, decoder


def run_pseudolabel_phase(config, encoder=None):
    pseudolabel_dataset_name = f"{config.dataset_name}_train_ssl_centered_{config.n_neighbors}.pt"
    pseudolabel_path_run = os.path.join(config.path_save, pseudolabel_dataset_name)

    if encoder is None:
        if config.encoder_checkpoint is None:
            raise ValueError("Please provide --encoder_checkpoint or run pretrain_phase.")
        encoder, _ = load_model_standalone(IEEncoder, config.encoder_checkpoint)
        encoder = encoder.to("cuda").eval()

    pseudolabel_path = compute_pseudolabels(
        encoder=encoder,
        dataset_path=os.path.join(config.path_dataset, f"{config.dataset_name}_train.pt"),
        device="cuda",
        output_path=pseudolabel_path_run,
        n_neighbors=config.n_neighbors,
        save_dataset=config.save_dataset,
        output_suffix=f"ssl_centered_{config.n_neighbors}",
        log_wandb=config.log_wandb,
        batch_size=config.pseudolabel_batch_size,
        max_dataset_chunk=config.max_dataset_chunk,
    )
    return pseudolabel_path


def run_ssl_phase(config):
    if not hasattr(config, "pseudolabels_path") or config.pseudolabels_path is None:
        config.pseudolabels_path = os.path.join(config.path_save, f"{config.dataset_name}_train_ssl_centered_{config.n_neighbors}.pt")

    dataset_path = config.pseudolabels_path
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset with pseudolabels not found: {dataset_path}.")

    dataset_train = torch.load(dataset_path)
    train_size = int(0.9 * len(dataset_train))
    val_size = len(dataset_train) - train_size
    dataset_train, dataset_val = torch.utils.data.random_split(dataset_train, [train_size, val_size])

    train_dataloader = DataLoader(dataset_train, batch_size=config.ssl_batch_sz, shuffle=True)
    val_dataloader = DataLoader(dataset_val, batch_size=config.ssl_batch_sz, shuffle=False)

    matrix_fisher_predictor = MatrixFisherPredictor(hparams=config).to("cuda")
    centering_predictor = CenteringPredictor(hparams=config).to("cuda")

    combined_params = list(matrix_fisher_predictor.parameters()) + list(centering_predictor.parameters())
    optimizer = torch.optim.Adam(combined_params, lr=config.ssl_lr, weight_decay=1e-4)

    config.iters_per_ssl_epoch = len(train_dataloader)
    scheduler = construct_scheduler(
        optimizer=optimizer,
        scheduler_type=config.scheduler_type,
        scheduler_warmup_epochs=config.scheduler_warmup_epochs,
        iters_per_train_epoch=config.iters_per_ssl_epoch,
        scheduler_factor=config.scheduler_factor,
        lr=config.ssl_lr,
    )

    ssl_gamma_loss_weight = getattr(config, "ssl_gamma_loss_weight", 1.0)
    print(f"Using Gamma loss weight: {ssl_gamma_loss_weight}")

    best_val_loss_F = float("inf")
    best_val_loss_Gamma = float("inf")
    train_iterations = 0

    for epoch in range(config.ssl_epochs):
        matrix_fisher_predictor.train()
        centering_predictor.train()
        for data in train_dataloader:
            data = data.to("cuda")
            optimizer.zero_grad()

            F_pred = matrix_fisher_predictor(data)
            F_target = torch.stack([d.F_pseudolabel for d in data.to_data_list()]).to(F_pred.device)
            loss_F = torch.nn.functional.mse_loss(F_pred, F_target) if config.ssl_loss_type == "mse" else torch.norm(F_pred - F_target, p="fro", dim=(1, 2)).mean()
            loss_F.backward()

            Gamma_pred = centering_predictor(data)
            Gamma_target = torch.stack([d.R_mode for d in data.to_data_list()]).to(Gamma_pred.device)
            loss_Gamma = torch.norm(Gamma_pred - Gamma_target, p="fro", dim=(1, 2)).mean()
            (ssl_gamma_loss_weight * loss_Gamma).backward()

            torch.nn.utils.clip_grad_norm_(combined_params, config.grad_clip_norm)
            optimizer.step()

            if (train_iterations % config.log_every == 0) or (train_iterations == 0):
                metrics = {
                    "epoch": epoch + 1,
                    "iteration": train_iterations,
                    "loss_F": float(loss_F.item()),
                    "loss_Gamma": float(loss_Gamma.item()),
                    "lr": optimizer.param_groups[0]["lr"],
                }
                print(pformat(metrics))
                if config.log_wandb:
                    wandb.log({"ssl/train/" + k: v for k, v in metrics.items()})
            train_iterations += 1

        scheduler.step()

        matrix_fisher_predictor.eval()
        centering_predictor.eval()
        val_loss_F = 0.0
        val_loss_Gamma = 0.0
        num_val_batches = 0
        with torch.no_grad():
            for data in val_dataloader:
                data = data.to("cuda")
                F_pred = matrix_fisher_predictor(data)
                Gamma_pred = centering_predictor(data)
                F_target = torch.stack([d.F_pseudolabel for d in data.to_data_list()]).to(F_pred.device)
                Gamma_target = torch.stack([d.R_mode for d in data.to_data_list()]).to(Gamma_pred.device)
                loss_F = torch.nn.functional.mse_loss(F_pred, F_target) if config.ssl_loss_type == "mse" else torch.norm(F_pred - F_target, p="fro", dim=(1, 2)).mean()
                loss_Gamma = torch.norm(Gamma_pred - Gamma_target, p="fro", dim=(1, 2)).mean()
                val_loss_F += loss_F.item()
                val_loss_Gamma += loss_Gamma.item()
                num_val_batches += 1

        avg_val_loss_F = val_loss_F / max(1, num_val_batches)
        avg_val_loss_Gamma = val_loss_Gamma / max(1, num_val_batches)
        print(pformat({"loss_F": avg_val_loss_F, "loss_Gamma": avg_val_loss_Gamma}))

        if avg_val_loss_F < best_val_loss_F:
            best_val_loss_F = avg_val_loss_F
            save_checkpoint(model=matrix_fisher_predictor, config=config, save_dir=config.path_save, checkpoint_name="ssl_best_model_F", log_wandb=config.log_wandb)
        if avg_val_loss_Gamma < best_val_loss_Gamma:
            best_val_loss_Gamma = avg_val_loss_Gamma
            save_checkpoint(model=centering_predictor, config=config, save_dir=config.path_save, checkpoint_name="ssl_best_model_Gamma", log_wandb=config.log_wandb)

        save_checkpoint(model=matrix_fisher_predictor, config=config, save_dir=config.path_save, checkpoint_name="ssl_last_model_F", log_wandb=config.log_wandb)
        save_checkpoint(model=centering_predictor, config=config, save_dir=config.path_save, checkpoint_name="ssl_last_model_Gamma", log_wandb=config.log_wandb)

    return matrix_fisher_predictor, centering_predictor


def evaluate_ssl_model(model, config, device="cuda"):
    """Minimal evaluation: compare predicted F to ground-truth F on test set."""
    test_path = os.path.join(config.path_dataset, f"{config.dataset_name}_test.pt")
    if not os.path.exists(test_path):
        print(f"Test dataset not found: {test_path}")
        return None
    test_dataset = torch.load(test_path)
    test_loader = DataLoader(test_dataset, batch_size=config.ssl_batch_sz, shuffle=False)
    model.eval().to(device)

    errs = []
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            F_pred = model(batch)
            data_list = batch.to_data_list()
            F_true = torch.stack([d.F_matrix for d in data_list if hasattr(d, "F_matrix") and d.F_matrix is not None]).to(device)
            if F_true.numel() == 0:
                continue
            # Align sizes if some entries missing F_matrix
            if F_true.shape[0] != F_pred.shape[0]:
                continue
            errs.append(torch.nn.functional.mse_loss(F_pred, F_true).item())
    mean_err = float(np.mean(errs)) if errs else float("nan")
    print(f"[ssl/test] mse(F_pred,F_true) = {mean_err:.6f}")
    if getattr(config, "log_wandb", False):
        wandb.log({"ssl/test/mse_F": mean_err})
    return mean_err

