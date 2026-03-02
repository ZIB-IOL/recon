from __future__ import annotations

import torch


class ChainedScheduler(torch.optim.lr_scheduler._LRScheduler):
    """Chain multiple schedulers."""

    def __init__(self, schedulers):
        for scheduler_idx in range(1, len(schedulers)):
            if schedulers[scheduler_idx].optimizer != schedulers[0].optimizer:
                raise ValueError(
                    "ChainedScheduler expects all schedulers to share the same optimizer, "
                    f"but schedulers[0] and schedulers[{scheduler_idx}] differ."
                )
        self._schedulers = list(schedulers)
        self.optimizer = self._schedulers[0].optimizer

    def step(self):
        for scheduler in self._schedulers:
            scheduler.step()

    def state_dict(self):
        state_dict = {key: value for key, value in self.__dict__.items() if key not in ("optimizer", "_schedulers")}
        state_dict["_schedulers"] = [s.state_dict() for s in self._schedulers]
        return state_dict

    def load_state_dict(self, state_dict):
        _schedulers = state_dict.pop("_schedulers")
        self.__dict__.update(state_dict)
        state_dict["_schedulers"] = _schedulers
        for idx, s in enumerate(_schedulers):
            self._schedulers[idx].load_state_dict(s)


def construct_scheduler(
    optimizer,
    scheduler_type: str,
    scheduler_warmup_epochs: int,
    iters_per_train_epoch: int,
    scheduler_factor: float,
    lr: float,
):
    """Create scheduler."""
    warmup_epochs = scheduler_warmup_epochs
    warmup_iterations = scheduler_warmup_epochs * iters_per_train_epoch

    if warmup_epochs > 0:
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=1e-8,
            end_factor=1.0,
            total_iters=warmup_iterations,
        )
    else:
        warmup_scheduler = None

    if scheduler_type == "cosine":
        main_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=warmup_epochs * 2,
            T_mult=2,
            eta_min=lr * 0.01,
        )
    elif scheduler_type == "exponential":
        if scheduler_factor == -1:
            raise ValueError(f"The factor cannot be {scheduler_factor} for scheduler {scheduler_type}")
        main_scheduler = torch.optim.lr_scheduler.ExponentialLR(
            optimizer,
            gamma=scheduler_factor,
            last_epoch=-warmup_iterations,
        )
    else:
        main_scheduler = None

    if warmup_scheduler is not None and main_scheduler is not None:
        return ChainedScheduler([warmup_scheduler, main_scheduler])
    if main_scheduler is not None:
        return main_scheduler
    return warmup_scheduler

