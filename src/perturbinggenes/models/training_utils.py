from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

import torch


@dataclass
class SchedulerConfig:
    scheduler_type: str = "none"
    min_learning_rate: float = 1e-5
    warmup_epochs: int = 0
    max_epochs: int = 0
    patience: int = 10
    lr_decay_factor: float = 0.5


class WarmupCosineScheduler:
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        warmup_epochs: int,
        max_epochs: int,
        min_learning_rate: float,
    ) -> None:
        self.optimizer = optimizer
        self.warmup_epochs = max(int(warmup_epochs), 0)
        self.max_epochs = max(int(max_epochs), 1)
        self.min_learning_rate = float(min_learning_rate)
        self.base_lrs = [float(group["lr"]) for group in optimizer.param_groups]
        self.last_epoch = 0

    def step(self) -> None:
        self.last_epoch += 1
        for base_lr, group in zip(
            self.base_lrs, self.optimizer.param_groups, strict=False
        ):
            group["lr"] = self._lr_for_epoch(base_lr=base_lr, epoch=self.last_epoch)

    def _lr_for_epoch(self, *, base_lr: float, epoch: int) -> float:
        if self.warmup_epochs > 0 and epoch <= self.warmup_epochs:
            warmup_scale = float(epoch) / float(self.warmup_epochs)
            return (
                self.min_learning_rate
                + (base_lr - self.min_learning_rate) * warmup_scale
            )
        cosine_total = max(self.max_epochs - self.warmup_epochs, 1)
        cosine_epoch = min(max(epoch - self.warmup_epochs, 0), cosine_total)
        cosine_scale = 0.5 * (1.0 + math.cos(math.pi * cosine_epoch / cosine_total))
        return (
            self.min_learning_rate + (base_lr - self.min_learning_rate) * cosine_scale
        )


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    scheduler_type: str,
    warmup_epochs: int,
    max_epochs: int,
    min_learning_rate: float,
    patience: int,
    lr_decay_factor: float,
) -> Optional[Any]:
    normalized = str(scheduler_type).strip().lower()
    if normalized in {"", "none", "off"}:
        return None
    if normalized in {"cosine", "cosine_warmup", "warmup_cosine"}:
        return WarmupCosineScheduler(
            optimizer,
            warmup_epochs=warmup_epochs,
            max_epochs=max_epochs,
            min_learning_rate=min_learning_rate,
        )
    if normalized in {"plateau", "reduce_on_plateau", "reducelronplateau"}:
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(lr_decay_factor),
            patience=max(int(patience), 1),
            min_lr=float(min_learning_rate),
        )
    raise ValueError(f"Unsupported scheduler_type={scheduler_type!r}.")


def step_scheduler(
    scheduler: Optional[Any],
    *,
    scheduler_type: str,
    valid_metric: Optional[float] = None,
) -> None:
    if scheduler is None:
        return
    normalized = str(scheduler_type).strip().lower()
    if normalized in {"plateau", "reduce_on_plateau", "reducelronplateau"}:
        metric = float(valid_metric) if valid_metric is not None else math.inf
        scheduler.step(metric)
        return
    scheduler.step()


def current_learning_rate(optimizer: torch.optim.Optimizer) -> float:
    if not optimizer.param_groups:
        return float("nan")
    return float(optimizer.param_groups[0]["lr"])
