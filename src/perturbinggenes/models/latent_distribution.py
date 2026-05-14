from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import torch
from torch import nn


@dataclass
class ResidualBanks:
    by_guide_count: dict[int, np.ndarray]
    by_perturbation_type: dict[str, np.ndarray]


@dataclass
class DiagonalGaussianConfig:
    hidden_dim: int = 256
    dropout: float = 0.1
    lr: float = 1e-3
    learning_rate: Optional[float] = None
    min_learning_rate: float = 1e-5
    weight_decay: float = 1e-5
    epochs: int = 50
    scheduler_type: str = "none"
    warmup_epochs: int = 0
    max_epochs: int = 0
    patience: int = 10
    lr_decay_factor: float = 0.5
    lambda_nll: float = 0.1
    min_type_residuals: int = 32
    logvar_min: float = -8.0
    logvar_max: float = 4.0


class DiagonalGaussianVarianceHead(nn.Module):
    def __init__(
        self,
        *,
        input_dim: int,
        hidden_dim: int,
        latent_dim: int,
        dropout: float,
        logvar_min: float,
        logvar_max: float,
    ) -> None:
        super().__init__()
        self.logvar_min = float(logvar_min)
        self.logvar_max = float(logvar_max)
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        logvar = self.network(features)
        return torch.clamp(logvar, min=self.logvar_min, max=self.logvar_max)


def build_residual_banks(
    *,
    perturbation_latent_means: dict[str, np.ndarray],
    perturbation_cell_latents: dict[str, np.ndarray],
    perturbation_metadata: dict[str, dict[str, Any]],
) -> ResidualBanks:
    """Build pooled residual banks used by the current sampler family."""

    by_guide_count: dict[int, list[np.ndarray]] = {}
    by_perturbation_type: dict[str, list[np.ndarray]] = {}
    for perturbation, cell_latents in perturbation_cell_latents.items():
        if (
            perturbation not in perturbation_latent_means
            or perturbation not in perturbation_metadata
        ):
            continue
        mean_latent = np.asarray(
            perturbation_latent_means[perturbation], dtype=np.float32
        )
        residuals = np.asarray(cell_latents, dtype=np.float32) - mean_latent[None, :]
        metadata = perturbation_metadata[perturbation]
        guide_count = int(metadata["guide_count"])
        perturbation_type = str(metadata["perturbation_type"])
        by_guide_count.setdefault(guide_count, []).append(residuals)
        by_perturbation_type.setdefault(perturbation_type, []).append(residuals)
    return ResidualBanks(
        by_guide_count={
            guide_count: np.concatenate(chunks, axis=0).astype(np.float32, copy=False)
            for guide_count, chunks in by_guide_count.items()
            if chunks
        },
        by_perturbation_type={
            perturbation_type: np.concatenate(chunks, axis=0).astype(
                np.float32, copy=False
            )
            for perturbation_type, chunks in by_perturbation_type.items()
            if chunks
        },
    )


def sample_global_std(
    *,
    z_pred: np.ndarray,
    global_latent_std: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    eps = rng.normal(size=(n_samples, len(z_pred))).astype(np.float32)
    return (
        z_pred[None, :] + eps * np.asarray(global_latent_std, dtype=np.float32)[None, :]
    )


def sample_residual_bank(
    *,
    z_pred: np.ndarray,
    residual_bank: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if residual_bank.size == 0:
        return np.repeat(z_pred[None, :], n_samples, axis=0).astype(
            np.float32, copy=False
        )
    indices = rng.integers(low=0, high=residual_bank.shape[0], size=n_samples)
    return z_pred[None, :] + residual_bank[indices]


def sample_family_residuals(
    *,
    z_pred: np.ndarray,
    banks: ResidualBanks,
    guide_count: int,
    perturbation_type: str,
    n_samples: int,
    rng: np.random.Generator,
    min_type_residuals: int,
) -> np.ndarray:
    type_bank = banks.by_perturbation_type.get(perturbation_type)
    if type_bank is not None and type_bank.shape[0] >= int(min_type_residuals):
        return sample_residual_bank(
            z_pred=z_pred,
            residual_bank=type_bank,
            n_samples=n_samples,
            rng=rng,
        )
    guide_bank = banks.by_guide_count.get(int(guide_count))
    if guide_bank is None:
        return np.repeat(z_pred[None, :], n_samples, axis=0).astype(
            np.float32, copy=False
        )
    return sample_residual_bank(
        z_pred=z_pred,
        residual_bank=guide_bank,
        n_samples=n_samples,
        rng=rng,
    )


def sample_diagonal_gaussian(
    *,
    z_pred: np.ndarray,
    logvar_pred: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    eps = rng.normal(size=(n_samples, len(z_pred))).astype(np.float32)
    std = np.exp(0.5 * np.asarray(logvar_pred, dtype=np.float32))
    return z_pred[None, :] + eps * std[None, :]


__all__ = [
    "DiagonalGaussianConfig",
    "DiagonalGaussianVarianceHead",
    "ResidualBanks",
    "build_residual_banks",
    "sample_diagonal_gaussian",
    "sample_family_residuals",
    "sample_global_std",
    "sample_residual_bank",
]
