from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from torch import nn
from torch.utils.data import DataLoader, Dataset

from perturbinggenes.models.training_utils import (
    build_scheduler,
    current_learning_rate,
    step_scheduler,
)
from perturbinggenes.utils import resolve_device, set_deterministic_seed


PROGRAM_LABEL_COLUMNS = ["pre_adipo", "adipo", "lipo", "other"]


@dataclass
class CellAutoencoderConfig:
    latent_dim: int = 64
    hidden_dim: int = 512
    dropout: float = 0.1
    decoder_mode: str = "linear_residual"
    zero_init_residual_decoder: bool = True
    batch_size: int = 256
    epochs_ae: int = 50
    lr_ae: float = 1e-3
    learning_rate: Optional[float] = None
    min_learning_rate: float = 1e-5
    weight_decay: float = 1e-5
    scheduler_type: str = "none"
    warmup_epochs: int = 0
    max_epochs: int = 0
    patience: int = 10
    lr_decay_factor: float = 0.5
    beta_kl: float = 1e-4
    kl_warmup_epochs: int = 10
    free_bits_kl: float = 0.0
    lambda_program: float = 0.0
    seed: int = 42
    device: str = "auto"


class CellExpressionDataset(Dataset):
    def __init__(self, X: Any, program_targets: Optional[np.ndarray]) -> None:
        self.X = X
        self.n_obs = int(X.shape[0])
        self.program_targets = (
            None
            if program_targets is None
            else torch.from_numpy(np.asarray(program_targets, dtype=np.float32))
        )

    def __len__(self) -> int:
        return self.n_obs

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.X[idx]
        if sparse.issparse(row):
            row = row.toarray()
        item = {"x": torch.from_numpy(np.asarray(row, dtype=np.float32).reshape(-1))}
        if self.program_targets is not None:
            item["program_target"] = self.program_targets[idx]
        return item


class CellAutoencoder(nn.Module):
    def __init__(
        self,
        *,
        input_dim: int,
        latent_dim: int,
        hidden_dim: int,
        dropout: float,
        variational: bool,
        decoder_mode: str = "linear_residual",
        zero_init_residual_decoder: bool = True,
        n_program_targets: int = 0,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.variational = bool(variational)
        self.decoder_mode = str(decoder_mode)
        self.n_program_targets = int(n_program_targets)

        self.encoder_backbone = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.encoder_mu = nn.Linear(hidden_dim, latent_dim)
        self.encoder_logvar = nn.Linear(hidden_dim, latent_dim) if variational else None
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )
        self.linear_decoder = (
            nn.Linear(latent_dim, input_dim)
            if self.decoder_mode == "linear_residual"
            else None
        )
        if self.decoder_mode not in {"mlp", "linear_residual"}:
            raise ValueError(f"Unsupported decoder_mode={self.decoder_mode!r}")
        if self.decoder_mode == "linear_residual" and zero_init_residual_decoder:
            final_layer = self.decoder[-1]
            nn.init.zeros_(final_layer.weight)
            nn.init.zeros_(final_layer.bias)
        self.program_head = (
            nn.Sequential(
                nn.Linear(latent_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, n_program_targets),
            )
            if n_program_targets > 0
            else None
        )

    def encode(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        hidden = self.encoder_backbone(x)
        mu = self.encoder_mu(hidden)
        if not self.variational:
            return mu, mu, None
        logvar = self.encoder_logvar(hidden)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        return z, mu, logvar

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        residual = self.decoder(z)
        if self.linear_decoder is None:
            return residual
        return self.linear_decoder(z) + residual

    def forward(self, x: torch.Tensor) -> dict[str, Optional[torch.Tensor]]:
        z, mu, logvar = self.encode(x)
        recon = self.decode(z)
        program_logits = self.program_head(z) if self.program_head is not None else None
        return {
            "z": z,
            "mu": mu,
            "logvar": logvar,
            "recon": recon,
            "program_logits": program_logits,
        }


@dataclass
class TrainedCellAutoencoder:
    model: CellAutoencoder
    config: CellAutoencoderConfig
    gene_names: list[str]
    label_columns: list[str]
    program_loss_kind: Optional[str]
    device: Any
    model_name: str
    checkpoint_path: Path

    def encode_matrix(self, X: Any, *, batch_size: Optional[int] = None) -> np.ndarray:
        self.model.eval()
        batches: list[np.ndarray] = []
        n_obs = int(X.shape[0])
        use_batch_size = int(batch_size or self.config.batch_size)
        with torch.no_grad():
            for start in range(0, n_obs, use_batch_size):
                batch_slice = X[start : start + use_batch_size]
                if sparse.issparse(batch_slice):
                    batch_slice = batch_slice.toarray()
                batch = torch.from_numpy(np.asarray(batch_slice, dtype=np.float32)).to(
                    self.device
                )
                outputs = self.model(batch)
                batches.append(
                    outputs["mu"].detach().cpu().numpy().astype(np.float32, copy=False)
                )
        if not batches:
            return np.zeros((0, self.model.latent_dim), dtype=np.float32)
        return np.concatenate(batches, axis=0)

    def encode_adata(self, adata: Any) -> np.ndarray:
        return self.encode_matrix(adata[:, self.gene_names].X)

    def decode_latents(
        self, z: np.ndarray, *, batch_size: Optional[int] = None
    ) -> np.ndarray:
        self.model.eval()
        outputs: list[np.ndarray] = []
        z = np.asarray(z, dtype=np.float32)
        use_batch_size = int(batch_size or self.config.batch_size)
        with torch.no_grad():
            for start in range(0, z.shape[0], use_batch_size):
                batch = torch.from_numpy(z[start : start + use_batch_size]).to(
                    self.device
                )
                recon = self.model.decode(batch)
                outputs.append(
                    recon.detach().cpu().numpy().astype(np.float32, copy=False)
                )
        if not outputs:
            return np.zeros((0, len(self.gene_names)), dtype=np.float32)
        return np.concatenate(outputs, axis=0)

    def decode_torch(self, z: torch.Tensor) -> torch.Tensor:
        return self.model.decode(z)


def extract_cell_program_targets(
    adata: Any,
) -> tuple[Optional[np.ndarray], list[str], Optional[str]]:
    columns = [
        column for column in PROGRAM_LABEL_COLUMNS if column in adata.obs.columns
    ]
    if not columns:
        return None, [], None
    targets = np.column_stack(
        [np.asarray(adata.obs[column], dtype=np.float32) for column in columns]
    ).astype(np.float32, copy=False)
    row_sums = targets.sum(axis=1)
    if np.allclose(row_sums, 1.0):
        return targets, columns, "cross_entropy"
    return targets, columns, "bce"


def _program_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    loss_kind: Optional[str],
) -> torch.Tensor:
    if loss_kind is None:
        return logits.sum() * 0.0
    if loss_kind == "cross_entropy":
        class_targets = targets.argmax(dim=1)
        return nn.CrossEntropyLoss()(logits, class_targets)
    if loss_kind == "bce":
        return nn.BCEWithLogitsLoss()(logits, targets)
    raise ValueError(f"Unsupported loss_kind={loss_kind!r}")


def _kl_divergence(
    mu: torch.Tensor,
    logvar: Optional[torch.Tensor],
    *,
    free_bits_kl: float = 0.0,
) -> torch.Tensor:
    if logvar is None:
        return mu.sum() * 0.0
    kl_per_dim = 0.5 * torch.mean(torch.exp(logvar) + mu.pow(2) - 1.0 - logvar, dim=0)
    if float(free_bits_kl) > 0.0:
        kl_per_dim = torch.clamp(kl_per_dim, min=float(free_bits_kl))
    return kl_per_dim.sum()


def train_cell_autoencoder(
    *,
    train_adata: Any,
    valid_adata: Any,
    gene_names: list[str],
    config: CellAutoencoderConfig,
    output_dir: Path,
    model_name: str,
    variational: bool,
    use_program_supervision: bool,
) -> tuple[TrainedCellAutoencoder, dict[str, Any]]:
    """Train the reduced flat autoencoder or VAE used in the final experiments."""

    set_deterministic_seed(config.seed)
    device = resolve_device(config.device)

    train_X = train_adata[:, gene_names].X
    valid_X = valid_adata[:, gene_names].X
    train_program_targets, label_columns, loss_kind = extract_cell_program_targets(
        train_adata
    )
    valid_program_targets, _, _ = extract_cell_program_targets(valid_adata)
    if not use_program_supervision:
        train_program_targets = None
        valid_program_targets = None
        label_columns = []
        loss_kind = None

    model = CellAutoencoder(
        input_dim=train_X.shape[1],
        latent_dim=config.latent_dim,
        hidden_dim=config.hidden_dim,
        dropout=config.dropout,
        variational=variational,
        decoder_mode=config.decoder_mode,
        zero_init_residual_decoder=config.zero_init_residual_decoder,
        n_program_targets=(
            0 if train_program_targets is None else train_program_targets.shape[1]
        ),
    ).to(device)
    train_epochs = int(config.max_epochs or config.epochs_ae)
    learning_rate = float(
        config.learning_rate if config.learning_rate is not None else config.lr_ae
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=config.weight_decay
    )
    scheduler = build_scheduler(
        optimizer,
        scheduler_type=config.scheduler_type,
        warmup_epochs=config.warmup_epochs,
        max_epochs=train_epochs,
        min_learning_rate=config.min_learning_rate,
        patience=config.patience,
        lr_decay_factor=config.lr_decay_factor,
    )
    recon_loss_fn = nn.HuberLoss()

    train_loader = DataLoader(
        CellExpressionDataset(train_X, train_program_targets),
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=0,
    )
    valid_loader = DataLoader(
        CellExpressionDataset(valid_X, valid_program_targets),
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
    )

    best_state: Optional[dict[str, Any]] = None
    best_valid_loss = float("inf")
    history_rows: list[dict[str, float | int | str]] = []

    for epoch in range(train_epochs):
        model.train()
        train_recon = 0.0
        train_kl = 0.0
        train_program = 0.0
        train_total = 0.0
        train_batches = 0
        beta_scale = min(1.0, float(epoch + 1) / max(config.kl_warmup_epochs, 1))
        for batch in train_loader:
            x = batch["x"].to(device)
            program_target = batch.get("program_target")
            program_target = (
                None if program_target is None else program_target.to(device)
            )
            outputs = model(x)
            recon_loss = recon_loss_fn(outputs["recon"], x)
            kl_loss = _kl_divergence(
                outputs["mu"], outputs["logvar"], free_bits_kl=config.free_bits_kl
            )
            if outputs["program_logits"] is not None and program_target is not None:
                program_loss = _program_loss(
                    outputs["program_logits"], program_target, loss_kind=loss_kind
                )
            else:
                program_loss = recon_loss * 0.0
            total_loss = (
                recon_loss
                + config.beta_kl * beta_scale * kl_loss
                + config.lambda_program * program_loss
            )
            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            optimizer.step()

            train_recon += float(recon_loss.detach().cpu().item())
            train_kl += float(kl_loss.detach().cpu().item())
            train_program += float(program_loss.detach().cpu().item())
            train_total += float(total_loss.detach().cpu().item())
            train_batches += 1

        model.eval()
        valid_recon = 0.0
        valid_kl = 0.0
        valid_program = 0.0
        valid_total = 0.0
        valid_batches = 0
        with torch.no_grad():
            for batch in valid_loader:
                x = batch["x"].to(device)
                program_target = batch.get("program_target")
                program_target = (
                    None if program_target is None else program_target.to(device)
                )
                outputs = model(x)
                recon_loss = recon_loss_fn(outputs["recon"], x)
                kl_loss = _kl_divergence(
                    outputs["mu"], outputs["logvar"], free_bits_kl=config.free_bits_kl
                )
                if outputs["program_logits"] is not None and program_target is not None:
                    program_loss = _program_loss(
                        outputs["program_logits"], program_target, loss_kind=loss_kind
                    )
                else:
                    program_loss = recon_loss * 0.0
                total_loss = (
                    recon_loss
                    + config.beta_kl * beta_scale * kl_loss
                    + config.lambda_program * program_loss
                )
                valid_recon += float(recon_loss.detach().cpu().item())
                valid_kl += float(kl_loss.detach().cpu().item())
                valid_program += float(program_loss.detach().cpu().item())
                valid_total += float(total_loss.detach().cpu().item())
                valid_batches += 1

        valid_total_mean = valid_total / max(valid_batches, 1)
        step_scheduler(
            scheduler,
            scheduler_type=config.scheduler_type,
            valid_metric=valid_total_mean,
        )

        epoch_row = {
            "model_name": model_name,
            "epoch": epoch + 1,
            "train_recon_loss": train_recon / max(train_batches, 1),
            "train_kl_loss": train_kl / max(train_batches, 1),
            "train_program_loss": train_program / max(train_batches, 1),
            "train_total_loss": train_total / max(train_batches, 1),
            "valid_recon_loss": valid_recon / max(valid_batches, 1),
            "valid_kl_loss": valid_kl / max(valid_batches, 1),
            "valid_program_loss": valid_program / max(valid_batches, 1),
            "valid_total_loss": valid_total_mean,
            "beta_scale": beta_scale,
            "learning_rate": current_learning_rate(optimizer),
        }
        history_rows.append(epoch_row)
        if epoch_row["valid_total_loss"] < best_valid_loss:
            best_valid_loss = float(epoch_row["valid_total_loss"])
            best_state = {
                "model_state_dict": model.state_dict(),
                "epoch": epoch + 1,
                "valid_total_loss": best_valid_loss,
                "history_row": epoch_row,
            }

    if best_state is None:
        raise RuntimeError(f"{model_name} did not produce a valid checkpoint.")

    model.load_state_dict(best_state["model_state_dict"])
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / f"{model_name}.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": asdict(config),
            "model_name": model_name,
            "gene_names": gene_names,
            "label_columns": label_columns,
            "program_loss_kind": loss_kind,
            "variational": variational,
            "use_program_supervision": use_program_supervision,
            "decoder_mode": config.decoder_mode,
            "input_dim": len(gene_names),
            "best_epoch": int(best_state["epoch"]),
            "best_valid_total_loss": float(best_state["valid_total_loss"]),
        },
        checkpoint_path,
    )
    pd.DataFrame(history_rows).to_csv(
        output_dir / f"{model_name}_history.csv", index=False
    )

    trained = TrainedCellAutoencoder(
        model=model,
        config=config,
        gene_names=list(gene_names),
        label_columns=label_columns,
        program_loss_kind=loss_kind,
        device=device,
        model_name=model_name,
        checkpoint_path=checkpoint_path,
    )
    summary = {
        "model_name": model_name,
        "checkpoint_path": str(checkpoint_path),
        "latent_dim": int(config.latent_dim),
        "input_dim": int(len(gene_names)),
        "variational": bool(variational),
        "use_program_supervision": bool(use_program_supervision),
        "decoder_mode": config.decoder_mode,
        "program_loss_kind": loss_kind,
        "best_epoch": int(best_state["epoch"]),
        "best_valid_total_loss": float(best_state["valid_total_loss"]),
        "best_valid_recon_loss": float(best_state["history_row"]["valid_recon_loss"]),
        "best_valid_kl_loss": float(best_state["history_row"]["valid_kl_loss"]),
        "best_valid_program_loss": float(
            best_state["history_row"]["valid_program_loss"]
        ),
    }
    return trained, summary


__all__ = [
    "CellAutoencoder",
    "CellAutoencoderConfig",
    "CellExpressionDataset",
    "PROGRAM_LABEL_COLUMNS",
    "TrainedCellAutoencoder",
    "_kl_divergence",
    "_program_loss",
    "extract_cell_program_targets",
    "train_cell_autoencoder",
]
