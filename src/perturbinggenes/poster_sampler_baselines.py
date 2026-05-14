from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd
import torch

import perturbinggenes.models.residual_transport as rt
from perturbinggenes.models import compositional_latent as cl
from perturbinggenes.models.latent_distribution import (
    DiagonalGaussianConfig,
    DiagonalGaussianVarianceHead,
    ResidualBanks,
    build_residual_banks,
    sample_diagonal_gaussian,
    sample_family_residuals,
)
from perturbinggenes.models.training_utils import build_scheduler, step_scheduler
from perturbinggenes.utils import resolve_device


def decode_latents_in_batches(
    adapter: Any, latents: np.ndarray, *, batch_size: int = 256
) -> np.ndarray:
    outputs: list[np.ndarray] = []
    for start in range(0, latents.shape[0], batch_size):
        outputs.append(
            np.asarray(
                adapter.decode_latents(latents[start : start + batch_size]),
                dtype=np.float32,
            )
        )
    return (
        np.concatenate(outputs, axis=0)
        if outputs
        else np.zeros((0, 0), dtype=np.float32)
    )


def build_perturbation_cell_latent_map(
    cell_metadata: pd.DataFrame,
    cell_latents: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
    latent_map: dict[str, np.ndarray] = {}
    metadata_map: dict[str, dict[str, Any]] = {}
    for perturbation, row_index in cell_metadata.groupby(
        "perturbation", sort=True
    ).groups.items():
        idx = cell_metadata.index.get_indexer(row_index)
        latent_map[perturbation] = np.asarray(cell_latents[idx], dtype=np.float32)
        row_meta = cell_metadata.iloc[idx[0]]
        metadata_map[perturbation] = {
            "perturbation": str(perturbation),
            "perturbation_type": str(row_meta["perturbation_type"]),
            "guide_count": int(row_meta["guide_count"]),
            "gene1": str(row_meta["gene1"]),
            "gene2": str(row_meta["gene2"]),
        }
    return latent_map, metadata_map


def _variance_features(
    mean_model: cl.MinimalCompositionalLatentModel,
    *,
    gene1_id: torch.Tensor,
    gene2_id: torch.Tensor,
    guide_count: torch.Tensor,
    z_pred: torch.Tensor,
) -> torch.Tensor:
    e1 = mean_model.gene_embedding(gene1_id)
    e2 = mean_model.gene_embedding(gene2_id)
    guide_idx = torch.clamp(guide_count - 1, min=0, max=1)
    guide_one_hot = torch.nn.functional.one_hot(guide_idx, num_classes=2).to(
        dtype=z_pred.dtype
    )
    return torch.cat(
        [e1 + e2, torch.abs(e1 - e2), e1 * e2, guide_one_hot, z_pred], dim=-1
    )


class CurrentResidualSampler:
    def __init__(
        self,
        *,
        context: Any,
        comp_config: cl.CompositionalLatentConfig,
        variance_config: DiagonalGaussianConfig,
    ) -> None:
        self.context = context
        self.comp_config = comp_config
        self.variance_config = variance_config
        self.device = resolve_device(comp_config.device)
        self.mean_model: Optional[cl.MinimalCompositionalLatentModel] = None
        self.checkpoint: Optional[dict[str, Any]] = None
        self.variance_head: Optional[DiagonalGaussianVarianceHead] = None
        self.residual_banks: Optional[ResidualBanks] = None
        self.global_state_probs = np.full(4, 0.25, dtype=np.float32)
        self.sampling_mode = "family_residual_plus_diagonal_gaussian"

    def fit(self) -> "CurrentResidualSampler":
        self.mean_model, self.checkpoint = cl._load_checkpoint_for_inference(
            checkpoint_path=self.context.mean_variant_dir
            / "compositional_latent_model.pt",
            config=self.comp_config,
        )
        self.global_state_probs = np.bincount(
            rt.ProgramStateHelper.infer_cell_states(
                self.context.bundle.train_adata.obs.copy()
            ),
            minlength=4,
        ).astype(np.float32)
        self.global_state_probs /= max(float(self.global_state_probs.sum()), 1.0)
        self.variance_head = self._train_variance_head()
        train_latent_map, train_metadata_map = build_perturbation_cell_latent_map(
            self.context.train_cell_metadata,
            self.context.train_cell_latents,
        )
        perturbation_latent_means = {
            row.perturbation: np.asarray(row.target_latent_mean, dtype=np.float32)
            for row in self.context.bundle.train_perturbation_targets.itertuples(
                index=False
            )
        }
        self.residual_banks = build_residual_banks(
            perturbation_latent_means=perturbation_latent_means,
            perturbation_cell_latents=train_latent_map,
            perturbation_metadata=train_metadata_map,
        )
        return self

    def _train_variance_head(self) -> DiagonalGaussianVarianceHead:
        assert self.mean_model is not None
        assert self.checkpoint is not None
        for parameter in self.mean_model.parameters():
            parameter.requires_grad = False
        self.mean_model.eval()
        train_latent_map, _ = build_perturbation_cell_latent_map(
            self.context.train_cell_metadata,
            self.context.train_cell_latents,
        )
        valid_latent_map, _ = build_perturbation_cell_latent_map(
            self.context.valid_cell_metadata,
            self.context.valid_cell_latents,
        )
        embedding_dim = int(self.checkpoint["model_hparams"]["embedding_dim"])
        latent_dim = int(self.checkpoint["model_hparams"]["latent_dim"])
        feature_dim = embedding_dim * 3 + 2 + latent_dim
        head = DiagonalGaussianVarianceHead(
            input_dim=feature_dim,
            hidden_dim=self.variance_config.hidden_dim,
            latent_dim=latent_dim,
            dropout=self.variance_config.dropout,
            logvar_min=self.variance_config.logvar_min,
            logvar_max=self.variance_config.logvar_max,
        ).to(self.device)
        train_epochs = int(
            self.variance_config.max_epochs or self.variance_config.epochs
        )
        learning_rate = float(
            self.variance_config.learning_rate
            if self.variance_config.learning_rate is not None
            else self.variance_config.lr
        )
        optimizer = torch.optim.AdamW(
            head.parameters(),
            lr=learning_rate,
            weight_decay=self.variance_config.weight_decay,
        )
        scheduler = build_scheduler(
            optimizer,
            scheduler_type=self.variance_config.scheduler_type,
            warmup_epochs=self.variance_config.warmup_epochs,
            max_epochs=train_epochs,
            min_learning_rate=self.variance_config.min_learning_rate,
            patience=self.variance_config.patience,
            lr_decay_factor=self.variance_config.lr_decay_factor,
        )
        best_state: Optional[dict[str, Any]] = None
        best_valid_nll = float("inf")
        for _ in range(train_epochs):
            head.train()
            for row in self.context.bundle.train_perturbation_targets.itertuples(
                index=False
            ):
                z_cells = train_latent_map[row.perturbation]
                gene1_id = torch.tensor(
                    [self.context.bundle.pair_token_to_id[row.gene1]],
                    dtype=torch.long,
                    device=self.device,
                )
                gene2_id = torch.tensor(
                    [self.context.bundle.pair_token_to_id[row.gene2]],
                    dtype=torch.long,
                    device=self.device,
                )
                guide_count = torch.tensor(
                    [int(row.guide_count)], dtype=torch.long, device=self.device
                )
                with torch.no_grad():
                    outputs = self.mean_model(
                        gene1_id=gene1_id, gene2_id=gene2_id, guide_count=guide_count
                    )
                features = _variance_features(
                    self.mean_model,
                    gene1_id=gene1_id,
                    gene2_id=gene2_id,
                    guide_count=guide_count,
                    z_pred=outputs["z_pred"],
                )
                logvar = head(features)
                z_cells_tensor = torch.from_numpy(z_cells).to(self.device)
                nll = (
                    0.5
                    * (
                        ((z_cells_tensor - outputs["z_pred"]) ** 2) * torch.exp(-logvar)
                        + logvar
                    ).mean()
                )
                optimizer.zero_grad(set_to_none=True)
                (self.variance_config.lambda_nll * nll).backward()
                optimizer.step()

            head.eval()
            valid_nll = 0.0
            valid_rows = 0
            with torch.no_grad():
                for row in self.context.bundle.valid_perturbation_targets.itertuples(
                    index=False
                ):
                    if row.perturbation not in valid_latent_map:
                        continue
                    z_cells = valid_latent_map[row.perturbation]
                    gene1_id = torch.tensor(
                        [self.context.bundle.pair_token_to_id[row.gene1]],
                        dtype=torch.long,
                        device=self.device,
                    )
                    gene2_id = torch.tensor(
                        [self.context.bundle.pair_token_to_id[row.gene2]],
                        dtype=torch.long,
                        device=self.device,
                    )
                    guide_count = torch.tensor(
                        [int(row.guide_count)], dtype=torch.long, device=self.device
                    )
                    outputs = self.mean_model(
                        gene1_id=gene1_id, gene2_id=gene2_id, guide_count=guide_count
                    )
                    features = _variance_features(
                        self.mean_model,
                        gene1_id=gene1_id,
                        gene2_id=gene2_id,
                        guide_count=guide_count,
                        z_pred=outputs["z_pred"],
                    )
                    logvar = head(features)
                    z_cells_tensor = torch.from_numpy(z_cells).to(self.device)
                    nll = (
                        0.5
                        * (
                            ((z_cells_tensor - outputs["z_pred"]) ** 2)
                            * torch.exp(-logvar)
                            + logvar
                        ).mean()
                    )
                    valid_nll += float(nll.detach().cpu().item())
                    valid_rows += 1
            mean_valid_nll = valid_nll / max(valid_rows, 1)
            step_scheduler(
                scheduler,
                scheduler_type=self.variance_config.scheduler_type,
                valid_metric=mean_valid_nll,
            )
            if mean_valid_nll < best_valid_nll:
                best_valid_nll = mean_valid_nll
                best_state = {"state_dict": head.state_dict()}
        if best_state is None:
            raise RuntimeError("Current variance head training failed.")
        head.load_state_dict(best_state["state_dict"])
        return head

    def predict_state_probs(
        self, perturbation: str, metadata: Optional[dict[str, Any]] = None
    ) -> np.ndarray:
        return self.global_state_probs.copy()

    def sample(
        self,
        perturbation: str,
        z_center: np.ndarray,
        n_samples: int,
        rng: np.random.Generator,
        metadata: Optional[dict[str, Any]] = None,
    ) -> np.ndarray:
        if metadata is None:
            raise ValueError("Current sampler requires perturbation metadata.")
        if (
            self.mean_model is None
            or self.variance_head is None
            or self.residual_banks is None
        ):
            raise RuntimeError("Current sampler is not fitted.")
        gene1_id = torch.tensor(
            [self.context.bundle.pair_token_to_id[metadata["gene1"]]],
            dtype=torch.long,
            device=self.device,
        )
        gene2_id = torch.tensor(
            [self.context.bundle.pair_token_to_id[metadata["gene2"]]],
            dtype=torch.long,
            device=self.device,
        )
        guide_count = torch.tensor(
            [int(metadata["guide_count"])], dtype=torch.long, device=self.device
        )
        with torch.no_grad():
            z_pred_torch = torch.from_numpy(
                np.asarray(z_center, dtype=np.float32)[None, :]
            ).to(self.device)
            features = _variance_features(
                self.mean_model,
                gene1_id=gene1_id,
                gene2_id=gene2_id,
                guide_count=guide_count,
                z_pred=z_pred_torch,
            )
            logvar_pred = (
                self.variance_head(features)[0]
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32, copy=False)
            )
        base = sample_family_residuals(
            z_pred=np.asarray(z_center, dtype=np.float32),
            banks=self.residual_banks,
            guide_count=int(metadata["guide_count"]),
            perturbation_type=str(metadata["perturbation_type"]),
            n_samples=int(n_samples),
            rng=rng,
            min_type_residuals=self.variance_config.min_type_residuals,
        )
        return base + sample_diagonal_gaussian(
            z_pred=np.zeros_like(z_center, dtype=np.float32),
            logvar_pred=logvar_pred,
            n_samples=int(n_samples),
            rng=rng,
        )

