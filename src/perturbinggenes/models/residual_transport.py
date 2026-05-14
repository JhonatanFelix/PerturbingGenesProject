from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from perturbinggenes.models.training_utils import (
    build_scheduler,
    current_learning_rate,
    step_scheduler,
)
from perturbinggenes.utils import resolve_device, set_deterministic_seed
from perturbinggenes.utils.data.perturbations import parse_perturbation_string


STATE_NAMES = ("pre_adipo", "adipo_non_lipo", "adipo_lipo", "other")
PAIR_TYPE_NAMES = ("control", "monogenic_nc", "homotypic", "heterotypic")


@dataclass
class ResidualSamplerConfig:
    sampler_type: str
    residual_dim: int = 64
    rank: int = 16
    n_components: int = 1
    n_states: int = 4
    n_neighbors: int = 5
    hidden_dim: int = 256
    dropout: float = 0.1
    epochs: int = 80
    batch_size: int = 512
    lr: float = 1e-3
    learning_rate: Optional[float] = None
    min_learning_rate: float = 1e-5
    weight_decay: float = 1e-5
    scheduler_type: str = "none"
    warmup_epochs: int = 0
    max_epochs: int = 0
    patience: int = 10
    lr_decay_factor: float = 0.5
    lambda_nll: float = 1.0
    lambda_state: float = 1.0
    lambda_mean_lock: float = 0.1
    lambda_variance_ratio: float = 1.0
    lambda_pairwise_ratio: float = 1.0
    logvar_min: float = -8.0
    logvar_max: float = 4.0
    seed: int = 42
    device: str = "auto"


def _stable_rng(seed: int, label: str) -> np.random.Generator:
    digest = hashlib.md5(str(label).encode("utf-8")).hexdigest()
    return np.random.default_rng((int(digest[:8], 16) + int(seed)) % (2**32))


def _robust_truthy_array(series: Optional[pd.Series]) -> np.ndarray:
    if series is None:
        return np.zeros(0, dtype=bool)
    values = series.to_numpy(copy=False)
    parsed = np.zeros(values.shape[0], dtype=bool)
    for idx, value in enumerate(values):
        if pd.isna(value):
            parsed[idx] = False
        elif isinstance(value, (bool, np.bool_)):
            parsed[idx] = bool(value)
        elif isinstance(value, (int, float, np.integer, np.floating)):
            parsed[idx] = float(value) > 0.5
        else:
            parsed[idx] = str(value).strip().lower() in {
                "1",
                "true",
                "t",
                "yes",
                "y",
                "on",
            }
    return parsed


def _variance_ratio_penalty(
    true_expr: np.ndarray, pred_expr: np.ndarray, *, eps: float = 1e-8
) -> float:
    true_array = np.asarray(true_expr, dtype=np.float32)
    pred_array = np.asarray(pred_expr, dtype=np.float32)
    if true_array.shape[0] < 2 or pred_array.shape[0] < 2:
        return 0.0
    true_var = np.var(true_array, axis=0, ddof=1)
    pred_var = np.var(pred_array, axis=0, ddof=1)
    return float(np.mean(np.abs(np.log((pred_var + eps) / (true_var + eps)))))


def _mean_pairwise_distance(
    array: np.ndarray, *, rng: np.random.Generator, n_pairs: int = 1024
) -> float:
    values = np.asarray(array, dtype=np.float32)
    if values.shape[0] < 2:
        return 0.0
    first = rng.integers(0, values.shape[0], size=n_pairs)
    second = rng.integers(0, values.shape[0], size=n_pairs)
    same = first == second
    second[same] = (second[same] + 1) % values.shape[0]
    return float(np.linalg.norm(values[first] - values[second], axis=1).mean())


def _build_optimizer_and_scheduler(
    parameters: Any,
    *,
    config: ResidualSamplerConfig,
) -> tuple[torch.optim.Optimizer, Optional[Any], int]:
    train_epochs = int(config.max_epochs or config.epochs)
    learning_rate = float(
        config.learning_rate if config.learning_rate is not None else config.lr
    )
    optimizer = torch.optim.AdamW(
        parameters, lr=learning_rate, weight_decay=config.weight_decay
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
    return optimizer, scheduler, train_epochs


class ResidualBasis:
    def __init__(
        self,
        *,
        mean: np.ndarray,
        basis: np.ndarray,
        singular_values: np.ndarray,
        explained_variance_ratio: np.ndarray,
        tail_diag_std: np.ndarray,
    ) -> None:
        self.mean = np.asarray(mean, dtype=np.float32)
        self.basis = np.asarray(basis, dtype=np.float32)
        self.singular_values = np.asarray(singular_values, dtype=np.float32)
        self.explained_variance_ratio = np.asarray(
            explained_variance_ratio, dtype=np.float32
        )
        self.tail_diag_std = np.asarray(tail_diag_std, dtype=np.float32)

    @property
    def latent_dim(self) -> int:
        return int(self.mean.shape[0])

    @property
    def residual_dim(self) -> int:
        return int(self.basis.shape[1])

    @classmethod
    def fit(
        cls, residuals: np.ndarray, residual_dim: int, seed: int
    ) -> "ResidualBasis":
        residual_array = np.asarray(residuals, dtype=np.float32)
        if residual_array.ndim != 2:
            raise ValueError("ResidualBasis.fit expects a 2D residual array.")
        mean = residual_array.mean(axis=0, dtype=np.float64).astype(np.float32)
        centered = residual_array - mean[None, :]
        max_rank = min(centered.shape[0], centered.shape[1])
        use_dim = max(1, min(int(residual_dim), max_rank))
        try:
            from sklearn.utils.extmath import randomized_svd  # type: ignore

            _, singular_values, vt = randomized_svd(
                centered, n_components=use_dim, random_state=int(seed)
            )
        except Exception:
            try:
                _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
                singular_values = singular_values[:use_dim]
                vt = vt[:use_dim]
            except np.linalg.LinAlgError as exc:
                raise RuntimeError("ResidualBasis SVD failed.") from exc
        basis = vt.T.astype(np.float32, copy=False)
        total_variance = np.var(centered, axis=0, ddof=1).sum()
        explained = (
            (singular_values.astype(np.float64) ** 2) / max(centered.shape[0] - 1, 1)
            if centered.shape[0] > 1
            else np.zeros_like(singular_values, dtype=np.float64)
        )
        explained_ratio = (explained / max(total_variance, 1e-8)).astype(
            np.float32, copy=False
        )
        projected = centered @ basis
        reconstructed = projected @ basis.T
        tail_residual = centered - reconstructed
        tail_diag_std = np.asarray(tail_residual.std(axis=0), dtype=np.float32)
        tail_diag_std = np.where(tail_diag_std > 1e-6, tail_diag_std, 1e-6).astype(
            np.float32
        )
        return cls(
            mean=mean,
            basis=basis,
            singular_values=np.asarray(singular_values, dtype=np.float32),
            explained_variance_ratio=explained_ratio,
            tail_diag_std=tail_diag_std,
        )

    def transform(self, residuals: np.ndarray) -> np.ndarray:
        centered = np.asarray(residuals, dtype=np.float32) - self.mean[None, :]
        return (centered @ self.basis).astype(np.float32, copy=False)

    def inverse_transform(
        self, factors: np.ndarray, tail_noise: Optional[np.ndarray] = None
    ) -> np.ndarray:
        reconstructed = self.mean[None, :] + (
            np.asarray(factors, dtype=np.float32) @ self.basis.T
        )
        if tail_noise is not None:
            reconstructed = (
                reconstructed
                + np.asarray(tail_noise, dtype=np.float32) * self.tail_diag_std[None, :]
            )
        return reconstructed.astype(np.float32, copy=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean": self.mean,
            "basis": self.basis,
            "singular_values": self.singular_values,
            "explained_variance_ratio": self.explained_variance_ratio,
            "tail_diag_std": self.tail_diag_std,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ResidualBasis":
        return cls(
            mean=np.asarray(payload["mean"], dtype=np.float32),
            basis=np.asarray(payload["basis"], dtype=np.float32),
            singular_values=np.asarray(payload["singular_values"], dtype=np.float32),
            explained_variance_ratio=np.asarray(
                payload["explained_variance_ratio"], dtype=np.float32
            ),
            tail_diag_std=np.asarray(payload["tail_diag_std"], dtype=np.float32),
        )


class ProgramStateHelper:
    @staticmethod
    def infer_cell_states(obs_df: pd.DataFrame) -> np.ndarray:
        pre_adipo = (
            _robust_truthy_array(obs_df["pre_adipo"])
            if "pre_adipo" in obs_df.columns
            else np.zeros(len(obs_df), dtype=bool)
        )
        adipo = (
            _robust_truthy_array(obs_df["adipo"])
            if "adipo" in obs_df.columns
            else np.zeros(len(obs_df), dtype=bool)
        )
        lipo = (
            _robust_truthy_array(obs_df["lipo"])
            if "lipo" in obs_df.columns
            else np.zeros(len(obs_df), dtype=bool)
        )
        states = np.full(len(obs_df), 3, dtype=np.int64)
        states[np.logical_and(adipo, lipo)] = 2
        states[np.logical_and(adipo, ~lipo)] = 1
        states[np.logical_and(~adipo, pre_adipo)] = 0
        return states

    @staticmethod
    def official_from_state_probs(state_probs: Any) -> np.ndarray:
        probs = np.asarray(state_probs, dtype=np.float32)
        if probs.ndim == 1:
            probs = probs[None, :]
        pre_adipo = probs[:, 0]
        adipo = probs[:, 1] + probs[:, 2]
        lipo = probs[:, 2]
        other = probs[:, 3]
        lipo_adipo = lipo / np.maximum(adipo, 1e-8)
        return np.column_stack([pre_adipo, adipo, lipo, other, lipo_adipo]).astype(
            np.float32, copy=False
        )

    @staticmethod
    def perturbation_state_proportions(
        obs_df: pd.DataFrame, perturbation_col: str = "gene"
    ) -> pd.DataFrame:
        """Aggregate per-cell program states into perturbation-level proportions."""

        if perturbation_col not in obs_df.columns:
            raise KeyError(
                f"Missing perturbation column {perturbation_col!r} in obs dataframe."
            )
        work = obs_df.copy()
        work["perturbation"] = (
            work[perturbation_col]
            .astype(str)
            .map(lambda label: parse_perturbation_string(label).perturbation)
        )
        work["_state"] = ProgramStateHelper.infer_cell_states(work)
        rows: list[dict[str, Any]] = []
        for perturbation, group in work.groupby("perturbation", sort=True):
            counts = np.bincount(
                group["_state"].to_numpy(dtype=np.int64), minlength=4
            ).astype(np.float32)
            probs = counts / max(float(counts.sum()), 1.0)
            official = ProgramStateHelper.official_from_state_probs(probs)[0]
            rows.append(
                {
                    "perturbation": perturbation,
                    "state_pre_adipo": float(probs[0]),
                    "state_adipo_non_lipo": float(probs[1]),
                    "state_adipo_lipo": float(probs[2]),
                    "state_other": float(probs[3]),
                    "pre_adipo": float(official[0]),
                    "adipo": float(official[1]),
                    "lipo": float(official[2]),
                    "other": float(official[3]),
                    "lipo_adipo": float(official[4]),
                }
            )
        return pd.DataFrame(rows)


@dataclass
class ConditionalFeatureBuilder:
    gene_vocab: list[str]
    gene_to_id: dict[str, int]
    perturbation_types: list[str]
    perturbation_type_to_id: dict[str, int]
    random_gene_embeddings: np.ndarray

    @classmethod
    def fit(
        cls, metadata_df: pd.DataFrame, *, seed: int
    ) -> "ConditionalFeatureBuilder":
        genes = sorted(
            set(metadata_df["gene1"].astype(str)).union(
                set(metadata_df["gene2"].astype(str))
            )
        )
        perturbation_types = sorted(
            metadata_df["perturbation_type"].astype(str).dropna().unique().tolist()
        )
        rng = _stable_rng(seed, "conditional_feature_builder")
        return cls(
            gene_vocab=genes,
            gene_to_id={gene: idx for idx, gene in enumerate(genes)},
            perturbation_types=perturbation_types,
            perturbation_type_to_id={
                name: idx for idx, name in enumerate(perturbation_types)
            },
            random_gene_embeddings=rng.normal(scale=0.5, size=(len(genes), 8)).astype(
                np.float32
            ),
        )

    @staticmethod
    def infer_pair_type(row: pd.Series | dict[str, Any]) -> str:
        gene1 = str(row["gene1"])
        gene2 = str(row["gene2"])
        perturbation = str(row.get("perturbation", "")).strip() or f"{gene1}+{gene2}"
        record = parse_perturbation_string(perturbation)
        if record.is_control:
            return "control"
        if record.is_monogenic_double or "NC" in {gene1, gene2}:
            return "monogenic_nc"
        if record.is_homotypic_double:
            return "homotypic"
        return "heterotypic"

    def encode_metadata_df(self, metadata_df: pd.DataFrame) -> dict[str, np.ndarray]:
        pair_types = metadata_df.apply(self.infer_pair_type, axis=1)
        guide_count = metadata_df["guide_count"].to_numpy(dtype=np.int64)
        perturbation_type = (
            metadata_df["perturbation_type"]
            .astype(str)
            .map(self.perturbation_type_to_id)
            .fillna(0)
            .to_numpy(dtype=np.int64)
        )
        nc_flag_1 = (metadata_df["gene1"].astype(str) == "NC").to_numpy(
            dtype=np.float32
        )
        nc_flag_2 = (metadata_df["gene2"].astype(str) == "NC").to_numpy(
            dtype=np.float32
        )
        both_nc = np.logical_and(nc_flag_1 > 0.5, nc_flag_2 > 0.5).astype(np.float32)
        pair_type_lookup = {name: idx for idx, name in enumerate(PAIR_TYPE_NAMES)}
        return {
            "gene1_id": metadata_df["gene1"]
            .astype(str)
            .map(self.gene_to_id)
            .to_numpy(dtype=np.int64),
            "gene2_id": metadata_df["gene2"]
            .astype(str)
            .map(self.gene_to_id)
            .to_numpy(dtype=np.int64),
            "guide_count_idx": np.clip(guide_count - 1, 0, 1).astype(np.int64),
            "perturbation_type_id": perturbation_type,
            "pair_type_id": pair_types.map(pair_type_lookup).to_numpy(dtype=np.int64),
            "static_flags": np.column_stack([nc_flag_1, nc_flag_2, both_nc]).astype(
                np.float32, copy=False
            ),
        }

    def encode_single(self, metadata: dict[str, Any]) -> dict[str, np.ndarray]:
        return self.encode_metadata_df(pd.DataFrame([metadata]))

    def neighbor_feature_vector(self, metadata: dict[str, Any]) -> np.ndarray:
        encoded = self.encode_single(metadata)
        g1 = self.random_gene_embeddings[int(encoded["gene1_id"][0])]
        g2 = self.random_gene_embeddings[int(encoded["gene2_id"][0])]
        guide_one_hot = np.zeros(2, dtype=np.float32)
        guide_one_hot[int(encoded["guide_count_idx"][0])] = 1.0
        perturb_one_hot = np.zeros(len(self.perturbation_types), dtype=np.float32)
        perturb_one_hot[int(encoded["perturbation_type_id"][0])] = 1.0
        pair_one_hot = np.zeros(len(PAIR_TYPE_NAMES), dtype=np.float32)
        pair_one_hot[int(encoded["pair_type_id"][0])] = 1.0
        return np.concatenate(
            [
                g1 + g2,
                np.abs(g1 - g2),
                g1 * g2,
                guide_one_hot,
                perturb_one_hot,
                pair_one_hot,
                encoded["static_flags"][0],
            ]
        ).astype(np.float32, copy=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "gene_vocab": self.gene_vocab,
            "gene_to_id": self.gene_to_id,
            "perturbation_types": self.perturbation_types,
            "perturbation_type_to_id": self.perturbation_type_to_id,
            "random_gene_embeddings": self.random_gene_embeddings,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ConditionalFeatureBuilder":
        return cls(
            gene_vocab=list(payload["gene_vocab"]),
            gene_to_id={
                str(key): int(value) for key, value in payload["gene_to_id"].items()
            },
            perturbation_types=list(payload["perturbation_types"]),
            perturbation_type_to_id={
                str(key): int(value)
                for key, value in payload["perturbation_type_to_id"].items()
            },
            random_gene_embeddings=np.asarray(
                payload["random_gene_embeddings"], dtype=np.float32
            ),
        )


class _CellContextDataset(Dataset):
    def __init__(
        self, *, encoded: dict[str, np.ndarray], factors: np.ndarray, states: np.ndarray
    ) -> None:
        self.encoded = encoded
        self.factors = np.asarray(factors, dtype=np.float32)
        self.states = np.asarray(states, dtype=np.int64)

    def __len__(self) -> int:
        return int(self.factors.shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "gene1_id": torch.tensor(
                int(self.encoded["gene1_id"][idx]), dtype=torch.long
            ),
            "gene2_id": torch.tensor(
                int(self.encoded["gene2_id"][idx]), dtype=torch.long
            ),
            "guide_count_idx": torch.tensor(
                int(self.encoded["guide_count_idx"][idx]), dtype=torch.long
            ),
            "perturbation_type_id": torch.tensor(
                int(self.encoded["perturbation_type_id"][idx]), dtype=torch.long
            ),
            "pair_type_id": torch.tensor(
                int(self.encoded["pair_type_id"][idx]), dtype=torch.long
            ),
            "static_flags": torch.from_numpy(
                np.asarray(self.encoded["static_flags"][idx], dtype=np.float32)
            ),
            "factor": torch.from_numpy(self.factors[idx]),
            "state": torch.tensor(int(self.states[idx]), dtype=torch.long),
        }


class _ContextEncoder(nn.Module):
    def __init__(
        self,
        *,
        n_genes: int,
        n_perturbation_types: int,
        hidden_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        emb_dim = max(16, hidden_dim // 16)
        self.gene_embedding = nn.Embedding(n_genes, emb_dim)
        self.guide_embedding = nn.Embedding(2, 4)
        self.perturbation_type_embedding = nn.Embedding(max(n_perturbation_types, 1), 8)
        self.pair_type_embedding = nn.Embedding(len(PAIR_TYPE_NAMES), 8)
        in_dim = emb_dim * 3 + 4 + 8 + 8 + 3
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

    def forward(
        self,
        *,
        gene1_id: torch.Tensor,
        gene2_id: torch.Tensor,
        guide_count_idx: torch.Tensor,
        perturbation_type_id: torch.Tensor,
        pair_type_id: torch.Tensor,
        static_flags: torch.Tensor,
    ) -> torch.Tensor:
        e1 = self.gene_embedding(gene1_id)
        e2 = self.gene_embedding(gene2_id)
        guide = self.guide_embedding(guide_count_idx)
        perturb = self.perturbation_type_embedding(perturbation_type_id)
        pair = self.pair_type_embedding(pair_type_id)
        features = torch.cat(
            [e1 + e2, torch.abs(e1 - e2), e1 * e2, guide, perturb, pair, static_flags],
            dim=-1,
        )
        return self.net(features)


class _StateMfaModel(nn.Module):
    def __init__(
        self,
        *,
        n_genes: int,
        n_perturbation_types: int,
        hidden_dim: int,
        residual_dim: int,
        n_states: int,
        n_components: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.context = _ContextEncoder(
            n_genes=n_genes,
            n_perturbation_types=n_perturbation_types,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
        self.state_head = nn.Linear(hidden_dim, n_states)
        self.logvar_head = nn.Linear(hidden_dim, residual_dim * n_states * n_components)
        self.mean_head = nn.Linear(hidden_dim, residual_dim * n_states * n_components)
        self.mix_head = nn.Linear(hidden_dim, n_states * n_components)
        self.residual_dim = int(residual_dim)
        self.n_states = int(n_states)
        self.n_components = int(n_components)

    def forward(self, **batch: torch.Tensor) -> dict[str, torch.Tensor]:
        hidden = self.context(
            gene1_id=batch["gene1_id"],
            gene2_id=batch["gene2_id"],
            guide_count_idx=batch["guide_count_idx"],
            perturbation_type_id=batch["perturbation_type_id"],
            pair_type_id=batch["pair_type_id"],
            static_flags=batch["static_flags"],
        )
        return {
            "state_logits": self.state_head(hidden),
            "logvar": self.logvar_head(hidden).view(
                -1, self.n_states, self.n_components, self.residual_dim
            ),
            "mean": self.mean_head(hidden).view(
                -1, self.n_states, self.n_components, self.residual_dim
            ),
            "mix_logits": self.mix_head(hidden).view(
                -1, self.n_states, self.n_components
            ),
        }


class _StateClassifier(nn.Module):
    def __init__(
        self,
        *,
        n_genes: int,
        n_perturbation_types: int,
        hidden_dim: int,
        dropout: float,
        n_states: int,
    ) -> None:
        super().__init__()
        self.context = _ContextEncoder(
            n_genes=n_genes,
            n_perturbation_types=n_perturbation_types,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
        self.state_head = nn.Linear(hidden_dim, n_states)

    def forward(self, **batch: torch.Tensor) -> torch.Tensor:
        hidden = self.context(
            gene1_id=batch["gene1_id"],
            gene2_id=batch["gene2_id"],
            guide_count_idx=batch["guide_count_idx"],
            perturbation_type_id=batch["perturbation_type_id"],
            pair_type_id=batch["pair_type_id"],
            static_flags=batch["static_flags"],
        )
        return self.state_head(hidden)


class _BaseResidualSampler:
    def __init__(self, config: ResidualSamplerConfig) -> None:
        self.config = config
        self.device = resolve_device(config.device)
        self.feature_builder: Optional[ConditionalFeatureBuilder] = None
        self.training_history: list[dict[str, Any]] = []
        self.global_state_probs = np.full(4, 0.25, dtype=np.float32)
        self.latent_dim = 0

    def fit(
        self,
        train_records: dict[str, Any],
        valid_records: Optional[dict[str, Any]] = None,
    ) -> "_BaseResidualSampler":
        raise NotImplementedError

    def sample(
        self,
        perturbation: str,
        z_center: np.ndarray,
        n_samples: int,
        rng: np.random.Generator,
        metadata: Optional[dict[str, Any]] = None,
    ) -> np.ndarray:
        raise NotImplementedError

    def predict_state_probs(
        self, perturbation: str, metadata: Optional[dict[str, Any]] = None
    ) -> np.ndarray:
        return self.global_state_probs.copy()

    def _predict_encoded(self, metadata: dict[str, Any]) -> dict[str, torch.Tensor]:
        if self.feature_builder is None:
            raise RuntimeError("Feature builder is not available.")
        encoded = self.feature_builder.encode_single(metadata)
        return {
            key: torch.from_numpy(np.asarray(value)).to(self.device)
            if key == "static_flags"
            else torch.tensor(value, dtype=torch.long, device=self.device)
            for key, value in encoded.items()
        }


class StateAwareMFASampler(_BaseResidualSampler):
    def __init__(self, config: ResidualSamplerConfig) -> None:
        super().__init__(config)
        self.basis: Optional[ResidualBasis] = None
        self.model: Optional[_StateMfaModel] = None

    def fit(
        self,
        train_records: dict[str, Any],
        valid_records: Optional[dict[str, Any]] = None,
    ) -> "StateAwareMFASampler":
        set_deterministic_seed(self.config.seed)
        self.basis = train_records["basis"]
        self.feature_builder = train_records["feature_builder"]
        self.latent_dim = int(train_records["latent_dim"])
        self.global_state_probs = np.asarray(
            train_records["global_state_probs"], dtype=np.float32
        )

        encoded = self.feature_builder.encode_metadata_df(
            train_records["cell_metadata"]
        )  # type: ignore[union-attr]
        dataset = _CellContextDataset(
            encoded=encoded,
            factors=train_records["factors"],
            states=train_records["states"],
        )
        loader = DataLoader(
            dataset, batch_size=self.config.batch_size, shuffle=True, num_workers=0
        )
        valid_loader = None
        if valid_records is not None:
            valid_encoded = self.feature_builder.encode_metadata_df(
                valid_records["cell_metadata"]
            )  # type: ignore[union-attr]
            valid_dataset = _CellContextDataset(
                encoded=valid_encoded,
                factors=valid_records["factors"],
                states=valid_records["states"],
            )
            valid_loader = DataLoader(
                valid_dataset,
                batch_size=self.config.batch_size,
                shuffle=False,
                num_workers=0,
            )

        self.model = _StateMfaModel(
            n_genes=len(self.feature_builder.gene_vocab),  # type: ignore[union-attr]
            n_perturbation_types=len(self.feature_builder.perturbation_types),  # type: ignore[union-attr]
            hidden_dim=self.config.hidden_dim,
            residual_dim=self.basis.residual_dim,
            n_states=self.config.n_states,
            n_components=self.config.n_components,
            dropout=self.config.dropout,
        ).to(self.device)
        optimizer, scheduler, train_epochs = _build_optimizer_and_scheduler(
            self.model.parameters(), config=self.config
        )
        best_state: Optional[dict[str, Any]] = None
        best_valid = float("inf")

        for epoch in range(train_epochs):
            self.model.train()
            train_total = 0.0
            train_batches = 0
            for batch in loader:
                batch = {key: value.to(self.device) for key, value in batch.items()}
                loss = self._batch_loss(batch)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                train_total += float(loss.detach().cpu().item())
                train_batches += 1

            valid_loss = train_total / max(train_batches, 1)
            if valid_loader is not None:
                self.model.eval()
                valid_total = 0.0
                valid_batches = 0
                with torch.no_grad():
                    for batch in valid_loader:
                        batch = {
                            key: value.to(self.device) for key, value in batch.items()
                        }
                        valid_total += float(
                            self._batch_loss(batch).detach().cpu().item()
                        )
                        valid_batches += 1
                valid_loss = valid_total / max(valid_batches, 1)

            step_scheduler(
                scheduler,
                scheduler_type=self.config.scheduler_type,
                valid_metric=valid_loss,
            )
            self.training_history.append(
                {
                    "epoch": epoch + 1,
                    "train_loss": train_total / max(train_batches, 1),
                    "valid_loss": valid_loss,
                    "sampler_type": self.config.sampler_type,
                    "learning_rate": current_learning_rate(optimizer),
                }
            )
            if valid_loss < best_valid:
                best_valid = float(valid_loss)
                best_state = {"state_dict": self.model.state_dict()}

        if best_state is None:
            raise RuntimeError("StateAwareMFASampler did not produce a valid state.")
        self.model.load_state_dict(best_state["state_dict"])
        return self

    def _batch_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        if self.model is None or self.basis is None:
            raise RuntimeError("StateAwareMFASampler model is not initialized.")
        outputs = self.model(**batch)
        state = batch["state"]
        factor = batch["factor"]
        batch_index = torch.arange(state.shape[0], device=self.device)
        chosen_logvar = torch.clamp(
            outputs["logvar"][batch_index, state],
            min=self.config.logvar_min,
            max=self.config.logvar_max,
        )
        chosen_mean = outputs["mean"][batch_index, state]
        mix_logits = outputs["mix_logits"][batch_index, state]
        centered = factor.unsqueeze(1) - chosen_mean
        component_log_prob = -0.5 * (
            (centered.pow(2) * torch.exp(-chosen_logvar)).sum(dim=-1)
            + chosen_logvar.sum(dim=-1)
            + self.basis.residual_dim * math.log(2.0 * math.pi)
        )
        mix_log_prob = torch.log_softmax(mix_logits, dim=-1) + component_log_prob
        nll = -torch.logsumexp(mix_log_prob, dim=-1).mean()
        state_loss = nn.CrossEntropyLoss()(outputs["state_logits"], state)
        mean_penalty = chosen_mean.pow(2).mean()
        return (
            self.config.lambda_nll * nll
            + self.config.lambda_state * state_loss
            + self.config.lambda_mean_lock * mean_penalty
        )

    def predict_state_probs(
        self, perturbation: str, metadata: Optional[dict[str, Any]] = None
    ) -> np.ndarray:
        if self.model is None or metadata is None:
            return self.global_state_probs.copy()
        encoded = self._predict_encoded(metadata)
        self.model.eval()
        with torch.no_grad():
            logits = self.model(**encoded)["state_logits"][0]
        return (
            torch.softmax(logits, dim=-1)
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32, copy=False)
        )

    def sample(
        self,
        perturbation: str,
        z_center: np.ndarray,
        n_samples: int,
        rng: np.random.Generator,
        metadata: Optional[dict[str, Any]] = None,
    ) -> np.ndarray:
        if self.model is None or self.basis is None:
            raise RuntimeError("StateAwareMFASampler is not fitted.")
        if metadata is None:
            metadata = {"perturbation": perturbation}
        encoded = self._predict_encoded(metadata)
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(**encoded)
            state_probs = (
                torch.softmax(outputs["state_logits"][0], dim=-1)
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32, copy=False)
            )
            logvar = (
                torch.clamp(
                    outputs["logvar"][0],
                    min=self.config.logvar_min,
                    max=self.config.logvar_max,
                )
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32, copy=False)
            )
            mean = (
                outputs["mean"][0].detach().cpu().numpy().astype(np.float32, copy=False)
            )
            mix_probs = (
                torch.softmax(outputs["mix_logits"][0], dim=-1)
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32, copy=False)
            )

        sampled_states = rng.choice(
            len(state_probs), size=int(n_samples), p=state_probs
        )
        factors = np.zeros((int(n_samples), self.basis.residual_dim), dtype=np.float32)
        for idx, state_idx in enumerate(sampled_states):
            component_idx = int(
                rng.choice(self.config.n_components, p=mix_probs[state_idx])
            )
            std = np.exp(0.5 * logvar[state_idx, component_idx])
            factors[idx] = (
                mean[state_idx, component_idx]
                + rng.normal(size=self.basis.residual_dim).astype(np.float32) * std
            )
        tail_noise = rng.normal(size=(int(n_samples), self.latent_dim)).astype(
            np.float32
        )
        residuals = self.basis.inverse_transform(factors, tail_noise=tail_noise)
        return (np.asarray(z_center, dtype=np.float32)[None, :] + residuals).astype(
            np.float32, copy=False
        )


class HierarchicalStateResidualSampler(_BaseResidualSampler):
    def __init__(self, config: ResidualSamplerConfig) -> None:
        super().__init__(config)
        self.full_basis: Optional[ResidualBasis] = None
        self.top_basis: Optional[ResidualBasis] = None
        self.bottom_basis: Optional[ResidualBasis] = None
        self.state_classifier: Optional[_StateClassifier] = None
        self.top_latent_dim = 0
        self.bottom_latent_dim = 0
        self.perturbation_table: Optional[pd.DataFrame] = None
        self.global_neighbor_features: dict[str, np.ndarray] = {}
        self.global_observed_centers: dict[str, np.ndarray] = {}
        self.top_state_mixtures: dict[int, dict[str, np.ndarray]] = {}
        self.top_state_factor_bank: dict[tuple[str, int], np.ndarray] = {}
        self.bottom_state_factor_bank: dict[tuple[str, int], np.ndarray] = {}
        self.global_bottom_state_banks: dict[int, np.ndarray] = {}
        self.top_scale = 1.0
        self.bottom_scale = 1.0
        self.calibration_summary: dict[str, float] = {}

    def fit(
        self,
        train_records: dict[str, Any],
        valid_records: Optional[dict[str, Any]] = None,
    ) -> "HierarchicalStateResidualSampler":
        set_deterministic_seed(self.config.seed)
        self.feature_builder = train_records["feature_builder"]
        self.global_state_probs = np.asarray(
            train_records["global_state_probs"], dtype=np.float32
        )
        self.latent_dim = int(train_records["latent_dim"])
        self.top_latent_dim = int(train_records["top_latent_dim"])
        self.bottom_latent_dim = int(train_records["bottom_latent_dim"])
        self.full_basis = train_records["full_basis"]
        self.top_basis = train_records["top_basis"]
        self.bottom_basis = train_records["bottom_basis"]
        self.perturbation_table = train_records["perturbation_table"].copy()
        self.top_state_factor_bank = {
            (str(key[0]), int(key[1])): np.asarray(value, dtype=np.float32)
            for key, value in train_records["top_state_factor_bank"].items()
        }
        self.bottom_state_factor_bank = {
            (str(key[0]), int(key[1])): np.asarray(value, dtype=np.float32)
            for key, value in train_records["bottom_state_factor_bank"].items()
        }

        for row in self.perturbation_table.itertuples(index=False):
            metadata = row._asdict()
            perturbation = str(metadata["perturbation"])
            self.global_neighbor_features[perturbation] = (
                self.feature_builder.neighbor_feature_vector(metadata)
            )  # type: ignore[union-attr]
            self.global_observed_centers[perturbation] = np.asarray(
                metadata["observed_center"], dtype=np.float32
            )

        self._fit_state_classifier(train_records, valid_records=valid_records)
        self._fit_state_banks(train_records)
        if valid_records is not None and valid_records.get("adapter") is not None:
            self._calibrate_dispersion(valid_records)
        return self

    def _fit_state_classifier(
        self, train_records: dict[str, Any], valid_records: Optional[dict[str, Any]]
    ) -> None:
        encoded = self.feature_builder.encode_metadata_df(
            train_records["cell_metadata"]
        )  # type: ignore[union-attr]
        dataset = _CellContextDataset(
            encoded=encoded,
            factors=train_records["factors"],
            states=train_records["states"],
        )
        loader = DataLoader(
            dataset, batch_size=self.config.batch_size, shuffle=True, num_workers=0
        )
        valid_loader = None
        if valid_records is not None:
            valid_encoded = self.feature_builder.encode_metadata_df(
                valid_records["cell_metadata"]
            )  # type: ignore[union-attr]
            valid_dataset = _CellContextDataset(
                encoded=valid_encoded,
                factors=valid_records["factors"],
                states=valid_records["states"],
            )
            valid_loader = DataLoader(
                valid_dataset,
                batch_size=self.config.batch_size,
                shuffle=False,
                num_workers=0,
            )
        self.state_classifier = _StateClassifier(
            n_genes=len(self.feature_builder.gene_vocab),  # type: ignore[union-attr]
            n_perturbation_types=len(self.feature_builder.perturbation_types),  # type: ignore[union-attr]
            hidden_dim=self.config.hidden_dim,
            dropout=self.config.dropout,
            n_states=self.config.n_states,
        ).to(self.device)
        optimizer, scheduler, train_epochs = _build_optimizer_and_scheduler(
            self.state_classifier.parameters(), config=self.config
        )
        best_state: Optional[dict[str, Any]] = None
        best_valid = float("inf")

        for epoch in range(train_epochs):
            self.state_classifier.train()
            train_total = 0.0
            train_batches = 0
            for batch in loader:
                batch = {key: value.to(self.device) for key, value in batch.items()}
                logits = self.state_classifier(**batch)
                loss = nn.CrossEntropyLoss()(logits, batch["state"])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                train_total += float(loss.detach().cpu().item())
                train_batches += 1

            valid_loss = train_total / max(train_batches, 1)
            if valid_loader is not None:
                self.state_classifier.eval()
                valid_total = 0.0
                valid_batches = 0
                with torch.no_grad():
                    for batch in valid_loader:
                        batch = {
                            key: value.to(self.device) for key, value in batch.items()
                        }
                        loss = nn.CrossEntropyLoss()(
                            self.state_classifier(**batch), batch["state"]
                        )
                        valid_total += float(loss.detach().cpu().item())
                        valid_batches += 1
                valid_loss = valid_total / max(valid_batches, 1)

            step_scheduler(
                scheduler,
                scheduler_type=self.config.scheduler_type,
                valid_metric=valid_loss,
            )
            self.training_history.append(
                {
                    "epoch": epoch + 1,
                    "train_loss": train_total / max(train_batches, 1),
                    "valid_loss": valid_loss,
                    "sampler_type": self.config.sampler_type,
                    "learning_rate": current_learning_rate(optimizer),
                }
            )
            if valid_loss < best_valid:
                best_valid = float(valid_loss)
                best_state = {"state_dict": self.state_classifier.state_dict()}

        if best_state is None:
            raise RuntimeError(
                "HierarchicalStateResidualSampler did not fit a state classifier."
            )
        self.state_classifier.load_state_dict(best_state["state_dict"])

    def _fit_state_banks(self, train_records: dict[str, Any]) -> None:
        for state_idx in range(4):
            top_pools = [
                values
                for (perturbation, s_idx), values in train_records[
                    "top_state_factor_bank"
                ].items()
                if int(s_idx) == state_idx and values.shape[0] > 0
            ]
            top_array = (
                np.concatenate(top_pools, axis=0)
                if top_pools
                else np.zeros((1, self.top_basis.residual_dim), dtype=np.float32)
            )
            self.top_state_mixtures[state_idx] = self._fit_empirical_mixture(
                top_array,
                n_components=min(
                    self.config.n_components, max(1, top_array.shape[0] // 8)
                ),
                seed=self.config.seed + 101 + state_idx,
            )
            bottom_pools = [
                values
                for (
                    perturbation,
                    s_idx,
                ), values in self.bottom_state_factor_bank.items()
                if int(s_idx) == state_idx and values.shape[0] > 0
            ]
            self.global_bottom_state_banks[state_idx] = (
                np.concatenate(bottom_pools, axis=0).astype(np.float32, copy=False)
                if bottom_pools
                else np.zeros((1, self.bottom_basis.residual_dim), dtype=np.float32)
            )

    @staticmethod
    def _fit_empirical_mixture(
        samples: np.ndarray, *, n_components: int, seed: int
    ) -> dict[str, np.ndarray]:
        sample_array = np.asarray(samples, dtype=np.float32)
        if sample_array.shape[0] < max(8, n_components * 4):
            mean = sample_array.mean(axis=0, dtype=np.float32)[None, :]
            var = sample_array.var(axis=0, dtype=np.float32)[None, :] + 1e-4
            return {
                "weights": np.array([1.0], dtype=np.float32),
                "means": mean,
                "logvars": np.log(var).astype(np.float32, copy=False),
            }
        rng = _stable_rng(
            seed, f"empirical_mixture::{sample_array.shape[0]}::{n_components}"
        )
        centers = sample_array[
            rng.choice(sample_array.shape[0], size=n_components, replace=False)
        ].copy()
        assignment = np.zeros(sample_array.shape[0], dtype=np.int64)
        for _ in range(8):
            distances = np.sum(
                (sample_array[:, None, :] - centers[None, :, :]) ** 2, axis=-1
            )
            assignment = np.argmin(distances, axis=1)
            for component in range(n_components):
                mask = assignment == component
                if np.any(mask):
                    centers[component] = sample_array[mask].mean(axis=0)
        weights: list[float] = []
        means: list[np.ndarray] = []
        logvars: list[np.ndarray] = []
        for component in range(n_components):
            mask = assignment == component
            if not np.any(mask):
                continue
            subset = sample_array[mask]
            weights.append(float(mask.mean()))
            means.append(subset.mean(axis=0, dtype=np.float32))
            logvars.append(
                np.log(subset.var(axis=0, dtype=np.float32) + 1e-4).astype(
                    np.float32, copy=False
                )
            )
        weights_array = np.asarray(weights, dtype=np.float32)
        weights_array /= weights_array.sum()
        return {
            "weights": weights_array,
            "means": np.stack(means).astype(np.float32, copy=False),
            "logvars": np.stack(logvars).astype(np.float32, copy=False),
        }

    def _query_neighbors(
        self, z_center: np.ndarray, metadata: dict[str, Any]
    ) -> list[str]:
        if self.global_observed_centers:
            center = np.asarray(z_center, dtype=np.float32)
            candidates = [
                (float(np.linalg.norm(center - observed_center)), perturbation)
                for perturbation, observed_center in self.global_observed_centers.items()
            ]
        else:
            query = self.feature_builder.neighbor_feature_vector(metadata)  # type: ignore[union-attr]
            candidates = [
                (float(np.linalg.norm(query - vector)), perturbation)
                for perturbation, vector in self.global_neighbor_features.items()
            ]
        candidates.sort(key=lambda item: item[0])
        return [
            perturbation
            for _, perturbation in candidates[: max(int(self.config.n_neighbors), 1)]
        ]

    def predict_state_probs(
        self, perturbation: str, metadata: Optional[dict[str, Any]] = None
    ) -> np.ndarray:
        if self.state_classifier is None or metadata is None:
            return self.global_state_probs.copy()
        encoded = self._predict_encoded(metadata)
        self.state_classifier.eval()
        with torch.no_grad():
            logits = self.state_classifier(**encoded)[0]
            state_probs = (
                torch.softmax(logits, dim=-1)
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32, copy=False)
            )
        neighbors = self._query_neighbors(
            np.asarray(
                metadata.get(
                    "z_center_probe",
                    np.zeros(self.latent_dim, dtype=np.float32),
                ),
                dtype=np.float32,
            ),
            metadata,
        )
        if not neighbors or self.perturbation_table is None:
            return state_probs
        neighbor_rows = self.perturbation_table[
            self.perturbation_table["perturbation"].isin(neighbors)
        ]
        if neighbor_rows.empty:
            return state_probs
        neighbor_state = neighbor_rows[
            [
                "state_pre_adipo",
                "state_adipo_non_lipo",
                "state_adipo_lipo",
                "state_other",
            ]
        ].mean(axis=0).to_numpy(dtype=np.float32)
        blended = 0.5 * state_probs + 0.5 * neighbor_state
        blended /= blended.sum()
        return blended.astype(np.float32, copy=False)

    def _sample_with_scales(
        self,
        *,
        perturbation: str,
        z_center: np.ndarray,
        n_samples: int,
        rng: np.random.Generator,
        metadata: dict[str, Any],
        top_scale: float,
        bottom_scale: float,
    ) -> np.ndarray:
        if self.top_basis is None or self.bottom_basis is None:
            raise RuntimeError("HierarchicalStateResidualSampler is not fitted.")
        metadata_probe = dict(metadata)
        metadata_probe["z_center_probe"] = np.asarray(z_center, dtype=np.float32)
        state_probs = self.predict_state_probs(perturbation, metadata=metadata_probe)
        sampled_states = rng.choice(
            len(state_probs), size=int(n_samples), p=state_probs
        )
        neighbors = self._query_neighbors(z_center, metadata_probe)
        top_center = np.asarray(z_center[: self.top_latent_dim], dtype=np.float32)
        bottom_center = np.asarray(z_center[self.top_latent_dim :], dtype=np.float32)
        top_factors = np.zeros(
            (int(n_samples), self.top_basis.residual_dim), dtype=np.float32
        )
        bottom_factors = np.zeros(
            (int(n_samples), self.bottom_basis.residual_dim), dtype=np.float32
        )

        for idx, state_idx in enumerate(sampled_states):
            pooled_top: list[np.ndarray] = []
            pooled_bottom: list[np.ndarray] = []
            for perturb_name in neighbors:
                top_values = self.top_state_factor_bank.get(
                    (perturb_name, int(state_idx))
                )
                bottom_values = self.bottom_state_factor_bank.get(
                    (perturb_name, int(state_idx))
                )
                if top_values is not None and top_values.shape[0] > 0:
                    pooled_top.append(top_values)
                if bottom_values is not None and bottom_values.shape[0] > 0:
                    pooled_bottom.append(bottom_values)

            if pooled_top:
                empirical_top = np.concatenate(pooled_top, axis=0).astype(
                    np.float32, copy=False
                )
                local_top = self._fit_empirical_mixture(
                    empirical_top,
                    n_components=min(
                        self.config.n_components, max(1, empirical_top.shape[0] // 8)
                    ),
                    seed=self.config.seed + 401 + int(state_idx),
                )
                global_top = self.top_state_mixtures[int(state_idx)]
                shrink = min(
                    1.0, empirical_top.shape[0] / max(self.config.n_neighbors * 24, 1)
                )
                weights = np.asarray(local_top["weights"], dtype=np.float32)
                global_weights = np.asarray(global_top["weights"], dtype=np.float32)
                if weights.shape != global_weights.shape:
                    global_weights = np.ones_like(weights) / float(weights.shape[0])
                weights = shrink * weights + (1.0 - shrink) * global_weights
                weights /= weights.sum()
                means = (
                    shrink * local_top["means"]
                    + (1.0 - shrink)
                    * global_top["means"][: local_top["means"].shape[0]]
                )
                logvars = (
                    shrink * local_top["logvars"]
                    + (1.0 - shrink)
                    * global_top["logvars"][: local_top["logvars"].shape[0]]
                )
            else:
                global_top = self.top_state_mixtures[int(state_idx)]
                weights = np.asarray(global_top["weights"], dtype=np.float32)
                means = np.asarray(global_top["means"], dtype=np.float32)
                logvars = np.asarray(global_top["logvars"], dtype=np.float32)

            component_idx = int(rng.choice(weights.shape[0], p=weights))
            top_std = np.exp(0.5 * logvars[component_idx])
            top_factors[idx] = means[component_idx] + rng.normal(
                size=self.top_basis.residual_dim
            ).astype(np.float32) * top_std * float(top_scale)

            bottom_bank = (
                np.concatenate(pooled_bottom, axis=0).astype(np.float32, copy=False)
                if pooled_bottom
                else self.global_bottom_state_banks[int(state_idx)]
            )
            bottom_factors[idx] = bottom_bank[
                int(rng.integers(0, bottom_bank.shape[0]))
            ] * float(bottom_scale)

        top_tail = rng.normal(size=(int(n_samples), self.top_latent_dim)).astype(
            np.float32
        ) * float(top_scale)
        bottom_tail = rng.normal(size=(int(n_samples), self.bottom_latent_dim)).astype(
            np.float32
        ) * float(bottom_scale)
        top_residual = self.top_basis.inverse_transform(
            top_factors, tail_noise=top_tail
        )
        bottom_residual = self.bottom_basis.inverse_transform(
            bottom_factors, tail_noise=bottom_tail
        )
        return np.concatenate(
            [
                top_center[None, :] + top_residual,
                bottom_center[None, :] + bottom_residual,
            ],
            axis=1,
        ).astype(np.float32, copy=False)

    def _calibrate_dispersion(self, valid_records: dict[str, Any]) -> None:
        adapter = valid_records.get("adapter")
        eval_gene_indices = np.asarray(
            valid_records.get("eval_gene_indices"), dtype=np.int64
        )
        if adapter is None or eval_gene_indices.size == 0:
            return
        best_score = float("inf")
        best_pair = (1.0, 1.0)
        candidates_top = [0.9, 1.0, 1.15, 1.3, 1.5, 1.75]
        candidates_bottom = [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]
        calibration_rows: list[dict[str, Any]] = []

        for top_scale in candidates_top:
            for bottom_scale in candidates_bottom:
                penalties: list[float] = []
                for row in valid_records["perturbation_table"].itertuples(index=False):
                    perturbation = str(row.perturbation)
                    metadata = {
                        "perturbation": perturbation,
                        "gene1": str(row.gene1),
                        "gene2": str(row.gene2),
                        "guide_count": int(row.guide_count),
                        "perturbation_type": str(row.perturbation_type),
                    }
                    z_center = np.asarray(row.observed_center, dtype=np.float32)
                    sampled_latents = self._sample_with_scales(
                        perturbation=perturbation,
                        z_center=z_center,
                        n_samples=int(valid_records.get("n_generated_cells", 100)),
                        rng=_stable_rng(
                            self.config.seed,
                            f"hierarchical_calibration::{perturbation}::{top_scale:.2f}::{bottom_scale:.2f}",
                        ),
                        metadata=metadata,
                        top_scale=float(top_scale),
                        bottom_scale=float(bottom_scale),
                    )
                    sampled_expr = np.asarray(
                        adapter.decode_latents(sampled_latents), dtype=np.float32
                    )[:, eval_gene_indices]
                    actual_expr = np.asarray(
                        valid_records["eval_expr_by_perturbation"][perturbation],
                        dtype=np.float32,
                    )
                    if actual_expr.shape[0] < 4 or sampled_expr.shape[0] < 4:
                        continue
                    variance_penalty = min(
                        _variance_ratio_penalty(actual_expr, sampled_expr), 4.0
                    )
                    true_pairwise = _mean_pairwise_distance(
                        actual_expr,
                        rng=_stable_rng(
                            self.config.seed, f"pairwise_true::{perturbation}"
                        ),
                        n_pairs=1024,
                    )
                    pred_pairwise = _mean_pairwise_distance(
                        sampled_expr,
                        rng=_stable_rng(
                            self.config.seed, f"pairwise_pred::{perturbation}"
                        ),
                        n_pairs=1024,
                    )
                    pairwise_penalty = min(
                        abs((pred_pairwise / max(true_pairwise, 1e-4)) - 1.0), 4.0
                    )
                    mean_drift = min(
                        float(np.mean((sampled_latents.mean(axis=0) - z_center) ** 2)),
                        0.05,
                    )
                    penalties.append(
                        self.config.lambda_variance_ratio * variance_penalty
                        + self.config.lambda_pairwise_ratio * pairwise_penalty
                        + self.config.lambda_mean_lock * mean_drift
                    )
                objective = float(np.mean(penalties)) if penalties else float("inf")
                calibration_rows.append(
                    {
                        "top_scale": float(top_scale),
                        "bottom_scale": float(bottom_scale),
                        "objective": objective,
                    }
                )
                if objective < best_score:
                    best_score = objective
                    best_pair = (float(top_scale), float(bottom_scale))

        self.top_scale, self.bottom_scale = best_pair
        self.calibration_summary = {
            "best_objective": float(best_score),
            "top_scale": float(self.top_scale),
            "bottom_scale": float(self.bottom_scale),
        }
        self.training_history.extend(
            {
                "epoch": int(idx + 1),
                "train_loss": float("nan"),
                "valid_loss": float(row["objective"]),
                "sampler_type": f"{self.config.sampler_type}__calibration_grid",
                "learning_rate": float("nan"),
                "top_scale": float(row["top_scale"]),
                "bottom_scale": float(row["bottom_scale"]),
            }
            for idx, row in enumerate(calibration_rows)
        )

    def sample(
        self,
        perturbation: str,
        z_center: np.ndarray,
        n_samples: int,
        rng: np.random.Generator,
        metadata: Optional[dict[str, Any]] = None,
    ) -> np.ndarray:
        if metadata is None:
            metadata = {"perturbation": perturbation}
        return self._sample_with_scales(
            perturbation=perturbation,
            z_center=np.asarray(z_center, dtype=np.float32),
            n_samples=int(n_samples),
            rng=rng,
            metadata=dict(metadata),
            top_scale=float(self.top_scale),
            bottom_scale=float(self.bottom_scale),
        )


def instantiate_residual_sampler(config: ResidualSamplerConfig) -> _BaseResidualSampler:
    """Instantiate one of the final MFA-based samplers kept in the reduced project."""

    sampler_type = str(config.sampler_type).strip().lower()
    if sampler_type == "state_mfa":
        return StateAwareMFASampler(config)
    if sampler_type in {
        "hierarchical_state_residual",
        "hvae_hierarchical_state_residual",
    }:
        return HierarchicalStateResidualSampler(config)
    raise ValueError(
        f"Unsupported residual sampler type {config.sampler_type!r}. "
        "The reduced project keeps only the final MFA samplers."
    )


__all__ = [
    "ConditionalFeatureBuilder",
    "HierarchicalStateResidualSampler",
    "PAIR_TYPE_NAMES",
    "ProgramStateHelper",
    "ResidualBasis",
    "ResidualSamplerConfig",
    "STATE_NAMES",
    "StateAwareMFASampler",
    "_mean_pairwise_distance",
    "_variance_ratio_penalty",
    "instantiate_residual_sampler",
]
