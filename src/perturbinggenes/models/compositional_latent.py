from __future__ import annotations

import hashlib
import importlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import numpy as np
import pandas as pd
import scanpy as sc
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from perturbinggenes.models.training_utils import (
    build_scheduler,
    current_learning_rate,
    step_scheduler,
)
from perturbinggenes.utils import (
    DEVICE_CHOICES,
    load_text_list,
    resolve_device,
    to_numpy,
)
from perturbinggenes.utils.data.constants import CONTROL_TOKEN
from perturbinggenes.utils.data.path import resolve_dataset_paths
from perturbinggenes.utils.data.perturbations import (
    canonical_pair_tokens,
    parse_perturbation_string,
)


PROGRAM_COLUMNS = ["pre_adipo", "adipo", "lipo", "other", "lipo_adipo"]
DEFAULT_OUTPUT_DIR = "artifacts/compositional_latent"


def _resolve_predict_perturbations(
    paths: Any, fallback_perturbations: Iterable[str]
) -> list[str]:
    if (
        paths.predict_perturbations_path
        and Path(paths.predict_perturbations_path).exists()
    ):
        return load_text_list(Path(paths.predict_perturbations_path))
    if (
        paths.local_ground_truth_h5ad_path
        and Path(paths.local_ground_truth_h5ad_path).exists()
    ):
        gtruth = sc.read_h5ad(paths.local_ground_truth_h5ad_path, backed="r")
        try:
            if hasattr(gtruth.obs["gene"], "cat"):
                return list(gtruth.obs["gene"].cat.categories)
            return sorted(pd.unique(gtruth.obs["gene"].astype(str)))
        finally:
            gtruth.file.close()
    return list(fallback_perturbations)


def _resolve_predict_genes(paths: Any, fallback_genes: Iterable[str]) -> list[str]:
    if paths.predict_genes_path and Path(paths.predict_genes_path).exists():
        return load_text_list(Path(paths.predict_genes_path))
    return list(fallback_genes)


@dataclass
class CompositionalLatentConfig:
    latent_dim: int = 0
    embedding_dim: int = 128
    hidden_dim: int = 256
    dropout: float = 0.1
    batch_size: int = 128
    epochs: int = 100
    lr: float = 1e-3
    learning_rate: Optional[float] = None
    min_learning_rate: float = 1e-5
    weight_decay: float = 1e-5
    scheduler_type: str = "none"
    warmup_epochs: int = 0
    max_epochs: int = 0
    patience: int = 10
    lr_decay_factor: float = 0.5
    latent_loss_weight: float = 1.0
    expression_mean_loss_weight: float = 1.0
    baseline_blend_weight: float = 0.75
    seed: int = 42
    n_generated_cells: int = 100
    valid_frac: float = 0.2
    min_train_gene_coverage: int = 1
    gene_panel: str = "predict"
    device: str = "auto"


@dataclass
class PreparedDataBundle:
    train_adata: Any
    valid_adata: Any
    train_perturbation_targets: Any
    valid_perturbation_targets: Any
    pair_token_vocab: list[str]
    pair_token_to_id: dict[str, int]
    nc_token_id: int
    control_latent_baselines: dict[int, np.ndarray]
    latent_std: np.ndarray
    model_gene_names: list[str]
    predict_gene_names: list[str]
    decoder_kind: str
    decode_numpy_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None
    decode_torch_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None
    program_reference: Optional[Any] = None
    valid_program_reference: Optional[Any] = None


class ContextualMarginalEffect(nn.Module):
    def __init__(
        self,
        *,
        embedding_dim: int,
        hidden_dim: int,
        latent_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, gene_embedding: torch.Tensor) -> torch.Tensor:
        return self.net(gene_embedding)


class MinimalCompositionalLatentModel(nn.Module):
    def __init__(
        self,
        *,
        n_tokens: int,
        latent_dim: int,
        embedding_dim: int,
        hidden_dim: int,
        dropout: float,
        nc_token_id: int,
        control_latent_baselines: dict[int, np.ndarray],
        baseline_blend_weight: float = 0.75,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.nc_token_id = int(nc_token_id)
        self.baseline_blend_weight = float(baseline_blend_weight)

        self.gene_embedding = nn.Embedding(n_tokens, embedding_dim)
        self.marginal = ContextualMarginalEffect(
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            dropout=dropout,
        )

        single_baseline = np.asarray(control_latent_baselines[1], dtype=np.float32)
        double_baseline = np.asarray(control_latent_baselines[2], dtype=np.float32)
        if single_baseline.shape != double_baseline.shape:
            raise ValueError(
                "Control latent baselines for guide_count 1 and 2 must share the same shape."
            )
        shared_baseline = 0.5 * (single_baseline + double_baseline)
        self.register_buffer(
            "single_control_latent_baseline", torch.from_numpy(single_baseline)
        )
        self.register_buffer(
            "double_control_latent_baseline", torch.from_numpy(double_baseline)
        )
        self.register_buffer(
            "shared_control_latent_baseline", torch.from_numpy(shared_baseline)
        )

    def forward(
        self,
        gene1_id: torch.Tensor,
        gene2_id: torch.Tensor,
        guide_count: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if not torch.all((guide_count == 1) | (guide_count == 2)):
            raise AssertionError(
                "guide_count is expected to be only 1 or 2 for supervised training."
            )
        separated_baseline = torch.where(
            guide_count.unsqueeze(-1) == 1,
            self.single_control_latent_baseline.unsqueeze(0),
            self.double_control_latent_baseline.unsqueeze(0),
        )
        shared_baseline = self.shared_control_latent_baseline.unsqueeze(0).expand(
            gene1_id.shape[0], -1
        )
        baseline = (
            self.baseline_blend_weight * shared_baseline
            + (1.0 - self.baseline_blend_weight) * separated_baseline
        )

        e1 = self.gene_embedding(gene1_id)
        e2 = self.gene_embedding(gene2_id)
        d1 = self.marginal(e1)
        d2 = self.marginal(e2)
        d1 = d1 * (gene1_id != self.nc_token_id).unsqueeze(-1)
        d2 = d2 * (gene2_id != self.nc_token_id).unsqueeze(-1)
        z_additive = baseline + d1 + d2
        return {
            "baseline": baseline,
            "d1": d1,
            "d2": d2,
            "z_additive": z_additive,
            "z_pred": z_additive,
        }


class PerturbationDataset(Dataset):
    def __init__(self, targets_df: Any, pair_token_to_id: dict[str, int]) -> None:
        self.targets_df = targets_df.reset_index(drop=True).copy()
        self.pair_token_to_id = pair_token_to_id

    def __len__(self) -> int:
        return int(len(self.targets_df))

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.targets_df.iloc[idx]
        return {
            "gene1_id": torch.tensor(
                self.pair_token_to_id[row["gene1"]], dtype=torch.long
            ),
            "gene2_id": torch.tensor(
                self.pair_token_to_id[row["gene2"]], dtype=torch.long
            ),
            "guide_count": torch.tensor(int(row["guide_count"]), dtype=torch.long),
            "target_latent_mean": torch.tensor(
                np.asarray(row["target_latent_mean"], dtype=np.float32)
            ),
            "target_expr_mean_std": torch.tensor(
                np.asarray(row["target_expr_mean_std"], dtype=np.float32)
            ),
            "n_cells": torch.tensor(int(row["n_cells"]), dtype=torch.long),
        }


def collate_batch(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    keys = batch[0].keys()
    return {key: torch.stack([item[key] for item in batch], dim=0) for key in keys}


def _aggregate_targets(
    adata: Any,
    *,
    gene_names: list[str],
    decoder_kind: str,
) -> Any:
    obs = adata.obs.copy()
    records = obs["gene"].map(parse_perturbation_string)
    obs["perturbation"] = [record.perturbation for record in records]
    obs["perturbation_type"] = [record.perturbation_type for record in records]
    obs["guide_count"] = [record.guide_count for record in records]
    obs["gene1"] = [record.gene1 for record in records]
    obs["gene2"] = [record.gene2 for record in records]

    X = to_numpy(adata[:, gene_names].X).astype(np.float32, copy=False)
    grouped_rows: list[dict[str, Any]] = []
    for perturbation, row_index in obs.groupby(
        "perturbation", sort=True
    ).groups.items():
        idx = obs.index.get_indexer(row_index)
        row_meta = obs.iloc[idx[0]]
        expr_mean = X[idx].mean(axis=0).astype(np.float32, copy=False)
        grouped_rows.append(
            {
                "perturbation": perturbation,
                "perturbation_type": row_meta["perturbation_type"],
                "gene1": row_meta["gene1"],
                "gene2": row_meta["gene2"],
                "guide_count": int(row_meta["guide_count"]),
                "n_cells": int(len(idx)),
                "target_latent_mean": expr_mean.copy(),
                "target_expr_mean_std": expr_mean.copy(),
                "decoder_kind": decoder_kind,
            }
        )
    return pd.DataFrame(grouped_rows)


def _build_program_reference(paths: Any) -> tuple[Optional[Any], Optional[Any]]:
    train_df = None
    valid_df = None
    if paths.program_proportion_path and Path(paths.program_proportion_path).exists():
        train_df = pd.read_csv(paths.program_proportion_path)
    if (
        paths.local_program_proportion_path
        and Path(paths.local_program_proportion_path).exists()
    ):
        valid_df = pd.read_csv(paths.local_program_proportion_path)
    return train_df, valid_df


def _estimate_latent_std(train_adata: Any, gene_names: list[str]) -> np.ndarray:
    X = to_numpy(train_adata[:, gene_names].X).astype(np.float32, copy=False)
    std = X.std(axis=0)
    std = np.where(std > 1e-6, std, 1e-6)
    return std.astype(np.float32)


def _build_token_vocab(
    train_targets: Any,
    valid_targets: Any,
    predict_perturbations: Iterable[str],
) -> tuple[list[str], dict[str, int], int]:
    tokens = {CONTROL_TOKEN}
    for df in (train_targets, valid_targets):
        tokens.update(token for token in df["gene1"].dropna().unique())
        tokens.update(token for token in df["gene2"].dropna().unique())
    for label in predict_perturbations:
        gene1, gene2 = canonical_pair_tokens(label)
        if gene1 is not None:
            tokens.add(gene1)
        if gene2 is not None:
            tokens.add(gene2)
    vocab = [CONTROL_TOKEN] + sorted(
        token for token in tokens if token != CONTROL_TOKEN
    )
    token_to_id = {token: index for index, token in enumerate(vocab)}
    return vocab, token_to_id, token_to_id[CONTROL_TOKEN]


def _control_baselines_from_targets(targets_df: Any) -> dict[int, np.ndarray]:
    baselines: dict[int, np.ndarray] = {}
    for guide_count in (1, 2):
        control_rows = targets_df[
            (targets_df["guide_count"] == guide_count)
            & (targets_df["gene1"] == CONTROL_TOKEN)
            & (targets_df["gene2"] == CONTROL_TOKEN)
        ]
        if control_rows.empty:
            raise ValueError(
                f"Missing control_latent_baselines for guide_count={guide_count}."
            )
        baselines[guide_count] = np.stack(
            control_rows["target_latent_mean"].to_list(), axis=0
        ).mean(axis=0)
    return baselines


def _filter_supported_supervised_targets(targets_df: Any, *, split_name: str) -> Any:
    supported_mask = targets_df["guide_count"].isin([1, 2])
    if supported_mask.all():
        return targets_df.reset_index(drop=True)
    dropped = targets_df.loc[
        ~supported_mask, ["perturbation", "perturbation_type", "guide_count"]
    ].copy()
    dropped_counts = dropped["perturbation_type"].value_counts().to_dict()
    print(
        f"Filtering {len(dropped)} unsupported {split_name} perturbation targets with guide_count > 2: "
        f"{dropped_counts}"
    )
    return targets_df.loc[supported_mask].reset_index(drop=True)


def build_fallback_bundle(
    config: CompositionalLatentConfig,
    size: str,
    *,
    project_root: str | Path | None = None,
    data_dir: str | Path | None = None,
) -> PreparedDataBundle:
    """Build the identity-space training bundle directly from the reduced dataset layout."""

    from perturbinggenes.utils.data.split import make_fair_train_valid_split

    paths = resolve_dataset_paths(
        project_root=project_root, size=size, data_dir=data_dir
    )
    adata = sc.read_h5ad(paths.challenge_h5ad_path)
    split = make_fair_train_valid_split(
        adata,
        valid_frac=config.valid_frac,
        seed=config.seed,
        keep_controls_in_train=True,
        min_train_gene_coverage=config.min_train_gene_coverage,
        verbose=True,
    )

    predict_gene_names = (
        load_text_list(Path(paths.predict_genes_path))
        if paths.predict_genes_path and Path(paths.predict_genes_path).exists()
        else list(adata.var_names)
    )
    if config.gene_panel == "predict":
        model_gene_names = [
            gene for gene in predict_gene_names if gene in adata.var_names
        ]
    elif (
        config.gene_panel == "signature"
        and paths.signature_genes_path
        and Path(paths.signature_genes_path).exists()
    ):
        signature_df = pd.read_csv(paths.signature_genes_path)
        signature_col = (
            "sig_gene"
            if "sig_gene" in signature_df.columns
            else signature_df.columns[0]
        )
        model_gene_names = [
            gene
            for gene in signature_df[signature_col].astype(str)
            if gene in adata.var_names
        ]
    else:
        model_gene_names = list(adata.var_names)

    train_targets = _aggregate_targets(
        split["train_adata"], gene_names=model_gene_names, decoder_kind="identity"
    )
    valid_targets = _aggregate_targets(
        split["valid_adata"], gene_names=model_gene_names, decoder_kind="identity"
    )
    train_targets = _filter_supported_supervised_targets(
        train_targets, split_name="training"
    )
    valid_targets = _filter_supported_supervised_targets(
        valid_targets, split_name="validation"
    )
    predict_perturbations = _resolve_predict_perturbations(
        paths, valid_targets["perturbation"]
    )

    pair_token_vocab, pair_token_to_id, nc_token_id = _build_token_vocab(
        train_targets=train_targets,
        valid_targets=valid_targets,
        predict_perturbations=predict_perturbations,
    )
    control_latent_baselines = _control_baselines_from_targets(train_targets)
    latent_std = _estimate_latent_std(split["train_adata"], model_gene_names)
    program_reference, valid_program_reference = _build_program_reference(paths)

    return PreparedDataBundle(
        train_adata=split["train_adata"],
        valid_adata=split["valid_adata"],
        train_perturbation_targets=train_targets,
        valid_perturbation_targets=valid_targets,
        pair_token_vocab=pair_token_vocab,
        pair_token_to_id=pair_token_to_id,
        nc_token_id=nc_token_id,
        control_latent_baselines=control_latent_baselines,
        latent_std=latent_std,
        model_gene_names=model_gene_names,
        predict_gene_names=predict_gene_names,
        decoder_kind="identity",
        program_reference=program_reference,
        valid_program_reference=valid_program_reference,
    )


def load_bundle_from_adapter(
    *,
    adapter_module: Optional[str],
    adapter_function: str,
    config: CompositionalLatentConfig,
    size: str,
    project_root: str | Path | None = None,
    data_dir: str | Path | None = None,
) -> PreparedDataBundle:
    """Load a prepared bundle from a latent adapter, or fall back to identity space."""

    if not adapter_module:
        return build_fallback_bundle(
            config=config,
            size=size,
            project_root=project_root,
            data_dir=data_dir,
        )
    module = importlib.import_module(adapter_module)
    builder = getattr(module, adapter_function)
    try:
        bundle = builder(
            config=config,
            size=size,
            project_root=project_root,
            data_dir=data_dir,
        )
    except TypeError:
        bundle = builder(config=config, size=size)
    if not isinstance(bundle, PreparedDataBundle):
        raise TypeError(
            f"{adapter_module}.{adapter_function} must return PreparedDataBundle."
        )
    return bundle


def decode_numpy(bundle: PreparedDataBundle, latent_array: np.ndarray) -> np.ndarray:
    """Decode latent predictions into expression space for NumPy-based callers."""

    if bundle.decode_numpy_fn is not None:
        return bundle.decode_numpy_fn(latent_array)
    if bundle.decoder_kind == "identity":
        return latent_array
    raise NotImplementedError("Non-identity decoding requires bundle.decode_numpy_fn.")


def decode_torch(
    bundle: PreparedDataBundle, latent_tensor: torch.Tensor
) -> torch.Tensor:
    """Decode latent predictions into expression space for torch-based callers."""

    if bundle.decode_torch_fn is not None:
        return bundle.decode_torch_fn(latent_tensor)
    if bundle.decoder_kind == "identity":
        return latent_tensor
    raise NotImplementedError("Non-identity decoding requires bundle.decode_torch_fn.")


def _move_batch_to_device(
    batch: dict[str, torch.Tensor], device: torch.device
) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


def _compute_losses(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    *,
    bundle: PreparedDataBundle,
    latent_loss_weight: float,
    expression_mean_loss_weight: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    latent_loss = torch.mean((outputs["z_pred"] - batch["target_latent_mean"]) ** 2)
    decoded_pred = decode_torch(bundle, outputs["z_pred"])
    expression_mean_loss = torch.mean(
        (decoded_pred - batch["target_expr_mean_std"]) ** 2
    )
    total_loss = (
        latent_loss_weight * latent_loss
        + expression_mean_loss_weight * expression_mean_loss
    )
    return total_loss, {
        "latent_loss": float(latent_loss.detach().cpu().item()),
        "expression_mean_loss": float(expression_mean_loss.detach().cpu().item()),
        "total_loss": float(total_loss.detach().cpu().item()),
    }


def _predict_targets_dataframe(
    model: MinimalCompositionalLatentModel,
    targets_df: Any,
    *,
    bundle: PreparedDataBundle,
    device: torch.device,
) -> Any:
    rows: list[dict[str, Any]] = []
    model.eval()
    with torch.no_grad():
        for row in targets_df.itertuples(index=False):
            gene1_id = torch.tensor(
                [bundle.pair_token_to_id[row.gene1]], dtype=torch.long, device=device
            )
            gene2_id = torch.tensor(
                [bundle.pair_token_to_id[row.gene2]], dtype=torch.long, device=device
            )
            guide_count = torch.tensor(
                [int(row.guide_count)], dtype=torch.long, device=device
            )
            outputs = model(
                gene1_id=gene1_id, gene2_id=gene2_id, guide_count=guide_count
            )
            z_pred = outputs["z_pred"][0].detach().cpu().numpy()
            decoded = decode_numpy(bundle, z_pred[None, :])[0]
            target_latent = np.asarray(row.target_latent_mean, dtype=np.float32)
            target_expr = np.asarray(row.target_expr_mean_std, dtype=np.float32)
            rows.append(
                {
                    "perturbation": row.perturbation,
                    "perturbation_type": row.perturbation_type,
                    "gene1": row.gene1,
                    "gene2": row.gene2,
                    "guide_count": int(row.guide_count),
                    "n_cells": int(row.n_cells),
                    "z_pred": z_pred,
                    "decoded_pred": decoded,
                    "target_latent_mean": target_latent,
                    "target_expr_mean_std": target_expr,
                    "latent_mse": float(np.mean((z_pred - target_latent) ** 2)),
                    "expression_mse": float(np.mean((decoded - target_expr) ** 2)),
                }
            )
    return pd.DataFrame(rows)


def _assert_model_invariants(
    model: MinimalCompositionalLatentModel,
    *,
    bundle: PreparedDataBundle,
    device: torch.device,
) -> None:
    gene_candidates = [
        token for token in bundle.pair_token_vocab if token != CONTROL_TOKEN
    ]
    if not gene_candidates:
        return
    gene_a = gene_candidates[0]
    gene_b = gene_candidates[min(1, len(gene_candidates) - 1)]

    def run(g1: str, g2: str, guide_count: int) -> dict[str, np.ndarray]:
        with torch.no_grad():
            outputs = model(
                gene1_id=torch.tensor(
                    [bundle.pair_token_to_id[g1]], dtype=torch.long, device=device
                ),
                gene2_id=torch.tensor(
                    [bundle.pair_token_to_id[g2]], dtype=torch.long, device=device
                ),
                guide_count=torch.tensor(
                    [guide_count], dtype=torch.long, device=device
                ),
            )
        return {
            key: value[0].detach().cpu().numpy()
            if value.ndim > 0
            else np.asarray(value.detach().cpu().item())
            for key, value in outputs.items()
        }

    ab = run(gene_a, gene_b, 2)
    ba = run(gene_b, gene_a, 2)
    if not np.allclose(ab["z_pred"], ba["z_pred"], atol=1e-6):
        raise AssertionError(
            "GeneA+GeneB and GeneB+GeneA must produce identical predictions."
        )

    anc = run(gene_a, CONTROL_TOKEN, 2)
    if not np.allclose(anc["d2"], 0.0, atol=1e-6):
        raise AssertionError("d2 must be zero when gene2 == NC.")


def _stable_seed_from_label(base_seed: int, label: str) -> int:
    digest = hashlib.md5(label.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) + int(base_seed)


def _baseline_expression(bundle: PreparedDataBundle, guide_count: int) -> np.ndarray:
    return decode_numpy(bundle, bundle.control_latent_baselines[guide_count][None, :])[
        0
    ]


def train_single_variant(
    *,
    model_name: str,
    bundle: PreparedDataBundle,
    config: CompositionalLatentConfig,
    output_dir: Path,
    init_checkpoint_path: Optional[Path] = None,
) -> tuple[MinimalCompositionalLatentModel, Any, dict[str, Any]]:
    """Train the reduced additive mean model for one latent representation."""

    latent_dim = int(config.latent_dim)
    if latent_dim <= 0:
        sample_target = bundle.train_perturbation_targets.iloc[0]["target_latent_mean"]
        latent_dim = int(np.asarray(sample_target, dtype=np.float32).shape[0])
    device = resolve_device(config.device)
    model = MinimalCompositionalLatentModel(
        n_tokens=len(bundle.pair_token_vocab),
        latent_dim=latent_dim,
        embedding_dim=config.embedding_dim,
        hidden_dim=config.hidden_dim,
        dropout=config.dropout,
        nc_token_id=bundle.nc_token_id,
        control_latent_baselines=bundle.control_latent_baselines,
        baseline_blend_weight=config.baseline_blend_weight,
    ).to(device)

    if init_checkpoint_path is not None:
        checkpoint = torch.load(
            init_checkpoint_path, map_location=device, weights_only=False
        )
        model.load_state_dict(checkpoint["model_state_dict"], strict=False)

    train_epochs = int(config.max_epochs or config.epochs)
    learning_rate = float(
        config.learning_rate if config.learning_rate is not None else config.lr
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=config.weight_decay,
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
    train_dataset = PerturbationDataset(
        bundle.train_perturbation_targets, bundle.pair_token_to_id
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_batch,
    )

    best_state: Optional[dict[str, Any]] = None
    best_valid = math.inf
    history_rows: list[dict[str, Any]] = []
    for epoch in range(train_epochs):
        model.train()
        train_loss_total = 0.0
        train_batches = 0
        for batch in train_loader:
            batch = _move_batch_to_device(batch, device)
            outputs = model(
                gene1_id=batch["gene1_id"],
                gene2_id=batch["gene2_id"],
                guide_count=batch["guide_count"],
            )
            loss, _ = _compute_losses(
                outputs,
                batch,
                bundle=bundle,
                latent_loss_weight=config.latent_loss_weight,
                expression_mean_loss_weight=config.expression_mean_loss_weight,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_loss_total += float(loss.detach().cpu().item())
            train_batches += 1

        predictions_df = _predict_targets_dataframe(
            model, bundle.valid_perturbation_targets, bundle=bundle, device=device
        )
        valid_score = float(predictions_df["latent_mse"].mean())
        step_scheduler(
            scheduler,
            scheduler_type=config.scheduler_type,
            valid_metric=valid_score,
        )
        history_rows.append(
            {
                "epoch": epoch + 1,
                "train_loss": train_loss_total / max(train_batches, 1),
                "valid_latent_mse": valid_score,
                "learning_rate": current_learning_rate(optimizer),
            }
        )
        if valid_score < best_valid:
            best_valid = valid_score
            best_state = {
                "model_state_dict": model.state_dict(),
                "epoch": epoch + 1,
                "valid_latent_mse": best_valid,
            }

    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint.")
    model.load_state_dict(best_state["model_state_dict"])
    _assert_model_invariants(model, bundle=bundle, device=device)

    predictions_df = _predict_targets_dataframe(
        model, bundle.valid_perturbation_targets, bundle=bundle, device=device
    )
    summary = {
        "model_name": model_name,
        "best_epoch": int(best_state["epoch"]),
        "best_valid_latent_mse": float(best_valid),
        "valid_expression_mse": float(predictions_df["expression_mse"].mean()),
    }

    variant_dir = output_dir / model_name
    variant_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": asdict(config),
            "model_name": model_name,
            "pair_token_vocab": bundle.pair_token_vocab,
            "pair_token_to_id": bundle.pair_token_to_id,
            "nc_token_id": bundle.nc_token_id,
            "control_latent_baselines": bundle.control_latent_baselines,
            "latent_std": bundle.latent_std,
            "model_gene_names": bundle.model_gene_names,
            "predict_gene_names": bundle.predict_gene_names,
            "decoder_kind": bundle.decoder_kind,
            "model_hparams": {
                "latent_dim": latent_dim,
                "embedding_dim": config.embedding_dim,
                "hidden_dim": config.hidden_dim,
                "dropout": config.dropout,
                "baseline_blend_weight": config.baseline_blend_weight,
            },
            "best_valid_latent_mse": best_valid,
        },
        variant_dir / "compositional_latent_model.pt",
    )
    with (variant_dir / "compositional_latent_config.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(asdict(config), handle, indent=2)
    pd.DataFrame(history_rows).to_csv(
        variant_dir / "compositional_latent_training_history.csv", index=False
    )
    predictions_df.to_csv(
        variant_dir / "compositional_latent_validation_by_perturbation.csv", index=False
    )
    return model, predictions_df, summary


def _load_checkpoint_for_inference(
    *,
    checkpoint_path: Path,
    config: CompositionalLatentConfig,
) -> tuple[MinimalCompositionalLatentModel, dict[str, Any]]:
    device = resolve_device(config.device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_hparams = checkpoint["model_hparams"]
    model = MinimalCompositionalLatentModel(
        n_tokens=len(checkpoint["pair_token_vocab"]),
        latent_dim=int(model_hparams["latent_dim"]),
        embedding_dim=int(model_hparams["embedding_dim"]),
        hidden_dim=int(model_hparams["hidden_dim"]),
        dropout=float(model_hparams["dropout"]),
        nc_token_id=int(checkpoint["nc_token_id"]),
        control_latent_baselines=checkpoint["control_latent_baselines"],
        baseline_blend_weight=float(model_hparams.get("baseline_blend_weight", 0.75)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


__all__ = [
    "CompositionalLatentConfig",
    "DEFAULT_OUTPUT_DIR",
    "DEVICE_CHOICES",
    "MinimalCompositionalLatentModel",
    "PROGRAM_COLUMNS",
    "PreparedDataBundle",
    "_aggregate_targets",
    "_baseline_expression",
    "_control_baselines_from_targets",
    "_filter_supported_supervised_targets",
    "_load_checkpoint_for_inference",
    "_predict_targets_dataframe",
    "_resolve_predict_genes",
    "_resolve_predict_perturbations",
    "_stable_seed_from_label",
    "build_fallback_bundle",
    "decode_numpy",
    "decode_torch",
    "load_bundle_from_adapter",
    "train_single_variant",
]
