from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler
from umap import UMAP

import perturbinggenes.models.residual_transport as rt
from perturbinggenes.poster_evaluation import stable_seed
from perturbinggenes.poster_sampler_baselines import decode_latents_in_batches
from perturbinggenes.utils import to_numpy
from perturbinggenes.utils.data.perturbations import parse_perturbation_string


PANEL_A_CLASSES = ["single guide", "monogenic double guide", "heterotypic double guide"]
STATE_LABELS = {
    0: "pre_adipo",
    1: "adipo_non_lipo",
    2: "adipo_lipo",
    3: "other",
}


def _subsample_indices(
    total: int, max_rows: int, seed: int, required: Optional[np.ndarray] = None
) -> np.ndarray:
    required = np.asarray(required if required is not None else [], dtype=np.int64)
    if total <= max_rows:
        return np.arange(total, dtype=np.int64)
    pool = np.setdiff1d(np.arange(total, dtype=np.int64), required, assume_unique=False)
    remaining = max(max_rows - required.size, 0)
    rng = np.random.default_rng(int(seed))
    chosen = (
        rng.choice(pool, size=remaining, replace=False)
        if remaining > 0
        else np.zeros(0, dtype=np.int64)
    )
    return np.sort(np.concatenate([required, np.asarray(chosen, dtype=np.int64)]))


def _stack_reference_expression(
    context: Any,
    eval_gene_indices: np.ndarray,
    *,
    max_reference_cells: int,
    selected_valid_perturbations: list[str],
    seed: int,
) -> tuple[np.ndarray, pd.DataFrame]:
    train_obs = context.bundle.train_adata.obs.copy()
    valid_obs = context.bundle.valid_adata.obs.copy()
    valid_obs["perturbation"] = (
        valid_obs["gene"]
        .astype(str)
        .map(lambda label: parse_perturbation_string(label).perturbation)
    )
    train_obs["dataset_split"] = "train_real"
    valid_obs["dataset_split"] = "valid_real"
    train_obs["perturbation"] = (
        train_obs["gene"]
        .astype(str)
        .map(lambda label: parse_perturbation_string(label).perturbation)
    )
    selected_required: list[int] = []
    for perturbation in selected_valid_perturbations:
        local_idx = np.flatnonzero(
            valid_obs["perturbation"].eq(perturbation).to_numpy()
        )
        if local_idx.size == 0:
            continue
        take = min(local_idx.size, 100)
        rng = np.random.default_rng(stable_seed(seed, f"selected_expr::{perturbation}"))
        chosen = (
            rng.choice(local_idx, size=take, replace=False)
            if local_idx.size > take
            else local_idx
        )
        selected_required.extend(map(int, np.asarray(chosen, dtype=np.int64)))
    valid_required = np.unique(np.asarray(selected_required, dtype=np.int64))
    per_split = max(int(max_reference_cells // 2), valid_required.size)
    train_idx = _subsample_indices(
        context.bundle.train_adata.n_obs, per_split, seed + 11
    )
    valid_idx = _subsample_indices(
        context.bundle.valid_adata.n_obs, per_split, seed + 17, required=valid_required
    )
    train_expr = to_numpy(
        context.bundle.train_adata[train_idx, context.bundle.model_gene_names].X
    ).astype(np.float32, copy=False)[:, eval_gene_indices]
    valid_expr = to_numpy(
        context.bundle.valid_adata[valid_idx, context.bundle.model_gene_names].X
    ).astype(np.float32, copy=False)[:, eval_gene_indices]
    meta = pd.concat(
        [train_obs.iloc[train_idx].copy(), valid_obs.iloc[valid_idx].copy()],
        axis=0,
        ignore_index=True,
    )
    meta["state_label"] = np.asarray(
        [
            STATE_LABELS[int(idx)]
            for idx in rt.ProgramStateHelper.infer_cell_states(meta)
        ],
        dtype=object,
    )
    return np.vstack([train_expr, valid_expr]).astype(np.float32, copy=False), meta


def _stack_reference_latents(
    context: Any,
    *,
    max_reference_cells: int,
    selected_valid_perturbations: list[str],
    seed: int,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    train_obs = context.bundle.train_adata.obs.copy()
    valid_obs = context.bundle.valid_adata.obs.copy()
    train_obs["perturbation"] = (
        train_obs["gene"]
        .astype(str)
        .map(lambda label: parse_perturbation_string(label).perturbation)
    )
    valid_obs["perturbation"] = (
        valid_obs["gene"]
        .astype(str)
        .map(lambda label: parse_perturbation_string(label).perturbation)
    )
    train_obs["dataset_split"] = "train_real"
    valid_obs["dataset_split"] = "valid_real"
    selected_required: list[int] = []
    for perturbation in selected_valid_perturbations:
        local_idx = np.flatnonzero(
            valid_obs["perturbation"].eq(perturbation).to_numpy()
        )
        if local_idx.size == 0:
            continue
        take = min(local_idx.size, 100)
        rng = np.random.default_rng(
            stable_seed(seed, f"selected_latent::{perturbation}")
        )
        chosen = (
            rng.choice(local_idx, size=take, replace=False)
            if local_idx.size > take
            else local_idx
        )
        selected_required.extend(map(int, np.asarray(chosen, dtype=np.int64)))
    valid_required = np.unique(np.asarray(selected_required, dtype=np.int64))
    per_split = max(int(max_reference_cells // 2), valid_required.size)
    train_idx = _subsample_indices(
        context.bundle.train_adata.n_obs, per_split, seed + 29
    )
    valid_idx = _subsample_indices(
        context.bundle.valid_adata.n_obs, per_split, seed + 31, required=valid_required
    )
    from perturbinggenes.models import encode_hvae_parts

    train_parts = encode_hvae_parts(
        context.adapter, context.bundle.train_adata[train_idx]
    )
    valid_parts = encode_hvae_parts(
        context.adapter, context.bundle.valid_adata[valid_idx]
    )
    meta = pd.concat(
        [train_obs.iloc[train_idx].copy(), valid_obs.iloc[valid_idx].copy()],
        axis=0,
        ignore_index=True,
    )
    meta["state_label"] = np.asarray(
        [
            STATE_LABELS[int(idx)]
            for idx in rt.ProgramStateHelper.infer_cell_states(meta)
        ],
        dtype=object,
    )
    return (
        np.vstack([train_parts["top"], valid_parts["top"]]).astype(
            np.float32, copy=False
        ),
        np.vstack([train_parts["full"], valid_parts["full"]]).astype(
            np.float32, copy=False
        ),
        meta,
    )


def _fit_umap_reference(
    features: np.ndarray,
    *,
    n_pca: int,
    n_neighbors: int,
    min_dist: float,
    seed: int,
) -> tuple[StandardScaler, Optional[PCA], UMAP, np.ndarray, np.ndarray]:
    scaler = StandardScaler(with_mean=True, with_std=True)
    scaled = scaler.fit_transform(np.asarray(features, dtype=np.float32))
    pca_model: Optional[PCA] = None
    work = scaled
    n_comp = min(int(n_pca), work.shape[1], max(work.shape[0] - 1, 1))
    if n_comp >= 2 and work.shape[1] > n_comp:
        pca_model = PCA(n_components=n_comp, random_state=int(seed))
        work = pca_model.fit_transform(work)
    reducer = UMAP(
        n_components=2,
        n_neighbors=int(n_neighbors),
        min_dist=float(min_dist),
        metric="precomputed",
        random_state=None,
        transform_seed=int(seed),
        low_memory=True,
        n_jobs=-1,
    )
    reference_work = np.asarray(work, dtype=np.float32)
    dmat = pairwise_distances(reference_work, metric="euclidean").astype(
        np.float32, copy=False
    )
    embedding = reducer.fit_transform(dmat)
    return (
        scaler,
        pca_model,
        reducer,
        np.asarray(embedding, dtype=np.float32),
        reference_work,
    )


def _transform_with_umap(
    features: np.ndarray,
    scaler: StandardScaler,
    pca_model: Optional[PCA],
    reducer: UMAP,
    reference_work: np.ndarray,
) -> np.ndarray:
    scaled = scaler.transform(np.asarray(features, dtype=np.float32))
    work = pca_model.transform(scaled) if pca_model is not None else scaled
    dmat = pairwise_distances(
        np.asarray(work, dtype=np.float32), reference_work, metric="euclidean"
    ).astype(np.float32, copy=False)
    return np.asarray(reducer.transform(dmat), dtype=np.float32)


def _valid_actual_expression(
    context: Any, perturbation: str, eval_gene_indices: np.ndarray
) -> tuple[np.ndarray, pd.DataFrame]:
    valid_obs = context.bundle.valid_adata.obs.copy()
    valid_obs["perturbation"] = (
        valid_obs["gene"]
        .astype(str)
        .map(lambda label: parse_perturbation_string(label).perturbation)
    )
    mask = valid_obs["perturbation"].eq(perturbation).to_numpy()
    expr_source = context.bundle.valid_adata[mask, context.bundle.model_gene_names].X
    expr_array = (
        expr_source.toarray()
        if sparse.issparse(expr_source)
        else np.asarray(expr_source)
    )
    expr = np.asarray(expr_array, dtype=np.float32)[:, eval_gene_indices]
    meta = valid_obs.loc[mask].copy()
    meta["state_label"] = np.asarray(
        [
            STATE_LABELS[int(idx)]
            for idx in rt.ProgramStateHelper.infer_cell_states(meta)
        ],
        dtype=object,
    )
    return expr, meta


def build_panel_artifacts(
    *,
    output_dir: Any,
    seed: int,
    n_generated_cells: int,
    max_reference_cells: int,
    n_pca: int,
    umap_neighbors: int,
    umap_min_dist: float,
    panel_a_top_k_per_class: int,
    comparison_df: pd.DataFrame,
    hvae_context: Any,
    hvae_mean_model: Any,
    hierarchical_sampler: Any,
) -> dict[str, list[str]]:
    panel_groups: dict[str, list[str]] = {}
    new_sub = comparison_df[
        (
            comparison_df["experiment_id"]
            == "new_hvae_hierarchical_state_residual_sampler"
        )
        & (comparison_df["seed"] == int(seed))
    ].copy()
    for perturbation_type in PANEL_A_CLASSES:
        group = new_sub[new_sub["perturbation_type"] == perturbation_type].sort_values(
            ["mmd_sampled", "expression_mse", "mean_pearson_delta"],
            ascending=[True, True, False],
        )
        panel_groups[perturbation_type] = (
            group["perturbation"]
            .astype(str)
            .head(int(panel_a_top_k_per_class))
            .tolist()
        )

    eval_gene_indices = np.arange(
        min(len(hvae_context.bundle.model_gene_names), 500), dtype=np.int64
    )
    selected_panel_perturbations = list(
        dict.fromkeys([p for vals in panel_groups.values() for p in vals])
    )
    expr_reference, _ = _stack_reference_expression(
        hvae_context,
        eval_gene_indices,
        max_reference_cells=max_reference_cells,
        selected_valid_perturbations=selected_panel_perturbations,
        seed=seed,
    )
    expr_scaler, expr_pca, expr_umap, expr_embed_ref, expr_reference_work = (
        _fit_umap_reference(
            expr_reference,
            n_pca=n_pca,
            n_neighbors=umap_neighbors,
            min_dist=umap_min_dist,
            seed=seed + 41,
        )
    )
    latent_ref_top, latent_ref_full, latent_meta = _stack_reference_latents(
        hvae_context,
        max_reference_cells=max_reference_cells,
        selected_valid_perturbations=selected_panel_perturbations,
        seed=seed,
    )

    panel_a_rows: list[dict[str, Any]] = []
    for perturbation_type, perturbations in panel_groups.items():
        for row_idx in range(expr_embed_ref.shape[0]):
            panel_a_rows.append(
                {
                    "panel_group": perturbation_type,
                    "perturbation": "",
                    "source": "background",
                    "x": float(expr_embed_ref[row_idx, 0]),
                    "y": float(expr_embed_ref[row_idx, 1]),
                    "state_label": "background",
                }
            )
        for perturbation in perturbations:
            actual_expr, actual_meta = _valid_actual_expression(
                hvae_context, perturbation, eval_gene_indices
            )
            record = parse_perturbation_string(perturbation)
            metadata = {
                "perturbation": perturbation,
                "gene1": record.gene1,
                "gene2": record.gene2,
                "guide_count": int(record.guide_count),
                "perturbation_type": str(record.perturbation_type),
            }
            device = hvae_mean_model.gene_embedding.weight.device
            gene1_id = torch.tensor(
                [hvae_context.bundle.pair_token_to_id[record.gene1]],
                dtype=torch.long,
                device=device,
            )
            gene2_id = torch.tensor(
                [hvae_context.bundle.pair_token_to_id[record.gene2]],
                dtype=torch.long,
                device=device,
            )
            guide_count = torch.tensor(
                [int(record.guide_count)], dtype=torch.long, device=device
            )
            with torch.no_grad():
                z_pred = (
                    hvae_mean_model(
                        gene1_id=gene1_id, gene2_id=gene2_id, guide_count=guide_count
                    )["z_pred"][0]
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float32, copy=False)
                )
            generated_latents = hierarchical_sampler.sample(
                perturbation,
                z_pred,
                n_generated_cells,
                np.random.default_rng(stable_seed(seed, f"panel_a::{perturbation}")),
                metadata=metadata,
            )
            generated_expr = decode_latents_in_batches(
                hvae_context.adapter, generated_latents, batch_size=256
            )
            actual_embed = _transform_with_umap(
                actual_expr, expr_scaler, expr_pca, expr_umap, expr_reference_work
            )
            generated_embed = _transform_with_umap(
                generated_expr[:, eval_gene_indices],
                expr_scaler,
                expr_pca,
                expr_umap,
                expr_reference_work,
            )
            for source_name, embed, meta in [
                ("real_valid", actual_embed, actual_meta),
                (
                    "generated_new",
                    generated_embed,
                    pd.DataFrame(
                        {"state_label": ["generated"] * generated_embed.shape[0]}
                    ),
                ),
            ]:
                for row_idx in range(embed.shape[0]):
                    panel_a_rows.append(
                        {
                            "panel_group": perturbation_type,
                            "perturbation": perturbation,
                            "source": source_name,
                            "x": float(embed[row_idx, 0]),
                            "y": float(embed[row_idx, 1]),
                            "state_label": str(meta.iloc[row_idx]["state_label"]),
                        }
                    )
    pd.DataFrame(panel_a_rows).to_csv(
        output_dir / "panel_A_coordinates.csv", index=False
    )

    _, _, _, top_embed, _ = _fit_umap_reference(
        latent_ref_top,
        n_pca=n_pca,
        n_neighbors=umap_neighbors,
        min_dist=0.25,
        seed=seed + 101,
    )
    _, _, _, full_embed, _ = _fit_umap_reference(
        latent_ref_full,
        n_pca=n_pca,
        n_neighbors=umap_neighbors,
        min_dist=0.25,
        seed=seed + 103,
    )
    panel_b_rows: list[dict[str, Any]] = []
    for mode_name, embed in [("Top latent", top_embed), ("Full latent", full_embed)]:
        for row_idx in range(embed.shape[0]):
            panel_b_rows.append(
                {
                    "embedding": mode_name,
                    "x": float(embed[row_idx, 0]),
                    "y": float(embed[row_idx, 1]),
                    "state_label": str(latent_meta.iloc[row_idx]["state_label"]),
                    "source": str(latent_meta.iloc[row_idx]["dataset_split"]),
                    "perturbation": str(latent_meta.iloc[row_idx]["perturbation"]),
                }
            )
    pd.DataFrame(panel_b_rows).to_csv(
        output_dir / "panel_B_coordinates.csv", index=False
    )

    return panel_groups
