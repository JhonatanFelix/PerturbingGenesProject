from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy import sparse

import perturbinggenes.models.residual_transport as rt
from perturbinggenes.models import compositional_latent as cl
from perturbinggenes.poster_sampler_baselines import decode_latents_in_batches
from perturbinggenes.utils import (
    mean_squared_error,
    pearson_delta,
    rbf_mmd,
    sum_l1_error,
    to_numpy,
)
from perturbinggenes.utils.data.perturbations import parse_perturbation_string


PROGRAM_OUTPUT_COLUMNS = ["pre_adipo", "adipo", "lipo", "other", "lipo_adipo"]


def stable_seed(base_seed: int, label: str) -> int:
    return int(cl._stable_seed_from_label(base_seed, label))


def actual_state_table(valid_adata: Any) -> pd.DataFrame:
    return rt.ProgramStateHelper.perturbation_state_proportions(
        valid_adata.obs.copy(), perturbation_col="gene"
    ).set_index("perturbation")


def select_eval_gene_indices(context: Any, max_genes: int = 500) -> np.ndarray:
    """Match the old poster evaluation gene subset selection for MMD-style metrics."""

    matrix = context.bundle.train_adata[:, context.bundle.model_gene_names].X
    if sparse.issparse(matrix):
        variance = np.asarray(
            matrix.power(2).mean(axis=0) - np.square(matrix.mean(axis=0)),
            dtype=np.float32,
        ).reshape(-1)
    else:
        variance = np.asarray(matrix, dtype=np.float32).var(axis=0).astype(
            np.float32, copy=False
        )
    if variance.shape[0] <= int(max_genes):
        return np.arange(variance.shape[0], dtype=np.int64)
    return np.argsort(-variance)[: int(max_genes)].astype(np.int64)


def evaluate_sampler(
    *,
    experiment_id: str,
    seed: int,
    context: Any,
    mean_model: cl.MinimalCompositionalLatentModel,
    sampler: Any,
    n_generated_cells: int,
) -> pd.DataFrame:
    valid_obs = context.bundle.valid_adata.obs.copy()
    valid_obs["perturbation"] = (
        valid_obs["gene"]
        .astype(str)
        .map(lambda label: parse_perturbation_string(label).perturbation)
    )
    valid_expr_source = context.bundle.valid_adata[:, context.bundle.model_gene_names].X
    actual_state_df = actual_state_table(context.bundle.valid_adata)
    eval_gene_indices = select_eval_gene_indices(
        context, max_genes=min(len(context.bundle.model_gene_names), 500)
    )
    rows: list[dict[str, Any]] = []

    mean_model.eval()
    with torch.no_grad():
        for row in context.bundle.valid_perturbation_targets.itertuples(index=False):
            perturbation = str(row.perturbation)
            record = parse_perturbation_string(perturbation)
            metadata = {
                "perturbation": perturbation,
                "gene1": record.gene1,
                "gene2": record.gene2,
                "guide_count": int(record.guide_count),
                "perturbation_type": str(record.perturbation_type),
            }
            device = mean_model.gene_embedding.weight.device
            gene1_id = torch.tensor(
                [context.bundle.pair_token_to_id[metadata["gene1"]]],
                dtype=torch.long,
                device=device,
            )
            gene2_id = torch.tensor(
                [context.bundle.pair_token_to_id[metadata["gene2"]]],
                dtype=torch.long,
                device=device,
            )
            guide_count = torch.tensor(
                [int(metadata["guide_count"])], dtype=torch.long, device=device
            )
            outputs = mean_model(
                gene1_id=gene1_id, gene2_id=gene2_id, guide_count=guide_count
            )
            z_pred = (
                outputs["z_pred"][0]
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32, copy=False)
            )
            rng = np.random.default_rng(
                stable_seed(seed, f"{experiment_id}::{perturbation}")
            )
            sampled_latents = np.asarray(
                sampler.sample(
                    perturbation, z_pred, n_generated_cells, rng, metadata=metadata
                ),
                dtype=np.float32,
            )
            sampled_expr = decode_latents_in_batches(
                context.adapter, sampled_latents, batch_size=256
            )
            actual_mask = np.asarray(valid_obs["perturbation"] == perturbation)
            actual_expr = to_numpy(valid_expr_source[actual_mask]).astype(
                np.float32, copy=False
            )
            baseline_expr = cl._baseline_expression(
                context.bundle, int(record.guide_count)
            )
            sampled_mean_expr = sampled_expr.mean(axis=0, dtype=np.float32)
            expr_subset_true = np.asarray(
                actual_expr[:, eval_gene_indices], dtype=np.float32
            )
            expr_subset_pred = np.asarray(
                sampled_expr[:, eval_gene_indices], dtype=np.float32
            )
            state_probs = np.asarray(
                sampler.predict_state_probs(perturbation, metadata=metadata),
                dtype=np.float32,
            )
            state_probs /= max(float(state_probs.sum()), 1e-8)
            official_pred = rt.ProgramStateHelper.official_from_state_probs(
                state_probs
            )[0]
            actual_state_row = actual_state_df.loc[perturbation]
            actual_official = np.asarray(
                [actual_state_row[c] for c in PROGRAM_OUTPUT_COLUMNS], dtype=np.float32
            )
            rows.append(
                {
                    "experiment_id": experiment_id,
                    "seed": int(seed),
                    "perturbation": perturbation,
                    "perturbation_type": str(record.perturbation_type),
                    "guide_count": int(record.guide_count),
                    "expression_mse": mean_squared_error(
                        np.asarray(row.target_expr_mean_std, dtype=np.float32),
                        sampled_mean_expr,
                    ),
                    "mean_pearson_delta": pearson_delta(
                        target_expr=np.asarray(
                            row.target_expr_mean_std, dtype=np.float32
                        ),
                        pred_expr=sampled_mean_expr,
                        baseline_expr=baseline_expr,
                    ),
                    "mmd_sampled": rbf_mmd(
                        expr_subset_true,
                        expr_subset_pred,
                        bandwidths=(212.25, 424.5, 849.0, 1698.0, 3396.0),
                    ),
                    "program_l1": sum_l1_error(actual_official, official_pred),
                    "n_true_cells": int(actual_expr.shape[0]),
                    "n_generated_cells": int(sampled_expr.shape[0]),
                }
            )
    return pd.DataFrame(rows)
