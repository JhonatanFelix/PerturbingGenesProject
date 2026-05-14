from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
from scipy import sparse

from perturbinggenes.models import compositional_latent as cl
from perturbinggenes.models.residual_transport import (
    ConditionalFeatureBuilder,
    ProgramStateHelper,
    ResidualBasis,
)
from perturbinggenes.utils import resolve_device, to_numpy
from perturbinggenes.utils.data.constants import CONTROL_TOKEN
from perturbinggenes.utils.data.metadata import build_cell_metadata


IDENTITY_MEAN_MODEL_NAME = "additive_context_agnostic_baseline_blend_0p75"


class IdentityLatentAdapter:
    def __init__(self, gene_names: list[str]) -> None:
        self.gene_names = list(gene_names)
        self.model_name = "identity"

    def encode_adata(self, adata: Any) -> np.ndarray:
        matrix = adata[:, self.gene_names].X
        batches: list[np.ndarray] = []
        for start in range(0, matrix.shape[0], 256):
            block = matrix[start : start + 256]
            batches.append(to_numpy(block).astype(np.float32, copy=False))
        if not batches:
            return np.zeros((0, len(self.gene_names)), dtype=np.float32)
        return np.concatenate(batches, axis=0)

    def decode_latents(self, z: np.ndarray) -> np.ndarray:
        return np.asarray(z, dtype=np.float32)

    def decode_torch(self, z: torch.Tensor) -> torch.Tensor:
        return z


@dataclass
class LatentVariantContext:
    latent_name: str
    bundle: cl.PreparedDataBundle
    adapter: Any
    train_cell_latents: np.ndarray
    valid_cell_latents: np.ndarray
    train_cell_metadata: pd.DataFrame
    valid_cell_metadata: pd.DataFrame
    mean_model_name: str
    mean_variant_dir: Path


def _aggregate_latent_targets(
    *,
    adata: Any,
    cell_metadata: pd.DataFrame,
    cell_latents: np.ndarray,
    gene_names: list[str],
) -> pd.DataFrame:
    expr_source = adata[:, gene_names].X
    rows: list[dict[str, Any]] = []
    for perturbation, row_index in cell_metadata.groupby(
        "perturbation", sort=True
    ).groups.items():
        idx = cell_metadata.index.get_indexer(row_index)
        row_meta = cell_metadata.iloc[idx[0]]
        expr_mean = np.asarray(expr_source[idx].mean(axis=0), dtype=np.float32).reshape(
            -1
        )
        rows.append(
            {
                "perturbation": perturbation,
                "perturbation_type": row_meta["perturbation_type"],
                "gene1": row_meta["gene1"],
                "gene2": row_meta["gene2"],
                "guide_count": int(row_meta["guide_count"]),
                "n_cells": int(len(idx)),
                "target_latent_mean": np.asarray(
                    cell_latents[idx].mean(axis=0), dtype=np.float32
                ),
                "target_expr_mean_std": expr_mean,
                "decoder_kind": "custom",
            }
        )
    return pd.DataFrame(rows)


def build_latent_variant_context(
    *,
    latent_name: str,
    base_bundle: cl.PreparedDataBundle,
    adapter: Any,
    output_dir: Path,
) -> LatentVariantContext:
    """Project an autoencoder latent space into the shared additive-model interface."""

    train_cell_metadata = build_cell_metadata(base_bundle.train_adata)[
        ["perturbation", "perturbation_type", "guide_count", "gene1", "gene2"]
    ]
    valid_cell_metadata = build_cell_metadata(base_bundle.valid_adata)[
        ["perturbation", "perturbation_type", "guide_count", "gene1", "gene2"]
    ]
    train_cell_latents = np.asarray(
        adapter.encode_adata(base_bundle.train_adata), dtype=np.float32
    )
    valid_cell_latents = np.asarray(
        adapter.encode_adata(base_bundle.valid_adata), dtype=np.float32
    )
    decoded_probe = np.asarray(
        adapter.decode_latents(train_cell_latents[:1]), dtype=np.float32
    )
    if decoded_probe.shape != (1, len(base_bundle.model_gene_names)):
        raise AssertionError(
            "Decoder output shape must match the selected model genes."
        )

    train_targets = _aggregate_latent_targets(
        adata=base_bundle.train_adata,
        cell_metadata=train_cell_metadata,
        cell_latents=train_cell_latents,
        gene_names=base_bundle.model_gene_names,
    )
    valid_targets = _aggregate_latent_targets(
        adata=base_bundle.valid_adata,
        cell_metadata=valid_cell_metadata,
        cell_latents=valid_cell_latents,
        gene_names=base_bundle.model_gene_names,
    )
    train_targets = cl._filter_supported_supervised_targets(
        train_targets, split_name="training"
    )
    valid_targets = cl._filter_supported_supervised_targets(
        valid_targets, split_name="validation"
    )

    control_latent_baselines = cl._control_baselines_from_targets(train_targets)
    latent_std = np.asarray(train_cell_latents.std(axis=0), dtype=np.float32)
    latent_std = np.where(latent_std > 1e-6, latent_std, 1e-6).astype(np.float32)

    bundle = cl.PreparedDataBundle(
        train_adata=base_bundle.train_adata,
        valid_adata=base_bundle.valid_adata,
        train_perturbation_targets=train_targets,
        valid_perturbation_targets=valid_targets,
        pair_token_vocab=base_bundle.pair_token_vocab,
        pair_token_to_id=base_bundle.pair_token_to_id,
        nc_token_id=base_bundle.nc_token_id,
        control_latent_baselines=control_latent_baselines,
        latent_std=latent_std,
        model_gene_names=base_bundle.model_gene_names,
        predict_gene_names=base_bundle.predict_gene_names,
        decoder_kind="custom",
        decode_numpy_fn=adapter.decode_latents,
        decode_torch_fn=adapter.decode_torch,
        program_reference=base_bundle.program_reference,
        valid_program_reference=base_bundle.valid_program_reference,
    )
    mean_model_name = (
        IDENTITY_MEAN_MODEL_NAME
        if latent_name == "identity"
        else f"additive_mean_{latent_name}"
    )
    return LatentVariantContext(
        latent_name=latent_name,
        bundle=bundle,
        adapter=adapter,
        train_cell_latents=train_cell_latents,
        valid_cell_latents=valid_cell_latents,
        train_cell_metadata=train_cell_metadata,
        valid_cell_metadata=valid_cell_metadata,
        mean_model_name=mean_model_name,
        mean_variant_dir=output_dir / mean_model_name,
    )


def build_perturbation_cell_latent_map(
    cell_metadata: pd.DataFrame,
    cell_latents: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
    """Group cell-level latents by perturbation and keep one metadata record per group."""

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


def build_residual_records(
    *,
    cell_metadata: pd.DataFrame,
    cell_latents: np.ndarray,
    obs_df: pd.DataFrame,
    seed: int,
    residual_dim: int,
    basis: Optional[ResidualBasis] = None,
    feature_builder: Optional[ConditionalFeatureBuilder] = None,
) -> tuple[dict[str, Any], ResidualBasis, ConditionalFeatureBuilder]:
    """Assemble the residual training records used by the identity-space MFA sampler."""

    work_meta = cell_metadata.copy()
    states = ProgramStateHelper.infer_cell_states(
        obs_df.loc[cell_metadata.index].copy()
    )
    work_meta["state"] = states
    rows: list[pd.DataFrame] = []
    residual_blocks: list[np.ndarray] = []
    perturbation_rows: list[dict[str, Any]] = []
    perturbation_state_factors: dict[tuple[str, int], np.ndarray] = {}

    ordered_groups = list(work_meta.groupby("perturbation", sort=True).groups.items())
    for perturbation, row_index in ordered_groups:
        idx = work_meta.index.get_indexer(row_index)
        latent_block = np.asarray(cell_latents[idx], dtype=np.float32)
        observed_center = latent_block.mean(axis=0, dtype=np.float32)
        residuals = latent_block - observed_center[None, :]
        block = work_meta.iloc[idx].copy()
        rows.append(block)
        residual_blocks.append(residuals)

        counts = np.bincount(
            block["state"].to_numpy(dtype=np.int64), minlength=4
        ).astype(np.float32)
        probs = counts / max(float(counts.sum()), 1.0)
        official = ProgramStateHelper.official_from_state_probs(probs)[0]
        pair_type = ConditionalFeatureBuilder.infer_pair_type(block.iloc[0])
        perturbation_rows.append(
            {
                "perturbation": str(perturbation),
                "gene1": str(block.iloc[0]["gene1"]),
                "gene2": str(block.iloc[0]["gene2"]),
                "guide_count": int(block.iloc[0]["guide_count"]),
                "perturbation_type": str(block.iloc[0]["perturbation_type"]),
                "pair_type": pair_type,
                "state_pre_adipo": float(probs[0]),
                "state_adipo_non_lipo": float(probs[1]),
                "state_adipo_lipo": float(probs[2]),
                "state_other": float(probs[3]),
                "pre_adipo": float(official[0]),
                "adipo": float(official[1]),
                "lipo": float(official[2]),
                "other": float(official[3]),
                "lipo_adipo": float(official[4]),
                "observed_center": observed_center,
            }
        )

    residual_array = (
        np.concatenate(residual_blocks, axis=0)
        if residual_blocks
        else np.zeros((0, cell_latents.shape[1]), dtype=np.float32)
    )
    cell_table = (
        pd.concat(rows, axis=0, ignore_index=True)
        if rows
        else work_meta.iloc[0:0].copy()
    )
    if basis is None:
        basis = ResidualBasis.fit(residual_array, residual_dim=residual_dim, seed=seed)
    if feature_builder is None:
        feature_builder = ConditionalFeatureBuilder.fit(
            cell_table[
                ["perturbation", "gene1", "gene2", "guide_count", "perturbation_type"]
            ],
            seed=seed,
        )
    factors = basis.transform(residual_array)
    start = 0
    for perturbation, row_index in ordered_groups:
        idx = work_meta.index.get_indexer(row_index)
        stop = start + len(idx)
        block_states = cell_table.iloc[start:stop]["state"].to_numpy(dtype=np.int64)
        block_factors = factors[start:stop]
        for state_idx in range(4):
            perturbation_state_factors[(str(perturbation), state_idx)] = np.asarray(
                block_factors[block_states == state_idx],
                dtype=np.float32,
            )
        start = stop

    global_state_probs = np.bincount(
        cell_table["state"].to_numpy(dtype=np.int64), minlength=4
    ).astype(np.float32)
    global_state_probs /= max(float(global_state_probs.sum()), 1.0)
    records = {
        "basis": basis,
        "feature_builder": feature_builder,
        "latent_dim": int(cell_latents.shape[1]),
        "cell_metadata": cell_table[
            ["perturbation", "gene1", "gene2", "guide_count", "perturbation_type"]
        ],
        "states": cell_table["state"].to_numpy(dtype=np.int64),
        "residuals": residual_array,
        "factors": factors,
        "global_state_probs": global_state_probs.astype(np.float32, copy=False),
        "perturbation_table": pd.DataFrame(perturbation_rows),
        "perturbation_state_factors": perturbation_state_factors,
    }
    return records, basis, feature_builder


def encode_hvae_parts(
    adapter: Any, adata: Any, *, batch_size: int = 256
) -> dict[str, np.ndarray]:
    """Encode cells with the HVAE and return full, top, and bottom latent means."""

    model = adapter.model
    model.eval()
    matrix = adata[:, adapter.gene_names].X
    full_batches: list[np.ndarray] = []
    top_batches: list[np.ndarray] = []
    bottom_batches: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, matrix.shape[0], batch_size):
            block = matrix[start : start + batch_size]
            if sparse.issparse(block):
                block = block.toarray()
            batch = torch.from_numpy(np.asarray(block, dtype=np.float32)).to(
                adapter.device
            )
            encoded = model.encode_mean(batch)
            top_batches.append(
                encoded["mu_top"].detach().cpu().numpy().astype(np.float32, copy=False)
            )
            bottom_batches.append(
                encoded["mu_bottom"]
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32, copy=False)
            )
            full_batches.append(
                encoded["latent_mean"]
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32, copy=False)
            )
    if not full_batches:
        return {
            "full": np.zeros((0, adapter.config.latent_dim), dtype=np.float32),
            "top": np.zeros((0, adapter.config.top_latent_dim), dtype=np.float32),
            "bottom": np.zeros((0, adapter.config.bottom_latent_dim), dtype=np.float32),
        }
    return {
        "full": np.concatenate(full_batches, axis=0),
        "top": np.concatenate(top_batches, axis=0),
        "bottom": np.concatenate(bottom_batches, axis=0),
    }


def build_hierarchical_records(
    *,
    cell_metadata: pd.DataFrame,
    full_latents: np.ndarray,
    top_latents: np.ndarray,
    bottom_latents: np.ndarray,
    obs_df: pd.DataFrame,
    eval_expr: np.ndarray,
    seed: int,
    residual_dim: int,
    rank: int,
    feature_builder: Optional[ConditionalFeatureBuilder] = None,
    full_basis: Optional[ResidualBasis] = None,
    top_basis: Optional[ResidualBasis] = None,
    bottom_basis: Optional[ResidualBasis] = None,
    eval_gene_indices: Optional[np.ndarray] = None,
    adapter: Optional[Any] = None,
    n_generated_cells: int = 100,
) -> tuple[
    dict[str, Any],
    ResidualBasis,
    ResidualBasis,
    ResidualBasis,
    ConditionalFeatureBuilder,
]:
    """Assemble the records needed by the final hierarchical HVAE residual sampler."""

    work_meta = cell_metadata.copy()
    states = ProgramStateHelper.infer_cell_states(
        obs_df.loc[cell_metadata.index].copy()
    )
    work_meta["state"] = states

    full_residual_blocks: list[np.ndarray] = []
    top_residual_blocks: list[np.ndarray] = []
    bottom_residual_blocks: list[np.ndarray] = []
    perturbation_rows: list[dict[str, Any]] = []
    top_state_factor_bank: dict[tuple[str, int], np.ndarray] = {}
    bottom_state_factor_bank: dict[tuple[str, int], np.ndarray] = {}
    eval_expr_by_perturbation: dict[str, np.ndarray] = {}

    ordered_groups = list(work_meta.groupby("perturbation", sort=True).groups.items())
    for perturbation, row_index in ordered_groups:
        idx = work_meta.index.get_indexer(row_index)
        full_block = np.asarray(full_latents[idx], dtype=np.float32)
        top_block = np.asarray(top_latents[idx], dtype=np.float32)
        bottom_block = np.asarray(bottom_latents[idx], dtype=np.float32)
        full_center = full_block.mean(axis=0, dtype=np.float32)
        top_center = top_block.mean(axis=0, dtype=np.float32)
        bottom_center = bottom_block.mean(axis=0, dtype=np.float32)
        full_residual_blocks.append(full_block - full_center[None, :])
        top_residual_blocks.append(top_block - top_center[None, :])
        bottom_residual_blocks.append(bottom_block - bottom_center[None, :])

        state_block = work_meta.iloc[idx]["state"].to_numpy(dtype=np.int64)
        counts = np.bincount(state_block, minlength=4).astype(np.float32)
        probs = counts / max(float(counts.sum()), 1.0)
        official = ProgramStateHelper.official_from_state_probs(probs)[0]
        row_meta = work_meta.iloc[idx[0]]
        perturbation_rows.append(
            {
                "perturbation": str(perturbation),
                "gene1": str(row_meta["gene1"]),
                "gene2": str(row_meta["gene2"]),
                "guide_count": int(row_meta["guide_count"]),
                "perturbation_type": str(row_meta["perturbation_type"]),
                "observed_center": full_center,
                "observed_top_center": top_center,
                "observed_bottom_center": bottom_center,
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
        if eval_gene_indices is None:
            eval_expr_by_perturbation[str(perturbation)] = np.asarray(
                eval_expr[idx], dtype=np.float32
            )
        else:
            eval_expr_by_perturbation[str(perturbation)] = np.asarray(
                eval_expr[idx][:, np.asarray(eval_gene_indices, dtype=np.int64)],
                dtype=np.float32,
            )

    full_residuals = (
        np.concatenate(full_residual_blocks, axis=0)
        if full_residual_blocks
        else np.zeros((0, full_latents.shape[1]), dtype=np.float32)
    )
    top_residuals = (
        np.concatenate(top_residual_blocks, axis=0)
        if top_residual_blocks
        else np.zeros((0, top_latents.shape[1]), dtype=np.float32)
    )
    bottom_residuals = (
        np.concatenate(bottom_residual_blocks, axis=0)
        if bottom_residual_blocks
        else np.zeros((0, bottom_latents.shape[1]), dtype=np.float32)
    )
    if full_basis is None:
        full_basis = ResidualBasis.fit(
            full_residuals,
            residual_dim=min(residual_dim, full_latents.shape[1]),
            seed=seed,
        )
    if top_basis is None:
        top_basis = ResidualBasis.fit(
            top_residuals,
            residual_dim=min(rank, top_latents.shape[1]),
            seed=seed + 1,
        )
    if bottom_basis is None:
        bottom_basis = ResidualBasis.fit(
            bottom_residuals,
            residual_dim=min(residual_dim, bottom_latents.shape[1]),
            seed=seed + 2,
        )
    if feature_builder is None:
        feature_builder = ConditionalFeatureBuilder.fit(
            work_meta[
                ["perturbation", "gene1", "gene2", "guide_count", "perturbation_type"]
            ],
            seed=seed,
        )

    top_factors = top_basis.transform(top_residuals)
    bottom_factors = bottom_basis.transform(bottom_residuals)
    start = 0
    for perturbation, row_index in ordered_groups:
        idx = work_meta.index.get_indexer(row_index)
        stop = start + len(idx)
        state_block = work_meta.iloc[idx]["state"].to_numpy(dtype=np.int64)
        for state_idx in range(4):
            top_state_factor_bank[(str(perturbation), state_idx)] = np.asarray(
                top_factors[start:stop][state_block == state_idx],
                dtype=np.float32,
            )
            bottom_state_factor_bank[(str(perturbation), state_idx)] = np.asarray(
                bottom_factors[start:stop][state_block == state_idx],
                dtype=np.float32,
            )
        start = stop

    global_state_probs = np.bincount(states.astype(np.int64), minlength=4).astype(
        np.float32
    )
    global_state_probs /= max(float(global_state_probs.sum()), 1.0)
    records = {
        "feature_builder": feature_builder,
        "global_state_probs": global_state_probs.astype(np.float32, copy=False),
        "latent_dim": int(full_latents.shape[1]),
        "top_latent_dim": int(top_latents.shape[1]),
        "bottom_latent_dim": int(bottom_latents.shape[1]),
        "full_basis": full_basis,
        "top_basis": top_basis,
        "bottom_basis": bottom_basis,
        "cell_metadata": work_meta[
            ["perturbation", "gene1", "gene2", "guide_count", "perturbation_type"]
        ],
        "states": states.astype(np.int64, copy=False),
        "factors": bottom_factors,
        "perturbation_table": pd.DataFrame(perturbation_rows),
        "top_state_factor_bank": top_state_factor_bank,
        "bottom_state_factor_bank": bottom_state_factor_bank,
        "eval_expr_by_perturbation": eval_expr_by_perturbation,
        "n_generated_cells": int(n_generated_cells),
    }
    if eval_gene_indices is not None:
        records["eval_gene_indices"] = np.asarray(eval_gene_indices, dtype=np.int64)
    if adapter is not None:
        records["adapter"] = adapter
    return records, full_basis, top_basis, bottom_basis, feature_builder


def assert_prediction_symmetry_and_controls(
    *,
    context: LatentVariantContext,
    comp_config: cl.CompositionalLatentConfig,
) -> None:
    """Check the additive mean model invariants used throughout the final project."""

    device = resolve_device(comp_config.device)
    mean_model, _ = cl._load_checkpoint_for_inference(
        checkpoint_path=context.mean_variant_dir / "compositional_latent_model.pt",
        config=comp_config,
    )
    non_control_tokens = [
        token for token in context.bundle.pair_token_vocab if token != CONTROL_TOKEN
    ]
    if not non_control_tokens:
        return
    gene_a = non_control_tokens[0]
    gene_b = non_control_tokens[min(1, len(non_control_tokens) - 1)]

    def run(gene1: str, gene2: str, guide_count: int) -> dict[str, np.ndarray]:
        with torch.no_grad():
            outputs = mean_model(
                gene1_id=torch.tensor(
                    [context.bundle.pair_token_to_id[gene1]],
                    dtype=torch.long,
                    device=device,
                ),
                gene2_id=torch.tensor(
                    [context.bundle.pair_token_to_id[gene2]],
                    dtype=torch.long,
                    device=device,
                ),
                guide_count=torch.tensor(
                    [guide_count], dtype=torch.long, device=device
                ),
            )
        return {
            key: (
                value[0].detach().cpu().numpy()
                if value.ndim > 0
                else np.asarray(value.detach().cpu().item())
            )
            for key, value in outputs.items()
        }

    ab = run(gene_a, gene_b, 2)
    ba = run(gene_b, gene_a, 2)
    if not np.allclose(ab["z_pred"], ba["z_pred"], atol=1e-6):
        raise AssertionError(
            "GeneA+GeneB and GeneB+GeneA must canonicalize to the same prediction."
        )

    nc_single = run(CONTROL_TOKEN, CONTROL_TOKEN, 1)
    nc_double = run(CONTROL_TOKEN, CONTROL_TOKEN, 2)
    anc = run(gene_a, CONTROL_TOKEN, 2)
    nca = run(CONTROL_TOKEN, gene_a, 2)
    if not np.allclose(nc_single["d1"], 0.0, atol=1e-6) or not np.allclose(
        nc_single["d2"], 0.0, atol=1e-6
    ):
        raise AssertionError("d_NC must be zero for single-guide NC.")
    if not np.allclose(nc_double["d1"], 0.0, atol=1e-6) or not np.allclose(
        nc_double["d2"], 0.0, atol=1e-6
    ):
        raise AssertionError("NC+NC must have no marginal effects.")
    if not np.allclose(anc["d2"], 0.0, atol=1e-6):
        raise AssertionError("GeneA+NC must have d2 = 0.")
    if not np.allclose(nca["d1"], 0.0, atol=1e-6):
        raise AssertionError("NC+GeneA must have d1 = 0.")


__all__ = [
    "IDENTITY_MEAN_MODEL_NAME",
    "IdentityLatentAdapter",
    "LatentVariantContext",
    "assert_prediction_symmetry_and_controls",
    "build_hierarchical_records",
    "build_latent_variant_context",
    "build_perturbation_cell_latent_map",
    "build_residual_records",
    "encode_hvae_parts",
]
