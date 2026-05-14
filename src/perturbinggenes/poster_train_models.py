from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from perturbinggenes.models import compositional_latent as cl
from perturbinggenes.models import (
    IdentityLatentAdapter,
    build_hierarchical_records,
    build_latent_variant_context,
    build_residual_records,
    encode_hvae_parts,
    final_compositional_config,
    final_flat_vae_config,
    final_hierarchical_hvae_sampler_config,
    final_hvae_config,
    final_state_mfa_k4_config,
    instantiate_residual_sampler,
    train_cell_autoencoder,
    train_hierarchical_autoencoder,
    train_single_variant,
)
from perturbinggenes.models.latent_distribution import DiagonalGaussianConfig
from perturbinggenes.poster_evaluation import select_eval_gene_indices
from perturbinggenes.poster_sampler_baselines import CurrentResidualSampler


@dataclass
class PosterTrainingBundle:
    base_bundle: Any
    identity_context: Any
    flat_context: Any
    hvae_context: Any
    identity_mean_model: Any
    flat_mean_model: Any
    hvae_mean_model: Any
    identity_current: Any
    flat_current: Any
    hvae_current: Any
    identity_state_mfa: Any
    hierarchical_sampler: Any


def train_mean_model(
    *, context: Any, config: cl.CompositionalLatentConfig, output_dir: Path
) -> Any:
    model, _, _ = train_single_variant(
        model_name=context.mean_model_name,
        bundle=context.bundle,
        config=config,
        output_dir=output_dir,
    )
    return model


def train_poster_model_bundle(args: Any, models_dir: Path) -> PosterTrainingBundle:
    base_comp_config = final_compositional_config(seed=args.seed, device=args.device)
    if args.epochs_additive is not None:
        base_comp_config.epochs = int(args.epochs_additive)
    base_comp_config.n_generated_cells = int(args.n_generated_cells)
    base_bundle = cl.build_fallback_bundle(
        config=base_comp_config,
        size=args.size,
        project_root=Path(args.project_root).resolve(),
        data_dir=args.data_dir,
    )

    identity_context = build_latent_variant_context(
        latent_name="identity",
        base_bundle=base_bundle,
        adapter=IdentityLatentAdapter(base_bundle.model_gene_names),
        output_dir=models_dir,
    )
    identity_mean_model = train_mean_model(
        context=identity_context, config=base_comp_config, output_dir=models_dir
    )

    flat_config = final_flat_vae_config(seed=args.seed, device=args.device)
    if args.epochs_ae is not None:
        flat_config.epochs_ae = int(args.epochs_ae)
    flat_adapter, _ = train_cell_autoencoder(
        train_adata=base_bundle.train_adata,
        valid_adata=base_bundle.valid_adata,
        gene_names=base_bundle.model_gene_names,
        config=flat_config,
        output_dir=models_dir,
        model_name="vae1536_expr2",
        variational=True,
        use_program_supervision=False,
    )
    flat_context = build_latent_variant_context(
        latent_name="vae1536_expr2",
        base_bundle=base_bundle,
        adapter=flat_adapter,
        output_dir=models_dir,
    )
    flat_comp_config = final_compositional_config(seed=args.seed, device=args.device)
    if args.epochs_additive is not None:
        flat_comp_config.epochs = int(args.epochs_additive)
    flat_comp_config.expression_mean_loss_weight = 2.0
    flat_comp_config.n_generated_cells = int(args.n_generated_cells)
    flat_mean_model = train_mean_model(
        context=flat_context, config=flat_comp_config, output_dir=models_dir
    )

    hvae_config = final_hvae_config(seed=args.seed, device=args.device)
    if args.epochs_ae is not None:
        hvae_config.epochs_ae = int(args.epochs_ae)
    hvae_adapter, _ = train_hierarchical_autoencoder(
        train_adata=base_bundle.train_adata,
        valid_adata=base_bundle.valid_adata,
        gene_names=base_bundle.model_gene_names,
        config=hvae_config,
        output_dir=models_dir,
        model_name="hvae_top512_bottom1536_expr2",
        use_program_supervision=False,
    )
    hvae_context = build_latent_variant_context(
        latent_name="hvae_top512_bottom1536_expr2",
        base_bundle=base_bundle,
        adapter=hvae_adapter,
        output_dir=models_dir,
    )
    hvae_comp_config = final_compositional_config(seed=args.seed, device=args.device)
    if args.epochs_additive is not None:
        hvae_comp_config.epochs = int(args.epochs_additive)
    hvae_comp_config.expression_mean_loss_weight = 2.0
    hvae_comp_config.n_generated_cells = int(args.n_generated_cells)
    hvae_mean_model = train_mean_model(
        context=hvae_context, config=hvae_comp_config, output_dir=models_dir
    )

    variance_config = DiagonalGaussianConfig()
    if args.epochs_variance is not None:
        variance_config.epochs = int(args.epochs_variance)
    identity_current = CurrentResidualSampler(
        context=identity_context,
        comp_config=base_comp_config,
        variance_config=variance_config,
    ).fit()
    flat_current = CurrentResidualSampler(
        context=flat_context,
        comp_config=flat_comp_config,
        variance_config=variance_config,
    ).fit()
    hvae_current = CurrentResidualSampler(
        context=hvae_context,
        comp_config=hvae_comp_config,
        variance_config=variance_config,
    ).fit()

    identity_residual_config = final_state_mfa_k4_config(
        seed=args.seed, device=args.device
    )
    identity_train_records, identity_basis, identity_builder = build_residual_records(
        cell_metadata=identity_context.train_cell_metadata,
        cell_latents=identity_context.train_cell_latents,
        obs_df=identity_context.bundle.train_adata.obs,
        seed=args.seed,
        residual_dim=identity_residual_config.residual_dim,
        basis=None,
        feature_builder=None,
    )
    identity_valid_records, _, _ = build_residual_records(
        cell_metadata=identity_context.valid_cell_metadata,
        cell_latents=identity_context.valid_cell_latents,
        obs_df=identity_context.bundle.valid_adata.obs,
        seed=args.seed,
        residual_dim=identity_residual_config.residual_dim,
        basis=identity_basis,
        feature_builder=identity_builder,
    )
    identity_state_mfa = instantiate_residual_sampler(identity_residual_config)
    if args.epochs_sampler is not None:
        identity_state_mfa.config.epochs = int(args.epochs_sampler)
    identity_state_mfa.fit(identity_train_records, valid_records=identity_valid_records)

    train_parts = encode_hvae_parts(
        hvae_context.adapter, hvae_context.bundle.train_adata
    )
    valid_parts = encode_hvae_parts(
        hvae_context.adapter, hvae_context.bundle.valid_adata
    )
    eval_expr_train = np.asarray(
        hvae_context.bundle.train_adata[
            :, hvae_context.bundle.model_gene_names
        ].X.todense()
        if hasattr(
            hvae_context.bundle.train_adata[:, hvae_context.bundle.model_gene_names].X,
            "todense",
        )
        else hvae_context.bundle.train_adata[:, hvae_context.bundle.model_gene_names].X,
        dtype=np.float32,
    )
    eval_expr_valid = np.asarray(
        hvae_context.bundle.valid_adata[
            :, hvae_context.bundle.model_gene_names
        ].X.todense()
        if hasattr(
            hvae_context.bundle.valid_adata[:, hvae_context.bundle.model_gene_names].X,
            "todense",
        )
        else hvae_context.bundle.valid_adata[:, hvae_context.bundle.model_gene_names].X,
        dtype=np.float32,
    )
    eval_gene_indices = select_eval_gene_indices(
        hvae_context, max_genes=min(len(hvae_context.bundle.model_gene_names), 500)
    )
    train_hier_records, full_basis, top_basis, bottom_basis, hier_builder = (
        build_hierarchical_records(
            cell_metadata=hvae_context.train_cell_metadata,
            full_latents=train_parts["full"],
            top_latents=train_parts["top"],
            bottom_latents=train_parts["bottom"],
            obs_df=hvae_context.bundle.train_adata.obs,
            eval_expr=eval_expr_train,
            seed=args.seed,
            residual_dim=64,
            rank=16,
            feature_builder=None,
            full_basis=None,
            top_basis=None,
            bottom_basis=None,
            eval_gene_indices=eval_gene_indices,
            adapter=hvae_context.adapter,
            n_generated_cells=args.n_generated_cells,
        )
    )
    valid_hier_records, _, _, _, _ = build_hierarchical_records(
        cell_metadata=hvae_context.valid_cell_metadata,
        full_latents=valid_parts["full"],
        top_latents=valid_parts["top"],
        bottom_latents=valid_parts["bottom"],
        obs_df=hvae_context.bundle.valid_adata.obs,
        eval_expr=eval_expr_valid,
        seed=args.seed,
        residual_dim=64,
        rank=16,
        feature_builder=hier_builder,
        full_basis=full_basis,
        top_basis=top_basis,
        bottom_basis=bottom_basis,
        eval_gene_indices=eval_gene_indices,
        adapter=hvae_context.adapter,
        n_generated_cells=args.n_generated_cells,
    )
    hierarchical_sampler = instantiate_residual_sampler(
        final_hierarchical_hvae_sampler_config(seed=args.seed, device=args.device)
    )
    if args.epochs_sampler is not None:
        hierarchical_sampler.config.epochs = int(args.epochs_sampler)
    hierarchical_sampler.fit(train_hier_records, valid_records=valid_hier_records)

    return PosterTrainingBundle(
        base_bundle=base_bundle,
        identity_context=identity_context,
        flat_context=flat_context,
        hvae_context=hvae_context,
        identity_mean_model=identity_mean_model,
        flat_mean_model=flat_mean_model,
        hvae_mean_model=hvae_mean_model,
        identity_current=identity_current,
        flat_current=flat_current,
        hvae_current=hvae_current,
        identity_state_mfa=identity_state_mfa,
        hierarchical_sampler=hierarchical_sampler,
    )
