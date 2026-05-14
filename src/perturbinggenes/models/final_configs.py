from __future__ import annotations

from .cell_autoencoder import CellAutoencoderConfig
from .compositional_latent import CompositionalLatentConfig
from .hierarchical_autoencoder import HierarchicalAutoencoderConfig
from .residual_transport import ResidualSamplerConfig


def final_compositional_config(
    *, seed: int = 42, device: str = "auto"
) -> CompositionalLatentConfig:
    """Final additive baseline from the reports.
    """

    return CompositionalLatentConfig(
        latent_dim=0,
        embedding_dim=128,
        hidden_dim=256,
        dropout=0.1,
        batch_size=128,
        epochs=100,
        lr=1e-3,
        min_learning_rate=1e-5,
        weight_decay=1e-5,
        scheduler_type="none",
        warmup_epochs=0,
        max_epochs=0,
        patience=10,
        lr_decay_factor=0.5,
        latent_loss_weight=1.0,
        expression_mean_loss_weight=1.0,
        baseline_blend_weight=0.75,
        seed=seed,
        n_generated_cells=100,
        valid_frac=0.2,
        min_train_gene_coverage=1,
        gene_panel="predict",
        device=device,
    )


def final_flat_vae_config(
    *, seed: int = 42, device: str = "auto"
) -> CellAutoencoderConfig:
    """Best VAE direction kept from the experiments.
    """

    return CellAutoencoderConfig(
        latent_dim=1536,
        hidden_dim=512,
        dropout=0.1,
        decoder_mode="linear_residual",
        zero_init_residual_decoder=True,
        batch_size=256,
        epochs_ae=50,
        lr_ae=1e-3,
        min_learning_rate=1e-5,
        weight_decay=1e-5,
        scheduler_type="none",
        warmup_epochs=0,
        max_epochs=0,
        patience=10,
        lr_decay_factor=0.5,
        beta_kl=2e-5,
        kl_warmup_epochs=30,
        free_bits_kl=0.0,
        lambda_program=0.0,
        seed=seed,
        device=device,
    )


def final_hvae_config(
    *, seed: int = 42, device: str = "auto"
) -> HierarchicalAutoencoderConfig:
    """Best learned biological center from the experiments."""

    return HierarchicalAutoencoderConfig(
        top_latent_dim=512,
        bottom_latent_dim=1536,
        hidden_dim=512,
        dropout=0.1,
        decoder_mode="linear_residual",
        zero_init_residual_decoder=True,
        batch_size=256,
        epochs_ae=50,
        lr_ae=1e-3,
        min_learning_rate=1e-5,
        weight_decay=1e-5,
        scheduler_type="none",
        warmup_epochs=0,
        max_epochs=0,
        patience=10,
        lr_decay_factor=0.5,
        beta_top_kl=1e-5,
        beta_bottom_kl=2e-5,
        kl_warmup_epochs=35,
        free_bits_top_kl=5e-6,
        free_bits_bottom_kl=1e-5,
        lambda_program=0.0,
        seed=seed,
        device=device,
    )


def final_state_mfa_k4_config(
    *, seed: int = 42, device: str = "auto"
) -> ResidualSamplerConfig:
    """Final practical sampler winner from the experiments."""

    return ResidualSamplerConfig(
        sampler_type="state_mfa",
        residual_dim=64,
        rank=16,
        n_components=4,
        n_states=4,
        n_neighbors=5,
        hidden_dim=256,
        dropout=0.1,
        epochs=80,
        batch_size=512,
        lr=1e-3,
        min_learning_rate=1e-5,
        weight_decay=1e-5,
        scheduler_type="none",
        warmup_epochs=0,
        max_epochs=0,
        patience=10,
        lr_decay_factor=0.5,
        lambda_nll=1.0,
        lambda_state=1.0,
        lambda_mean_lock=0.1,
        lambda_variance_ratio=1.0,
        lambda_pairwise_ratio=1.0,
        logvar_min=-8.0,
        logvar_max=4.0,
        seed=seed,
        device=device,
    )


def final_hierarchical_hvae_sampler_config(
    *, seed: int = 42, device: str = "auto"
) -> ResidualSamplerConfig:
    """Best HVAE sampler direction from the experiments."""

    return ResidualSamplerConfig(
        sampler_type="hvae_hierarchical_state_residual",
        residual_dim=64,
        rank=16,
        n_components=2,
        n_states=4,
        n_neighbors=5,
        hidden_dim=256,
        dropout=0.1,
        epochs=60,
        batch_size=512,
        lr=1e-3,
        min_learning_rate=1e-5,
        weight_decay=1e-5,
        scheduler_type="cosine",
        warmup_epochs=5,
        max_epochs=0,
        patience=10,
        lr_decay_factor=0.5,
        lambda_nll=1.0,
        lambda_state=1.0,
        lambda_mean_lock=0.1,
        lambda_variance_ratio=1.0,
        lambda_pairwise_ratio=1.0,
        logvar_min=-8.0,
        logvar_max=4.0,
        seed=seed,
        device=device,
    )


__all__ = [
    "final_compositional_config",
    "final_flat_vae_config",
    "final_hierarchical_hvae_sampler_config",
    "final_hvae_config",
    "final_state_mfa_k4_config",
]
