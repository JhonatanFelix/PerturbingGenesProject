from pkgutil import extend_path

from .cell_autoencoder import (
    CellAutoencoder,
    CellAutoencoderConfig,
    TrainedCellAutoencoder,
    train_cell_autoencoder,
)
from .compositional_latent import (
    CompositionalLatentConfig,
    MinimalCompositionalLatentModel,
    PreparedDataBundle,
    build_fallback_bundle,
    load_bundle_from_adapter,
    train_single_variant,
)
from .final_configs import (
    final_compositional_config,
    final_flat_vae_config,
    final_hierarchical_hvae_sampler_config,
    final_hvae_config,
    final_state_mfa_k4_config,
)
from .hierarchical_autoencoder import (
    HierarchicalAutoencoderConfig,
    HierarchicalCellAutoencoder,
    TrainedHierarchicalAutoencoder,
    train_hierarchical_autoencoder,
)
from .project_pipeline import (
    IdentityLatentAdapter,
    LatentVariantContext,
    assert_prediction_symmetry_and_controls,
    build_hierarchical_records,
    build_latent_variant_context,
    build_perturbation_cell_latent_map,
    build_residual_records,
    encode_hvae_parts,
)
from .residual_transport import (
    ConditionalFeatureBuilder,
    HierarchicalStateResidualSampler,
    ProgramStateHelper,
    ResidualBasis,
    ResidualSamplerConfig,
    StateAwareMFASampler,
    instantiate_residual_sampler,
)

__path__ = extend_path(__path__, __name__)

__all__ = [
    "CellAutoencoder",
    "CellAutoencoderConfig",
    "CompositionalLatentConfig",
    "ConditionalFeatureBuilder",
    "HierarchicalAutoencoderConfig",
    "HierarchicalCellAutoencoder",
    "HierarchicalStateResidualSampler",
    "IdentityLatentAdapter",
    "LatentVariantContext",
    "MinimalCompositionalLatentModel",
    "PreparedDataBundle",
    "ProgramStateHelper",
    "ResidualBasis",
    "ResidualSamplerConfig",
    "StateAwareMFASampler",
    "TrainedCellAutoencoder",
    "TrainedHierarchicalAutoencoder",
    "assert_prediction_symmetry_and_controls",
    "build_fallback_bundle",
    "build_hierarchical_records",
    "build_latent_variant_context",
    "build_perturbation_cell_latent_map",
    "build_residual_records",
    "encode_hvae_parts",
    "final_compositional_config",
    "final_flat_vae_config",
    "final_hierarchical_hvae_sampler_config",
    "final_hvae_config",
    "final_state_mfa_k4_config",
    "instantiate_residual_sampler",
    "load_bundle_from_adapter",
    "train_cell_autoencoder",
    "train_hierarchical_autoencoder",
    "train_single_variant",
]
