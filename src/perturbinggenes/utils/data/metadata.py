from __future__ import annotations

from typing import Any

import anndata as ad
import pandas as pd

from .perturbations import parse_perturbation_string, reduced_representation_genes


def perturbation_metadata_row(label: str) -> dict[str, Any]:
    """Build the reduced perturbation metadata record used across the project."""

    record = parse_perturbation_string(label)
    return {
        "source_label": record.original_perturbation,
        "perturbation_id": record.perturbation,
        "perturbation": record.perturbation,
        "perturbation_type": record.perturbation_type,
        "guide_count": record.guide_count,
        "gene1": record.gene1,
        "gene2": record.gene2,
        "sorted_pair_id": record.sorted_pair_id,
        "unique_target_genes": record.unique_target_genes,
        "n_unique_target_genes": record.n_unique_target_genes,
        "is_control": record.is_control,
        "perturb_representation": reduced_representation_genes(record),
    }


def build_cell_metadata(adata: ad.AnnData) -> pd.DataFrame:
    """Expand `adata.obs['gene']` into the per-cell perturbation metadata table."""

    if "gene" not in adata.obs.columns:
        raise KeyError("Expected adata.obs['gene'] to derive perturbation metadata.")
    labels = adata.obs["gene"].astype(str)
    unique_labels = pd.Index(pd.unique(labels))
    catalog = pd.DataFrame([perturbation_metadata_row(label) for label in unique_labels]).set_index("source_label")
    metadata = catalog.loc[labels].copy()
    metadata.index = adata.obs.index
    metadata["source_label"] = labels.values
    return metadata


__all__ = [
    "build_cell_metadata",
    "perturbation_metadata_row",
]
