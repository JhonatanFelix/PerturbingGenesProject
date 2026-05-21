from __future__ import annotations

import warnings
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd

from .constants import PERTURBATION_TYPES
from .metadata import build_cell_metadata


FAIR_VALIDATION_TYPES: tuple[str, ...] = (
    "single guide",
    "monogenic double guide",
    "homotypic double guide",
    "heterotypic double guide",
)
HIGHER_ORDER_TYPES: tuple[str, ...] = ("triple guide", "4+ guide")


def _build_perturbation_table(
    cell_metadata: pd.DataFrame,
    *,
    keep_controls_in_train: bool,
) -> pd.DataFrame:
    perturbation_table = (
        cell_metadata.groupby("perturbation_id", sort=True, observed=True)
        .agg(
            perturbation=("perturbation", "first"),
            perturbation_type=("perturbation_type", "first"),
            guide_count=("guide_count", "first"),
            gene1=("gene1", "first"),
            gene2=("gene2", "first"),
            sorted_pair_id=("sorted_pair_id", "first"),
            unique_target_genes=("unique_target_genes", "first"),
            n_unique_target_genes=("n_unique_target_genes", "first"),
            is_control=("is_control", "first"),
            perturb_representation=("perturb_representation", "first"),
            source_labels=("source_label", lambda values: tuple(sorted(pd.unique(values)))),
            n_cells=("perturbation", "size"),
        )
        .reset_index()
    )

    perturbation_table["holdout_eligible"] = perturbation_table["perturbation_type"].isin(
        FAIR_VALIDATION_TYPES
    )
    if not keep_controls_in_train:
        perturbation_table.loc[perturbation_table["is_control"], "holdout_eligible"] = True

    train_only_reason = pd.Series(pd.NA, index=perturbation_table.index, dtype="object")
    if keep_controls_in_train:
        train_only_reason.loc[perturbation_table["is_control"]] = (
            "controls kept in training by default"
        )
    higher_order_mask = perturbation_table["perturbation_type"].isin(HIGHER_ORDER_TYPES)
    train_only_reason.loc[higher_order_mask] = (
        "higher-order perturbations stay in training because the final project only "
        "supervises single and double guides"
    )
    perturbation_table["train_only_reason"] = train_only_reason
    return perturbation_table


def _count_supported_gene_occurrences(perturbation_table: pd.DataFrame) -> dict[str, int]:
    counts: dict[str, int] = {}
    supported_rows = perturbation_table[
        perturbation_table["perturbation_type"].isin(FAIR_VALIDATION_TYPES)
    ]
    for genes in supported_rows["unique_target_genes"]:
        for gene in genes:
            counts[gene] = counts.get(gene, 0) + 1
    return counts


def _allocate_validation_targets(type_counts: pd.Series, valid_frac: float) -> pd.Series:
    type_counts = type_counts.astype(int).sort_index()
    targets = pd.Series(0, index=type_counts.index, dtype=int)
    if type_counts.empty or valid_frac <= 0:
        return targets

    capacity = (type_counts - 1).clip(lower=0)
    if int(capacity.sum()) == 0:
        return targets

    total_target = int(round(valid_frac * int(type_counts.sum())))
    if total_target == 0:
        total_target = 1
    total_target = min(total_target, int(capacity.sum()))

    raw_targets = type_counts * valid_frac
    floor_targets = np.floor(raw_targets).astype(int)
    targets = pd.Series(np.minimum(floor_targets, capacity), index=type_counts.index, dtype=int)

    remaining = total_target - int(targets.sum())
    remainders = raw_targets - np.floor(raw_targets)

    while remaining > 0:
        candidate_types = [ptype for ptype in type_counts.index if targets[ptype] < capacity[ptype]]
        if not candidate_types:
            break

        ordered = sorted(
            candidate_types,
            key=lambda ptype: (remainders[ptype], type_counts[ptype], ptype),
            reverse=True,
        )
        for perturbation_type in ordered:
            if remaining == 0:
                break
            if targets[perturbation_type] >= capacity[perturbation_type]:
                continue
            targets[perturbation_type] += 1
            remaining -= 1

    return targets


def _can_hold_out_candidate(
    genes: tuple[str, ...],
    remaining_supported_gene_counts: dict[str, int],
    min_train_gene_coverage: int,
) -> bool:
    if min_train_gene_coverage <= 0:
        return True
    return all(
        remaining_supported_gene_counts.get(gene, 0) - 1 >= min_train_gene_coverage for gene in genes
    )


def _sorted_candidates_for_type(
    candidates: pd.DataFrame,
    *,
    rng: np.random.Generator,
    supported_gene_counts: dict[str, int],
) -> pd.DataFrame:
    ranked = candidates.copy()
    ranked["support_margin"] = ranked["unique_target_genes"].map(
        lambda genes: min((supported_gene_counts.get(gene, 0) for gene in genes), default=np.inf)
    )
    ranked["random_key"] = rng.random(len(ranked))
    return ranked.sort_values(
        by=["support_margin", "random_key", "perturbation"],
        ascending=[False, True, True],
    )


def _summarize_split(
    perturbation_table: pd.DataFrame,
    cell_metadata: pd.DataFrame,
    *,
    train_perturbations: set[str],
    valid_perturbations: set[str],
    warnings_list: list[str],
) -> dict[str, Any]:
    split_by_perturbation = perturbation_table.copy()
    split_by_perturbation["split"] = np.where(
        split_by_perturbation["perturbation_id"].isin(valid_perturbations),
        "valid",
        "train",
    )

    split_by_cell = cell_metadata.copy()
    split_by_cell["split"] = np.where(
        split_by_cell["perturbation_id"].isin(valid_perturbations),
        "valid",
        "train",
    )

    perturbation_type_counts = pd.DataFrame(
        {
            "train_perturbations": split_by_perturbation.query("split == 'train'")[
                "perturbation_type"
            ].value_counts(),
            "valid_perturbations": split_by_perturbation.query("split == 'valid'")[
                "perturbation_type"
            ].value_counts(),
            "train_cells": split_by_cell.query("split == 'train'")["perturbation_type"].value_counts(),
            "valid_cells": split_by_cell.query("split == 'valid'")["perturbation_type"].value_counts(),
        }
    ).reindex(PERTURBATION_TYPES, fill_value=0)
    perturbation_type_counts = perturbation_type_counts.fillna(0).astype(int)

    train_supported = split_by_perturbation[
        (split_by_perturbation["split"] == "train")
        & split_by_perturbation["perturbation_type"].isin(FAIR_VALIDATION_TYPES)
    ]
    valid_supported = split_by_perturbation[
        (split_by_perturbation["split"] == "valid")
        & split_by_perturbation["perturbation_type"].isin(FAIR_VALIDATION_TYPES)
    ]

    train_genes = sorted({gene for genes in train_supported["unique_target_genes"] for gene in genes})
    valid_genes = sorted({gene for genes in valid_supported["unique_target_genes"] for gene in genes})
    genes_only_in_valid = sorted(set(valid_genes) - set(train_genes))

    validation_type_counts = (
        valid_supported["perturbation_type"].value_counts().reindex(FAIR_VALIDATION_TYPES, fill_value=0)
    ).astype(int)

    return {
        "n_train_cells": int((split_by_cell["split"] == "train").sum()),
        "n_valid_cells": int((split_by_cell["split"] == "valid").sum()),
        "n_train_perturbations": int(len(train_perturbations)),
        "n_valid_perturbations": int(len(valid_perturbations)),
        "perturbation_type_counts": perturbation_type_counts,
        "validation_perturbation_type_counts": validation_type_counts,
        "genes_only_in_valid": genes_only_in_valid,
        "warnings": list(warnings_list),
    }


def _print_split_summary(summary: dict[str, Any]) -> None:
    print(
        f"Unique perturbations: train={summary['n_train_perturbations']}, "
        f"valid={summary['n_valid_perturbations']}"
    )
    print(f"Cells: train={summary['n_train_cells']}, valid={summary['n_valid_cells']}")
    print("Counts by perturbation type:")
    print(summary["perturbation_type_counts"].to_string())

    valid_counts = summary["validation_perturbation_type_counts"]
    print("Validation perturbations by supported type:")
    print(valid_counts.to_string())

    if summary["genes_only_in_valid"]:
        print(
            "Genes only in validation and absent from supported training perturbations: "
            + ", ".join(summary["genes_only_in_valid"])
        )
    else:
        print("Genes only in validation and absent from supported training perturbations: none")

    if summary["warnings"]:
        print("Warnings:")
        for message in summary["warnings"]:
            print(f"- {message}")


def make_fair_train_valid_split(
    adata: ad.AnnData,
    valid_frac: float = 0.2,
    seed: int = 42,
    keep_controls_in_train: bool = True,
    min_train_gene_coverage: int = 1,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Build the leakage-safe perturbation split used by the final project.

    Notes
    -----
    - Validation is sampled at the perturbation level, never at the cell level.
    - Controls stay in training by default because they anchor the additive baseline.
    - Only single- and double-guide perturbations are eligible for validation.
    """

    if not (0.0 <= valid_frac < 1.0):
        raise ValueError("valid_frac must be in [0, 1).")
    if min_train_gene_coverage < 0:
        raise ValueError("min_train_gene_coverage must be >= 0.")

    cell_metadata = build_cell_metadata(adata)
    perturbation_table = _build_perturbation_table(
        cell_metadata=cell_metadata,
        keep_controls_in_train=keep_controls_in_train,
    )

    warnings_list: list[str] = []
    higher_order_mask = perturbation_table["perturbation_type"].isin(HIGHER_ORDER_TYPES)
    if higher_order_mask.any():
        warnings_list.append(
            f"Keeping {int(higher_order_mask.sum())} higher-order perturbations in training by default."
        )

    eligible = perturbation_table[perturbation_table["holdout_eligible"]].copy()
    eligible_type_counts = eligible["perturbation_type"].value_counts().reindex(
        sorted(eligible["perturbation_type"].unique()),
        fill_value=0,
    )
    target_by_type = _allocate_validation_targets(eligible_type_counts, valid_frac=valid_frac)
    total_target = int(target_by_type.sum())

    supported_gene_counts = _count_supported_gene_occurrences(perturbation_table)
    remaining_supported_gene_counts = dict(supported_gene_counts)
    rng = np.random.default_rng(seed)

    selected_valid_set: set[str] = set()
    selected_by_type = {ptype: 0 for ptype in target_by_type.index}
    type_order = sorted(
        target_by_type.index,
        key=lambda perturbation_type: (eligible_type_counts.get(perturbation_type, 0), perturbation_type),
    )

    for perturbation_type in type_order:
        quota = int(target_by_type.get(perturbation_type, 0))
        if quota <= 0:
            continue

        candidates = eligible[eligible["perturbation_type"] == perturbation_type]
        candidates = _sorted_candidates_for_type(
            candidates,
            rng=rng,
            supported_gene_counts=supported_gene_counts,
        )

        for candidate in candidates.itertuples(index=False):
            if selected_by_type[perturbation_type] >= quota:
                break
            if candidate.perturbation_id in selected_valid_set:
                continue
            if not _can_hold_out_candidate(
                genes=candidate.unique_target_genes,
                remaining_supported_gene_counts=remaining_supported_gene_counts,
                min_train_gene_coverage=min_train_gene_coverage,
            ):
                continue

            selected_valid_set.add(candidate.perturbation_id)
            selected_by_type[perturbation_type] += 1
            for gene in candidate.unique_target_genes:
                remaining_supported_gene_counts[gene] -= 1

    if len(selected_valid_set) < total_target:
        remaining = eligible[~eligible["perturbation_id"].isin(selected_valid_set)].copy()
        remaining = _sorted_candidates_for_type(
            remaining,
            rng=rng,
            supported_gene_counts=supported_gene_counts,
        )
        remaining["quota_gap"] = remaining["perturbation_type"].map(
            lambda perturbation_type: target_by_type.get(perturbation_type, 0)
            - selected_by_type.get(perturbation_type, 0)
        )
        remaining = remaining.sort_values(
            by=["quota_gap", "support_margin", "random_key", "perturbation"],
            ascending=[False, False, True, True],
        )

        for candidate in remaining.itertuples(index=False):
            if len(selected_valid_set) >= total_target:
                break
            if candidate.perturbation_id in selected_valid_set:
                continue
            if not _can_hold_out_candidate(
                genes=candidate.unique_target_genes,
                remaining_supported_gene_counts=remaining_supported_gene_counts,
                min_train_gene_coverage=min_train_gene_coverage,
            ):
                continue

            selected_valid_set.add(candidate.perturbation_id)
            selected_by_type[candidate.perturbation_type] = (
                selected_by_type.get(candidate.perturbation_type, 0) + 1
            )
            for gene in candidate.unique_target_genes:
                remaining_supported_gene_counts[gene] -= 1

    unmet_type_targets = {
        perturbation_type: int(
            target_by_type[perturbation_type] - selected_by_type.get(perturbation_type, 0)
        )
        for perturbation_type in target_by_type.index
        if int(target_by_type[perturbation_type]) > int(selected_by_type.get(perturbation_type, 0))
    }
    if unmet_type_targets:
        warnings_list.append(
            "Could not fully satisfy per-type validation quotas under the requested gene-coverage "
            f"constraint: {unmet_type_targets}"
        )

    if len(selected_valid_set) < total_target:
        warnings_list.append(
            f"Requested {total_target} validation perturbations but selected only "
            f"{len(selected_valid_set)} while preserving training gene coverage."
        )

    valid_mask = cell_metadata["perturbation_id"].isin(selected_valid_set)
    train_mask = ~valid_mask
    train_idx = pd.Index(cell_metadata.index[train_mask], name=adata.obs_names.name)
    valid_idx = pd.Index(cell_metadata.index[valid_mask], name=adata.obs_names.name)

    train_perturbations = set(cell_metadata.loc[train_idx, "perturbation_id"].unique())
    valid_perturbations = set(cell_metadata.loc[valid_idx, "perturbation_id"].unique())
    overlap = train_perturbations & valid_perturbations
    if overlap:
        raise AssertionError("Train/validation perturbation overlap detected: " + ", ".join(sorted(overlap)))

    summary = _summarize_split(
        perturbation_table=perturbation_table,
        cell_metadata=cell_metadata,
        train_perturbations=train_perturbations,
        valid_perturbations=valid_perturbations,
        warnings_list=warnings_list,
    )

    if summary["genes_only_in_valid"]:
        message = (
            "Validation contains genes absent from supported training perturbations: "
            + ", ".join(summary["genes_only_in_valid"])
        )
        warnings_list.append(message)
        summary["warnings"] = list(warnings_list)

    for message in warnings_list:
        warnings.warn(message, stacklevel=2)

    if verbose:
        _print_split_summary(summary)

    return {
        "train_idx": train_idx,
        "valid_idx": valid_idx,
        "train_adata": adata[train_idx],
        "valid_adata": adata[valid_idx],
        "summary": summary,
        "perturbation_table": perturbation_table,
        "cell_metadata": cell_metadata,
    }


__all__ = [
    "FAIR_VALIDATION_TYPES",
    "HIGHER_ORDER_TYPES",
    "make_fair_train_valid_split",
]
