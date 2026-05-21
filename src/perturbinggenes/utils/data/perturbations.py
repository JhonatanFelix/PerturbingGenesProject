from dataclasses import dataclass
from typing import Any, Optional, Sequence

import pandas as pd

from .constants import CONTROL_TOKEN


@dataclass(frozen=True)
class PerturbationRecord:
    """Structured perturbation features used by the final Python pipeline."""

    original_perturbation: str
    perturbation: str
    guide_count: int
    perturbation_type: str
    gene1: Optional[str]
    gene2: Optional[str]
    unique_target_genes: tuple[str, ...]
    n_unique_target_genes: int
    is_control: bool
    is_monogenic_double: bool
    is_homotypic_double: bool
    is_heterotypic_double: bool
    sorted_pair_id: Optional[str]


def _normalize_perturbation_label(label: Any) -> str:
    if pd.isna(label):
        raise ValueError("Perturbation labels must be non-null.")
    text = str(label).strip()
    if not text:
        raise ValueError("Perturbation labels must be non-empty.")
    return text.replace(" ", "")


def _split_perturbation_label(label: str) -> tuple[str, ...]:
    normalized = _normalize_perturbation_label(label)
    parts = tuple(part.strip() for part in normalized.split("+") if part.strip())
    if not parts:
        raise ValueError(f"Could not parse perturbation label {label!r}.")
    return parts


def _canonicalize_parts(parts: Sequence[str]) -> tuple[str, ...]:
    return tuple(sorted(parts, key=lambda token: (token == CONTROL_TOKEN, token)))


def _pair_id(gene1: Optional[str], gene2: Optional[str]) -> Optional[str]:
    if gene1 is None or gene2 is None:
        return None
    return f"{gene1}+{gene2}"


def parse_perturbation_string(label: str) -> PerturbationRecord:
    """Parse a Crunch 2 perturbation label into the features used downstream."""

    original_perturbation = _normalize_perturbation_label(label)
    original_parts = _split_perturbation_label(original_perturbation)
    canonical_parts = _canonicalize_parts(original_parts)

    guide_count = len(original_parts)
    non_control_guides = tuple(token for token in original_parts if token != CONTROL_TOKEN)
    unique_target_genes = tuple(sorted(set(non_control_guides)))
    n_unique_target_genes = len(unique_target_genes)

    is_control = n_unique_target_genes == 0
    is_monogenic_double = guide_count == 2 and not is_control and CONTROL_TOKEN in original_parts
    is_homotypic_double = guide_count == 2 and not is_control and len(set(canonical_parts)) == 1
    is_heterotypic_double = (
        guide_count == 2 and not is_control and not is_monogenic_double and not is_homotypic_double
    )

    if is_control:
        perturbation_type = "controls"
    elif guide_count == 1:
        perturbation_type = "single guide"
    elif is_monogenic_double:
        perturbation_type = "monogenic double guide"
    elif is_homotypic_double:
        perturbation_type = "homotypic double guide"
    elif is_heterotypic_double:
        perturbation_type = "heterotypic double guide"
    elif guide_count == 3:
        perturbation_type = "triple guide"
    else:
        perturbation_type = "4+ guide"

    perturbation = "+".join(canonical_parts)
    gene1: Optional[str] = None
    gene2: Optional[str] = None

    if guide_count == 1:
        token = canonical_parts[0]
        if token == CONTROL_TOKEN:
            gene1, gene2 = CONTROL_TOKEN, CONTROL_TOKEN
        else:
            gene1, gene2 = token, CONTROL_TOKEN
    elif guide_count == 2:
        if is_control:
            gene1, gene2 = CONTROL_TOKEN, CONTROL_TOKEN
        elif is_monogenic_double:
            gene1 = next(token for token in canonical_parts if token != CONTROL_TOKEN)
            gene2 = CONTROL_TOKEN
        else:
            gene1, gene2 = canonical_parts

    return PerturbationRecord(
        original_perturbation=original_perturbation,
        perturbation=perturbation,
        guide_count=guide_count,
        perturbation_type=perturbation_type,
        gene1=gene1,
        gene2=gene2,
        unique_target_genes=unique_target_genes,
        n_unique_target_genes=n_unique_target_genes,
        is_control=is_control,
        is_monogenic_double=is_monogenic_double,
        is_homotypic_double=is_homotypic_double,
        is_heterotypic_double=is_heterotypic_double,
        sorted_pair_id=_pair_id(gene1, gene2),
    )


def canonical_pair_tokens(label: str) -> tuple[Optional[str], Optional[str]]:
    record = parse_perturbation_string(label)
    return record.gene1, record.gene2


def reduced_representation_genes(record: PerturbationRecord) -> tuple[Optional[str], Optional[str], int]:
    return (record.gene1, record.gene2, record.guide_count)


__all__ = [
    "PerturbationRecord",
    "canonical_pair_tokens",
    "parse_perturbation_string",
    "reduced_representation_genes",
]
