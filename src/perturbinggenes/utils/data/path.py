from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class DatasetPathConfig:
    """Inputs used to resolve the dataset layout kept in the project."""

    size: str = "default"
    project_root: str | Path | None = None
    data_dir: str | Path | None = None


@dataclass(frozen=True)
class DatasetPaths:
    """Resolved dataset files used by the final experiments."""

    data_root: Path
    train_h5ad_path: Path
    challenge_h5ad_path: Path
    local_ground_truth_h5ad_path: Optional[Path]
    signature_genes_path: Optional[Path]
    program_proportion_path: Optional[Path]
    local_program_proportion_path: Optional[Path]
    predict_genes_path: Optional[Path]
    predict_perturbations_path: Optional[Path]


def _normalize_size_name(size: str) -> str:
    normalized = size.strip().lower()
    if normalized in {"big", "default"}:
        return "default"
    if normalized == "small":
        return "small"
    raise ValueError("size must be one of {'small', 'default', 'big'}.")


def _resolve_data_root(project_root: Path, data_dir: Optional[Path], size: str) -> Path:
    root = data_dir if data_dir is not None else project_root / "data"
    root = root.expanduser().resolve()

    if root.name == "data":
        size_root = root / size
        if size_root.exists() and size_root.is_dir():
            root = size_root

    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Data root does not exist: {root}")

    return root


def resolve_dataset_paths(
    project_root: str | Path | None = None,
    size: str = "default",
    data_dir: str | Path | None = None,
    *,
    path_config: Optional[DatasetPathConfig] = None,
) -> DatasetPaths:
    """Resolve the reduced project dataset layout."""

    if path_config is not None:
        if project_root is None:
            project_root = path_config.project_root
        if data_dir is None:
            data_dir = path_config.data_dir
        size = path_config.size

    project_root_path = Path(project_root or Path.cwd()).resolve()
    data_dir_path = None if data_dir is None else Path(data_dir)
    size_name = _normalize_size_name(size)
    data_root = _resolve_data_root(project_root_path, data_dir_path, size_name)

    train_h5ad_path = data_root / "obesity_challenge_2.h5ad"
    if not train_h5ad_path.exists():
        raise FileNotFoundError(f"Required dataset file not found: {train_h5ad_path}")

    local_ground_truth_h5ad_path = data_root / "obesity_challenge_2_local_gtruth.h5ad"
    signature_genes_path = data_root / "signature_genes.csv"
    program_proportion_path = data_root / "program_proportion.csv"
    local_program_proportion_path = data_root / "program_proportion_local_gtruth.csv"
    predict_genes_path = data_root / "predict_genes_2.txt"
    predict_perturbations_path = data_root / "predict_perturbations_2.txt"

    return DatasetPaths(
        data_root=data_root,
        train_h5ad_path=train_h5ad_path,
        challenge_h5ad_path=train_h5ad_path,
        local_ground_truth_h5ad_path=(
            local_ground_truth_h5ad_path if local_ground_truth_h5ad_path.exists() else None
        ),
        signature_genes_path=signature_genes_path if signature_genes_path.exists() else None,
        program_proportion_path=program_proportion_path if program_proportion_path.exists() else None,
        local_program_proportion_path=(
            local_program_proportion_path if local_program_proportion_path.exists() else None
        ),
        predict_genes_path=predict_genes_path if predict_genes_path.exists() else None,
        predict_perturbations_path=(
            predict_perturbations_path if predict_perturbations_path.exists() else None
        ),
    )


__all__ = [
    "DatasetPathConfig",
    "DatasetPaths",
    "resolve_dataset_paths",
]
