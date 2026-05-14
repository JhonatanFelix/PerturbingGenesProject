from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
import torch


DEVICE_CHOICES = ("auto", "mps", "cuda", "cpu")


def mps_is_available() -> bool:
    return hasattr(torch.backends, "mps") and torch.backends.mps.is_available()


def cuda_is_available() -> bool:
    return torch.cuda.is_available()


def get_default_device_name() -> str:
    if mps_is_available():
        return "mps"
    if cuda_is_available():
        return "cuda"
    return "cpu"


def resolve_device(device: str | None = None) -> torch.device:
    requested = (device or "auto").lower()
    if requested == "auto":
        requested = get_default_device_name()
    if requested == "mps":
        if not mps_is_available():
            raise RuntimeError("Requested device='mps' but MPS is not available.")
        return torch.device("mps")
    if requested == "cuda":
        if not cuda_is_available():
            raise RuntimeError("Requested device='cuda' but CUDA is not available.")
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    raise ValueError(
        f"Unsupported device {device!r}. Expected one of {DEVICE_CHOICES}."
    )


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def to_numpy(matrix: Any) -> np.ndarray:
    if sp.issparse(matrix):
        return matrix.toarray()
    return np.asarray(matrix)


def load_text_list(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip()]


__all__ = [
    "DEVICE_CHOICES",
    "cuda_is_available",
    "get_default_device_name",
    "load_text_list",
    "mps_is_available",
    "resolve_device",
    "set_deterministic_seed",
    "to_numpy",
]
