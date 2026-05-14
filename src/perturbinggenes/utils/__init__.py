"""Utility helpers kept in the reduced project."""

from pkgutil import extend_path

from .runtime import (
    DEVICE_CHOICES,
    cuda_is_available,
    get_default_device_name,
    load_text_list,
    mps_is_available,
    resolve_device,
    set_deterministic_seed,
    to_numpy,
)
from .metrics import (
    mean_l1_error,
    mean_squared_error,
    pairwise_squared_distances,
    pearson_delta,
    rbf_kernel_mean,
    rbf_mmd,
    sum_l1_error,
)

__path__ = extend_path(__path__, __name__)

__all__ = [
    "DEVICE_CHOICES",
    "cuda_is_available",
    "get_default_device_name",
    "load_text_list",
    "mean_l1_error",
    "mean_squared_error",
    "mps_is_available",
    "pairwise_squared_distances",
    "pearson_delta",
    "rbf_kernel_mean",
    "rbf_mmd",
    "resolve_device",
    "set_deterministic_seed",
    "sum_l1_error",
    "to_numpy",
]
