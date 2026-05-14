from __future__ import annotations

import numpy as np


def mean_squared_error(target: np.ndarray, pred: np.ndarray) -> float:
    """Return the mean squared error between two arrays."""

    target_array = np.asarray(target, dtype=np.float32)
    pred_array = np.asarray(pred, dtype=np.float32)
    return float(np.mean((pred_array - target_array) ** 2))


def mean_l1_error(target: np.ndarray, pred: np.ndarray) -> float:
    """Return the mean absolute error between two arrays."""

    target_array = np.asarray(target, dtype=np.float32)
    pred_array = np.asarray(pred, dtype=np.float32)
    return float(np.mean(np.abs(pred_array - target_array)))


def sum_l1_error(target: np.ndarray, pred: np.ndarray) -> float:
    """Return the summed absolute error between two arrays."""

    target_array = np.asarray(target, dtype=np.float32)
    pred_array = np.asarray(pred, dtype=np.float32)
    return float(np.sum(np.abs(pred_array - target_array)))


def pearson_delta(
    target_expr: np.ndarray, pred_expr: np.ndarray, baseline_expr: np.ndarray
) -> float:
    """Compute the Pearson correlation between target and predicted expression deltas."""

    target_delta = np.asarray(target_expr, dtype=np.float32) - np.asarray(
        baseline_expr, dtype=np.float32
    )
    pred_delta = np.asarray(pred_expr, dtype=np.float32) - np.asarray(
        baseline_expr, dtype=np.float32
    )
    target_centered = target_delta - target_delta.mean()
    pred_centered = pred_delta - pred_delta.mean()
    denom = float(np.linalg.norm(target_centered) * np.linalg.norm(pred_centered))
    if denom <= 1e-12:
        return float("nan")
    return float(np.dot(target_centered, pred_centered) / denom)


def pairwise_squared_distances(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute the pairwise squared Euclidean distances between two matrices."""

    x_array = np.asarray(x, dtype=np.float32)
    y_array = np.asarray(y, dtype=np.float32)
    x_norm = np.sum(x_array * x_array, axis=1, keepdims=True)
    y_norm = np.sum(y_array * y_array, axis=1, keepdims=True).T
    dist2 = x_norm + y_norm - (2.0 * (x_array @ y_array.T))
    np.maximum(dist2, 0.0, out=dist2)
    return dist2


def rbf_kernel_mean(
    x: np.ndarray, y: np.ndarray, *, bandwidth: float, batch_size: int = 256
) -> float:
    """Compute the mean RBF kernel value between two sample sets."""

    x_array = np.asarray(x, dtype=np.float32)
    y_array = np.asarray(y, dtype=np.float32)
    n_x = int(x_array.shape[0])
    n_y = int(y_array.shape[0])
    if n_x == 0 or n_y == 0:
        return 0.0
    gamma = 1.0 / max(2.0 * float(bandwidth), 1e-8)
    same_input = x_array is y_array
    kernel_sum = 0.0
    if same_input:
        for start_x in range(0, n_x, batch_size):
            x_block = x_array[start_x : start_x + batch_size]
            for start_y in range(start_x, n_y, batch_size):
                y_block = y_array[start_y : start_y + batch_size]
                dist2 = pairwise_squared_distances(x_block, y_block)
                block_sum = float(np.exp(-gamma * dist2).sum(dtype=np.float64))
                kernel_sum += block_sum if start_x == start_y else 2.0 * block_sum
        return float(kernel_sum / max(n_x * n_y, 1))
    for start_x in range(0, n_x, batch_size):
        x_block = x_array[start_x : start_x + batch_size]
        for start_y in range(0, n_y, batch_size):
            y_block = y_array[start_y : start_y + batch_size]
            dist2 = pairwise_squared_distances(x_block, y_block)
            kernel_sum += float(np.exp(-gamma * dist2).sum(dtype=np.float64))
    return float(kernel_sum / max(n_x * n_y, 1))


def rbf_mmd(x: np.ndarray, y: np.ndarray, bandwidths: tuple[float, ...]) -> float:
    """Compute the multi-bandwidth RBF MMD between two sample sets."""

    x_array = np.asarray(x, dtype=np.float32)
    y_array = np.asarray(y, dtype=np.float32)
    mmd = 0.0
    for bandwidth in bandwidths:
        k_xx = rbf_kernel_mean(x_array, x_array, bandwidth=float(bandwidth))
        k_yy = rbf_kernel_mean(y_array, y_array, bandwidth=float(bandwidth))
        k_xy = rbf_kernel_mean(x_array, y_array, bandwidth=float(bandwidth))
        mmd += float(k_xx + k_yy - 2.0 * k_xy)
    return float(mmd / max(len(bandwidths), 1))


__all__ = [
    "mean_l1_error",
    "mean_squared_error",
    "pairwise_squared_distances",
    "pearson_delta",
    "rbf_kernel_mean",
    "rbf_mmd",
    "sum_l1_error",
]
