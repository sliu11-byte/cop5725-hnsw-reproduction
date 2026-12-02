"""Squared L2 distances and exhaustive ground truth."""

import numpy as np


def squared_l2(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Compute squared L2 over the last axis with float64 arithmetic."""
    delta = np.subtract(left, right, dtype=np.float64)
    return np.einsum("...i,...i->...", delta, delta)


def exact_top_k(
    vectors: np.ndarray, query: np.ndarray, k: int
) -> list[tuple[float, int]]:
    """Return up to k (squared distance, row ID) pairs, breaking ties by ID."""
    if k < 1:
        raise ValueError("k must be positive")
    distances = squared_l2(vectors, query)
    limit = min(k, len(vectors))
    if limit == 0:
        return []
    if limit == len(vectors):
        ids = np.arange(limit)
    else:
        cutoff = np.partition(distances, limit - 1)[limit - 1]
        closer = np.flatnonzero(distances < cutoff)
        tied = np.flatnonzero(distances == cutoff)[:limit - len(closer)]
        ids = np.concatenate((closer, tied))
    return sorted((float(distances[i]), int(i)) for i in ids)


def recall_at_k(
    found: list[tuple[float, int]], truth: list[tuple[float, int]]
) -> float:
    """Compute ID overlap with a nonempty exact answer."""
    if not truth:
        raise ValueError("ground truth must contain at least one neighbor")
    expected = {node for _, node in truth}
    retrieved = {node for _, node in found[:len(truth)]}
    return len(expected & retrieved) / len(expected)
