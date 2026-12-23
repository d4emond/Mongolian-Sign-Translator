"""Dynamic time warping: how far apart are two movements, allowing for different speeds?

Plain arithmetic on two sequences (Sakoe & Chiba, 1978). Nothing is learned. A diagonal step costs
twice its local distance, so every path has the same total weight N + M and dividing by it gives the
average distance per frame.
"""

from __future__ import annotations

import numpy as np

from .features import WEIGHTS

BAND = 6  # steps that one movement may run ahead of the other


def _local(query: np.ndarray, templates: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted squared distances between every query and template frame: (K, N, M)."""
    root = np.sqrt(weights)
    q, t = query * root, templates * root
    k, m, d = t.shape
    cross = (t.reshape(k * m, d) @ q.T).reshape(k, m, len(q)).transpose(0, 2, 1)
    distance = (q**2).sum(1)[None, :, None] + (t**2).sum(2)[:, None, :] - 2 * cross
    return np.asarray(np.maximum(distance, 0.0))


def _accumulate(local: np.ndarray, band: int) -> np.ndarray:
    k, n, m = local.shape
    band = max(band, abs(n - m))
    total = np.full((k, n + 1, m + 1), np.inf)
    total[:, 0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(max(1, i - band), min(m, i + band) + 1):
            here = local[:, i - 1, j - 1]
            total[:, i, j] = np.minimum(
                np.minimum(total[:, i - 1, j], total[:, i, j - 1]) + here,
                total[:, i - 1, j - 1] + 2 * here,
            )
    return total


def dtw_costs(
    query: np.ndarray, templates: np.ndarray, band: int = BAND, weights: np.ndarray = WEIGHTS
) -> np.ndarray:
    """Average weighted distance per frame between an (N, D) query and each of (K, M, D) templates."""
    if not len(templates):
        return np.zeros(0)
    n, m = len(query), templates.shape[1]
    return np.asarray(_accumulate(_local(query, templates, weights), band)[:, n, m] / (n + m))


def dtw_path(
    query: np.ndarray, template: np.ndarray, band: int = BAND, weights: np.ndarray = WEIGHTS
) -> tuple[float, list[tuple[int, int]]]:
    """Distance to one template and which query frame lines up with which template frame."""
    local = _local(query, template[None], weights)
    total = _accumulate(local, band)[0]
    i, j = len(query), len(template)
    distance = float(total[i, j] / (i + j))
    path = [(i - 1, j - 1)]
    while (i, j) != (1, 1):
        # Step back to the neighbour this cell was reached from: the one whose total plus the cost
        # of the step is smallest (borders are infinite; the diagonal wins ties).
        here = local[0, i - 1, j - 1]
        _, i, j = min(
            (total[i - 1, j - 1] + 2 * here, i - 1, j - 1),
            (total[i - 1, j] + here, i - 1, j),
            (total[i, j - 1] + here, i, j - 1),
            key=lambda option: option[0],
        )
        path.append((i - 1, j - 1))
    return distance, path[::-1]
