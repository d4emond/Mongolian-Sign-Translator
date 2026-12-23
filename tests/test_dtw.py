"""Dynamic time warping against a plain textbook implementation."""

import itertools

import numpy as np
import pytest

from handtracker.recognition.dtw import dtw_costs, dtw_path
from handtracker.recognition.features import WEIGHTS, WIDTH


def plain_dtw(a, b, weights, band):
    """Straight from the recurrence, one cell at a time."""
    n, m = len(a), len(b)
    band = max(band, abs(n - m))
    local = [[float(np.sum(weights * (x - y) ** 2)) for y in b] for x in a]
    total = [[float("inf")] * (m + 1) for _ in range(n + 1)]
    total[0][0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if abs(i - j) > band:
                continue
            here = local[i - 1][j - 1]
            total[i][j] = min(total[i - 1][j - 1] + 2 * here, total[i - 1][j] + here, total[i][j - 1] + here)
    return total[n][m] / (n + m), local


@pytest.mark.parametrize("band", [2, 6, 30])
def test_vectorised_matches_plain_implementation(band):
    rng = np.random.default_rng(3)
    query = rng.normal(size=(14, 5))
    templates = rng.normal(size=(7, 14, 5))
    weights = np.array([1.0, 0.5, 2.0, 0.0, 0.3])
    expected = [plain_dtw(query, t, weights, band)[0] for t in templates]
    np.testing.assert_allclose(dtw_costs(query, templates, band, weights), expected, rtol=1e-9)


@pytest.mark.parametrize("seed", range(8))
def test_path_costs_add_up_to_the_distance(seed):
    rng = np.random.default_rng(seed)
    n, m = rng.integers(5, 16, 2)
    a, b = rng.normal(size=(n, 4)), rng.normal(size=(m, 4))
    weights = np.ones(4)
    distance, path = dtw_path(a, b, band=20, weights=weights)
    expected, local = plain_dtw(a, b, weights, 20)
    assert distance == pytest.approx(expected)
    assert path[0] == (0, 0)
    assert path[-1] == (n - 1, m - 1)
    total = 2 * local[0][0]  # the first cell is entered by a diagonal step
    for (i0, j0), (i, j) in itertools.pairwise(path):
        step = (i - i0, j - j0)
        assert step in {(1, 1), (1, 0), (0, 1)}
        total += local[i][j] * (2 if step == (1, 1) else 1)
    assert total == pytest.approx(distance * (n + m))


def test_identical_is_zero_and_symmetric():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(2, 12, WIDTH))
    assert dtw_costs(a, a[None])[0] == pytest.approx(0, abs=1e-9)
    assert dtw_costs(a, b[None])[0] == pytest.approx(dtw_costs(b, a[None])[0])
    assert dtw_costs(a, np.zeros((0, 12, WIDTH))).shape == (0,)
    assert WEIGHTS.shape == (WIDTH,)
    assert (WEIGHTS >= 0).all()


def test_warping_absorbs_a_change_of_tempo():
    t = np.linspace(0, 1, 24)[:, None]
    weights = np.ones(1)
    steady, late = np.sin(3 * t), np.sin(3 * t**1.5)
    warped = dtw_costs(late, steady[None], weights=weights)[0]
    assert warped < 0.2 * float(np.mean((late - steady) ** 2))
    assert dtw_costs(late, -steady[None], weights=weights)[0] > 20 * warped
