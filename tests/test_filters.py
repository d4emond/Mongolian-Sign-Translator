import numpy as np
import pytest

from handtracker.filters import OneEuroFilter


def test_constant_signal_unchanged():
    f = OneEuroFilter(1.0, 0.0)
    for i in range(10):
        out = f(np.array([3.0, -1.0]), i / 30)
    np.testing.assert_allclose(out, [3.0, -1.0])


def test_step_converges():
    f = OneEuroFilter(1.0, 1.0)
    f(np.array(0.0), 0.0)
    out = None
    for i in range(1, 90):
        out = f(np.array(1.0), i / 30)
    assert out == pytest.approx(1.0, abs=1e-3)


def test_beta_reduces_lag():
    slow, fast = OneEuroFilter(1.0, 0.0), OneEuroFilter(1.0, 50.0)
    for i in range(30):
        t = i / 30
        s, q = slow(np.array(t), t), fast(np.array(t), t)
    assert abs(q - t) < abs(s - t)


def test_non_increasing_time_returns_previous():
    f = OneEuroFilter()
    first = f(np.array(1.0), 1.0)
    assert f(np.array(5.0), 1.0) == first
