from collections import deque

import numpy as np

from conftest import hand_obj
from handtracker.gestures.swipe import SwipeDetector


def track(path, step=33):
    """Feed wrist positions; return the detector's outputs."""
    det = SwipeDetector(window_ms=350, min_distance=0.18, axis_ratio=2.0, cooldown_ms=800)
    hist = deque(maxlen=30)
    out = []
    for i, (x, y) in enumerate(path):
        img = np.zeros((21, 3))
        img[:, 0], img[:, 1] = x, y
        h = hand_obj(np.zeros((21, 3)), image=img, ts=i * step, history=hist)
        hist.append(h)
        r = det.update(h)
        if r:
            out.append(r[0])
    return out


def still(n, x=0.5, y=0.5):
    return [(x, y)] * n


def test_swipe_right_and_up():
    assert track(still(15) + [(0.5 + 0.04 * i, 0.5) for i in range(10)]) == ["swipe_right"]
    assert track(still(15) + [(0.5, 0.5 - 0.04 * i) for i in range(10)]) == ["swipe_up"]


def test_slow_or_diagonal_motion_ignored():
    assert track(still(15, 0.3) + [(0.3 + 0.005 * i, 0.5) for i in range(60)]) == []
    assert track(still(15, 0.3, 0.3) + [(0.3 + 0.03 * i, 0.3 + 0.03 * i) for i in range(10)]) == []


def test_hand_entering_frame_is_not_a_swipe():
    assert track([(0.1 + 0.08 * i, 0.5) for i in range(5)]) == []


def test_cooldown_blocks_double_fire():
    out = track(still(15, 0.2) + [(0.2 + 0.04 * i, 0.5) for i in range(20)])
    assert out == ["swipe_right"]
