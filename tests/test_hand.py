import numpy as np

from conftest import random_rotation
from handtracker import skeleton as sk
from handtracker.config import Config
from handtracker.detector import DetectedHand
from handtracker.hand import HandTracker, normalize_landmarks


def test_normalized_frame(open_hand):
    n = normalize_landmarks(open_hand)
    np.testing.assert_allclose(n[sk.WRIST], 0, atol=1e-12)
    np.testing.assert_allclose(n[sk.MIDDLE_MCP], [0, 1, 0], atol=1e-12)
    assert n[sk.PINKY_MCP, 0] > n[sk.INDEX_MCP, 0]


def test_normalization_ignores_position_size_rotation(fist):
    rng = np.random.default_rng(42)
    base = normalize_landmarks(fist)
    for _ in range(5):
        moved = 2.7 * fist @ random_rotation(rng).T + rng.normal(size=3)
        np.testing.assert_allclose(normalize_landmarks(moved), base, atol=1e-9)


def test_left_hand_maps_onto_right(pointing):
    mirrored = pointing.copy()
    mirrored[:, 0] *= -1
    np.testing.assert_allclose(
        normalize_landmarks(mirrored, geometrically_right=False),
        normalize_landmarks(pointing),
        atol=1e-12,
    )


def _det(wrist_x, label="Right"):
    img = np.zeros((21, 3))
    img[:, 0] = wrist_x
    img[:, 1] = 0.5
    return DetectedHand(img, np.zeros((21, 3)), label, 0.9)


def test_tracker_keeps_ids_when_order_swaps():
    tr = HandTracker(Config())
    a, b = tr.update([_det(0.2), _det(0.8, "Left")], 0, True)
    b2, a2 = tr.update([_det(0.81, "Left"), _det(0.21)], 33, True)
    assert (a2.id, b2.id) == (a.id, b.id)
    assert len(a2.history) == 2


def test_tracker_new_id_after_big_jump_or_timeout():
    cfg = Config()
    tr = HandTracker(cfg)
    (h1,) = tr.update([_det(0.1)], 0, True)
    (h2,) = tr.update([_det(0.9)], 33, True)
    assert h2.id != h1.id
    tr.update([], 33 + cfg.track_max_missing_ms + 1, True)
    (h3,) = tr.update([_det(0.9)], 400, True)
    assert h3.id not in (h1.id, h2.id)


def test_tracker_smoothing_reduces_jitter():
    rng = np.random.default_rng(1)
    tr = HandTracker(Config())
    xs = []
    for i in range(120):
        (hand,) = tr.update([_det(0.5 + rng.normal(scale=0.005))], i * 33, True)
        xs.append(hand.image_pts[0, 0])
    assert np.std(xs[20:]) < 0.005 * 0.6


def test_crossing_hands_keep_ids():
    # Wrists pass each other: by distance alone the IDs would swap.
    tr = HandTracker(Config())
    r, l = tr.update([_det(0.48, "Right"), _det(0.52, "Left")], 0, True)
    r2, l2 = tr.update([_det(0.53, "Right"), _det(0.47, "Left")], 33, True)
    assert (r2.id, l2.id) == (r.id, l.id)
