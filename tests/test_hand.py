import numpy as np
import pytest

from conftest import make_geometry, random_rotation
from handtracker import skeleton as sk
from handtracker.config import Config
from handtracker.detector import DetectedHand
from handtracker.hand import COAST_MS, HandTracker, mirror_hand, normalize_landmarks, shape_difference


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


# ---------------------------------------------------------------- brief losses


def _seen(x, label="Right", y=0.5, **geometry):
    det = _det(x, label)
    det.image_pts[:, 1] = y
    det.geometry = make_geometry(x, y, **geometry)
    return det


def test_lost_hand_coasts_along_its_motion_then_disappears():
    tr = HandTracker(Config(smoothing=False))
    for i in range(8):
        (hand,) = tr.update([_seen(0.3 + 0.01 * i)], i * 33, True)
        assert not hand.coasting
    last_seen_ms, last_x = 7 * 33, 0.37
    (ghost,) = tr.update([], last_seen_ms + 33, True)
    assert ghost.coasting
    assert ghost.id == hand.id
    assert last_x < ghost.image_pts[0, 0] < last_x + 0.02  # kept moving the same way
    # The measured outline travels with the rig.
    assert ghost.geometry.palm_center[0] - hand.geometry.palm_center[0] == pytest.approx(
        ghost.image_pts[0, 0] - last_x
    )
    assert tr.update([], last_seen_ms + COAST_MS + 1, True) == []


def test_hand_returns_with_the_same_id_after_a_brief_loss():
    cfg = Config()
    tr = HandTracker(cfg)
    (before,) = tr.update([_seen(0.4)], 0, True)
    tr.update([], 100, True)
    tr.update([], 250, True)  # past coasting, still remembered
    (after,) = tr.update([_seen(0.42)], cfg.track_max_missing_ms - 5, True)
    assert after.id == before.id
    assert not after.coasting
    assert tr.update([], 10_000, True) == []
    (new,) = tr.update([_seen(0.42)], 10_033, True)
    assert new.id != before.id


def test_flickering_detection_never_drops_a_frame():
    tr = HandTracker(Config())
    ids, shown = set(), []
    for i in range(60):
        hands = tr.update([] if i % 3 == 2 else [_seen(0.5)], i * 33, True)
        shown.append(len(hands))
        ids |= {h.id for h in hands}
    assert shown == [1] * 60
    assert len(ids) == 1


def test_coasting_follows_optical_flow_when_frames_are_given():
    rng = np.random.default_rng(5)
    texture = rng.integers(0, 255, (240, 320), dtype=np.uint8)
    tr = HandTracker(Config(smoothing=False))
    tr.update([_seen(0.5, radius=0.2)], 0, True, texture)
    (ghost,) = tr.update([], 33, True, np.roll(texture, 8, axis=1))  # everything moved right 8 px
    assert ghost.coasting
    assert ghost.image_pts[0, 0] - 0.5 == pytest.approx(8 / 320, abs=0.004)


def test_jumping_hand_leaves_no_ghost_behind():
    tr = HandTracker(Config())
    tr.update([_seen(0.1)], 0, True)
    hands = tr.update([_seen(0.9)], 33, True)
    assert [h.coasting for h in hands] == [False]
    assert hands[0].handedness == "Right"


# ---------------------------------------------------------------- sides and two hands


def test_side_flicker_does_not_flip_a_hand():
    tr = HandTracker(Config())
    sides = []
    for i in range(30):
        label = "Left" if i in (7, 8, 20) else "Right"
        (hand,) = tr.update([_seen(0.5, label)], i * 33, True)
        sides.append(hand.handedness)
    assert set(sides) == {"Right"}
    for i in range(30, 50):  # a lasting change is accepted
        (hand,) = tr.update([_seen(0.5, "Left")], i * 33, True)
    assert hand.handedness == "Left"


@pytest.mark.parametrize("mirrored", [True, False])
def test_two_hands_never_share_a_side(mirrored):
    tr = HandTracker(Config())
    for i in range(12):
        a, b = tr.update([_seen(0.3, "Right"), _seen(0.7, "Right")], i * 33, mirrored)
        # Mirrored picture: the person's left hand is on the left of the image.
        assert (a.handedness, b.handedness) == (("Left", "Right") if mirrored else ("Right", "Left"))


def test_hands_crossing_at_speed_keep_ids_despite_bad_labels():
    tr = HandTracker(Config())
    ids = []
    for i in range(20):
        right, left = 0.3 + 0.02 * i, 0.7 - 0.02 * i
        labels = ("Left", "Right") if i in (9, 10, 11) else ("Right", "Left")  # wrong while crossing
        hands = tr.update([_seen(right, labels[0], 0.45), _seen(left, labels[1], 0.55)], i * 33, True)
        ids.append([h.id for h in hands])
        assert [h.handedness for h in hands] == ["Right", "Left"]
    assert all(pair == ids[0] for pair in ids)


def test_outline_decides_between_equally_near_hands():
    tr = HandTracker(Config())
    open_hand, fist = tr.update([_seen(0.45, lumps=1.5), _seen(0.55, "Left", lumps=0.1)], 0, True)
    # Both jump to the same distance from either track, with labels that say nothing useful.
    a, b = tr.update([_seen(0.5, "Right", 0.55, lumps=0.1), _seen(0.5, "Right", 0.45, lumps=1.5)], 33, True)
    assert (b.id, a.id) == (open_hand.id, fist.id)


def test_never_more_hands_than_allowed():
    tr = HandTracker(Config(max_hands=2))
    crowd = [_seen(0.1), _seen(0.5, "Left"), _seen(0.9)]
    crowd[1].score = 0.2
    hands = tr.update(crowd, 0, True)
    assert [round(h.image_pts[0, 0], 1) for h in hands] == [0.1, 0.9]


# ---------------------------------------------------------------- outline helpers


def test_shape_difference_and_mirroring():
    small, large = make_geometry(radius=0.05), make_geometry(radius=0.1)
    assert shape_difference(small, small) == 0
    assert 0 < shape_difference(small, large) < 1
    tr = HandTracker(Config())
    (hand,) = tr.update([_seen(0.2)], 0, True)
    flipped = mirror_hand(hand)
    assert flipped.image_pts[0, 0] == pytest.approx(0.8)
    assert flipped.geometry.palm_center[0] == pytest.approx(0.8)
    assert hand.geometry.palm_center[0] == pytest.approx(0.2)  # the original is untouched
    back = mirror_hand(flipped)
    np.testing.assert_allclose(back.geometry.contour, hand.geometry.contour)
    np.testing.assert_allclose(back.geometry.signature, hand.geometry.signature)
