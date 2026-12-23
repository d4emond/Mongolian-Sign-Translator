import numpy as np
import pytest

from conftest import random_rotation
from handtracker import features as ft
from handtracker import skeleton as sk
from handtracker.config import Config
from handtracker.hand import Hand


def _hand(world, handedness="Right", mirrored=False):
    return Hand(
        id=1,
        handedness=handedness,
        score=1.0,
        image_pts=np.zeros((21, 3)),
        world_pts=world,
        timestamp_ms=0,
        mirrored=mirrored,
    )


def test_straight_finger_has_zero_flexion(open_hand):
    angles = ft.flexion_angles(open_hand)
    # PIP and DIP of the four fingers are perfectly straight in the synthetic hand.
    for f in range(1, 5):
        assert angles[3 * f + 1] == pytest.approx(0.0, abs=1e-6)
        assert angles[3 * f + 2] == pytest.approx(0.0, abs=1e-6)


def test_right_angle_bend():
    pts = np.zeros((21, 3))
    # wrist -> index MCP straight up, then a 90 degree turn at the MCP.
    pts[sk.INDEX_MCP] = [0, -1, 0]
    pts[sk.INDEX_PIP] = [1, -1, 0]
    angles = ft.flexion_angles(pts)
    assert angles[3] == pytest.approx(90.0)


def test_open_hand_all_extended(open_hand):
    states = ft.finger_states(ft.flexion_angles(open_hand), Config())
    assert set(states.values()) == {ft.EXTENDED}


def test_fist_all_curled(fist):
    states = ft.finger_states(ft.flexion_angles(fist), Config())
    assert set(states.values()) == {ft.CURLED}


def test_pointing(pointing):
    states = ft.finger_states(ft.flexion_angles(pointing), Config())
    assert states["index"] == ft.EXTENDED
    assert all(states[f] == ft.CURLED for f in ("thumb", "middle", "ring", "pinky"))


def test_angles_rotation_invariant(fist):
    rng = np.random.default_rng(0)
    rotated = fist @ random_rotation(rng).T
    np.testing.assert_allclose(ft.flexion_angles(rotated), ft.flexion_angles(fist), atol=1e-8)


def test_palm_facing_camera_and_away(open_hand):
    # The thumb is on the left of the picture: the palm of a left hand or the back of a right one.
    assert ft.palm_facing(ft.palm_normal(open_hand, False)) == "camera"
    assert ft.palm_facing(ft.palm_normal(open_hand, True)) == "away"
    # Spin 180 degrees around the vertical axis: the other side of the same hand.
    spin = np.diag([-1.0, 1.0, -1.0])
    assert ft.palm_facing(ft.palm_normal(open_hand @ spin.T, False)) == "away"


def test_palm_facing_in_a_mirrored_frame(open_hand):
    # A mirrored frame shows the palm of a real right hand with its thumb on the left.
    hand = _hand(open_hand, handedness="Right", mirrored=True)
    assert not hand.geometrically_right
    assert ft.compute(hand, Config()).palm_facing == "camera"


def test_pinch_small_when_tips_touch(open_hand):
    pts = open_hand.copy()
    pts[sk.THUMB_TIP] = pts[sk.INDEX_TIP]
    assert ft.pinch_distances(pts)["index"] == pytest.approx(0.0)
    assert ft.pinch_distances(open_hand)["index"] > 0.5


def test_feature_vector_size(open_hand):
    assert ft.vector(_hand(open_hand)).shape == (ft.FEATURE_VECTOR_SIZE,)
