"""Palm, wrist, fingers, rig and head from drawn outlines."""

import cv2
import numpy as np
import pytest

from handtracker import features as ft
from handtracker import skeleton as sk
from handtracker.config import Config
from handtracker.detector import HandDetector
from handtracker.gestures.rules import RuleClassifier
from handtracker.hand import Hand
from handtracker.vision.contours import name_fingers, outline, valleys
from synthetic import ALL, NAMED, SKIN, blank, draw_hand, draw_head, hand_points, noisy

SIZE = np.array([1280, 720])


def see(fingers=ALL, center=(500, 400), radius=60, angle=0.0, right=True, **kw):
    frame = draw_hand(blank(), center, radius, fingers, angle, right, **kw)
    hands = HandDetector(mirrored_input=False).detect(noisy(frame), 0)
    assert len(hands) == 1
    return hands[0]


@pytest.mark.parametrize("count", range(6))
@pytest.mark.parametrize("angle", [-20, 0, 35, 90])
def test_counts_and_names_fingers(count, angle):
    hand = see(NAMED[count], angle=angle)
    assert hand.geometry.finger_count == count
    assert tuple(hand.geometry.finger_names) == NAMED[count]


@pytest.mark.parametrize("fingers", [("thumb",), ("thumb", "index"), ("thumb", "pinky"), ("index", "pinky")])
def test_other_finger_combinations(fingers):
    assert tuple(see(fingers).geometry.finger_names) == fingers


def test_fingers_held_together_are_counted_by_width():
    frame = draw_hand(blank(), (500, 400), 60, ())
    cv2.rectangle(frame, (446, 230), (554, 380), SKIN, -1)  # a flat hand without gaps
    (flat,) = HandDetector(mirrored_input=False).detect(frame, 0)
    assert flat.geometry.finger_count == 4


@pytest.mark.parametrize("angle", [0, 25, -60])
def test_fingertips_wrist_and_palm_are_where_they_were_drawn(angle):
    geometry = see(angle=angle).geometry
    true = hand_points((500, 400), 60, angle)
    assert np.linalg.norm(geometry.wrist * SIZE - true["wrist"]) < 0.6 * 60
    assert np.linalg.norm(geometry.palm_center * SIZE - [500, 400]) < 0.25 * 60
    for name, tip in zip(geometry.finger_names, geometry.fingertips, strict=True):
        assert np.linalg.norm(tip * SIZE - true[name]) < 0.3 * 60
    up = np.array([np.sin(np.radians(angle)), -np.cos(np.radians(angle))])
    assert float(geometry.axis @ up) > 0.97


@pytest.mark.parametrize("change", [{"radius": 80}, {"angle": 45}, {"center": (700, 350)}])
def test_shape_numbers_do_not_depend_on_size_rotation_or_place(change):
    base, other = see().geometry, see(**change).geometry
    assert other.solidity == pytest.approx(base.solidity, abs=0.06)
    np.testing.assert_allclose(other.extension, base.extension, atol=0.15)
    assert np.abs(other.signature - base.signature).mean() < 0.3


def test_works_without_a_visible_forearm():
    geometry = see(forearm=False).geometry
    assert geometry.finger_count == 5
    assert geometry.axis[1] < -0.9


def test_open_hand_has_valleys_and_low_solidity_and_a_fist_does_not():
    open_hand, fist = see().geometry, see(()).geometry
    assert len(open_hand.valleys) >= 3
    assert len(fist.valleys) == 0
    assert open_hand.solidity < 0.8 < fist.solidity


def test_valleys_survive_degenerate_outlines():
    center = np.array([5.0, 5.0])
    assert len(valleys(np.zeros((3, 2), int), center, 5)) == 0
    crossing = np.array([[0, 0], [10, 10], [0, 10], [10, 0], [5, 5], [0, 0]])
    assert valleys(crossing, center, 5).shape[1] == 2


def test_blobs_too_small_to_read_are_skipped():
    assert outline(np.zeros((50, 50), np.uint8)) is None
    speck = np.zeros((50, 50), np.uint8)
    speck[20:24, 20:24] = 255
    assert outline(speck) is None


def test_naming_follows_the_visible_thumb():
    center, axis = np.zeros(2), np.array([0.0, -1.0])
    thumb_left = [(np.array([-2.0, -1.0]), 2.24), (np.array([-0.9, -2.9]), 3.03)]
    order, names, side = name_fingers(thumb_left, center, axis, thumb_side=1)
    assert names == ["thumb", "index"]
    assert order == [0, 1]
    assert side == -1


def classify(hand):
    tracked = Hand(1, hand.handedness, 1.0, hand.image_pts, hand.world_pts, 0, False)
    cfg = Config()
    feats = ft.compute(tracked, cfg)
    pose = RuleClassifier(cfg).classify(tracked, feats)
    return (pose[0] if pose else None), feats


@pytest.mark.parametrize(
    ("fingers", "pose"),
    [(ALL, "open_palm"), ((), "fist"), (("index",), "point"), (("index", "middle"), "peace")],
)
@pytest.mark.parametrize("right", [True, False])
def test_rig_gives_the_expected_pose(fingers, pose, right):
    name, feats = classify(see(fingers, right=right, center=(400 if right else 900, 400)))
    assert name == pose
    assert {f for f, state in feats.finger_states.items() if state == ft.EXTENDED} == set(fingers)


def test_rig_scale_and_measured_tips():
    hand = see()
    assert hand.image_pts.shape == hand.world_pts.shape == (21, 3)
    assert np.linalg.norm(hand.world_pts[sk.MIDDLE_MCP]) == pytest.approx(0.092)
    for name, tip in zip(hand.geometry.finger_names, hand.geometry.fingertips, strict=True):
        np.testing.assert_allclose(hand.image_pts[sk.FINGERS[name][-1], :2], tip, atol=1e-9)
    np.testing.assert_allclose(hand.image_pts[sk.WRIST, :2], hand.geometry.wrist)


# ---------------------------------------------------------------- head


def head_of(frame):
    detector = HandDetector(mirrored_input=False)
    hands = detector.detect(frame, 0)
    return detector.head, hands


def test_head_is_located_and_not_reported_as_a_hand():
    head, hands = head_of(noisy(draw_head(blank(), (640, 230), 150)))
    assert head.source == "blob"
    assert hands == []
    np.testing.assert_allclose(head.center * SIZE, [640, 230], atol=25)
    assert head.width * 1280 == pytest.approx(150, rel=0.15)


def test_head_falls_back_to_the_frame():
    head, _ = head_of(blank())
    assert (head.source, head.width) == ("frame", 0.15)


def test_head_is_remembered_briefly():
    detector = HandDetector(mirrored_input=False)
    sources = []
    for frame, ts in ((draw_head(blank(), (640, 230), 150), 0), (blank(), 500), (blank(), 3000)):
        detector.detect(frame, ts)
        sources.append(detector.head.source)
    assert sources == ["blob", "memory", "frame"]


def test_a_fist_is_not_a_head():
    head, hands = head_of(noisy(draw_hand(blank(), (640, 260), 60, (), forearm=False)))
    assert head.source == "frame"
    assert len(hands) == 1


def test_hand_touching_the_face_survives():
    detector = HandDetector(mirrored_input=False)
    scene = draw_head(blank(), (640, 230), 150)
    for i in range(5):
        detector.detect(scene, i * 33)
    hands = detector.detect(draw_hand(scene.copy(), (480, 330), 50, NAMED[2], angle=20), 200)
    assert len(hands) == 1
    assert detector.head.source in ("blob", "memory")
    assert np.linalg.norm(hands[0].geometry.palm_center * SIZE - [480, 330]) < 60


def test_head_without_visible_eyes_is_never_a_hand():
    detector = HandDetector(mirrored_input=False)
    scene = noisy(draw_head(blank(), (640, 230), 160, eyes=False))
    sources = []
    for ts in range(0, 2400, 100):
        assert detector.detect(scene, ts) == []
        sources.append(detector.head.source)
    assert sources[0] == "frame"  # not trusted as the reference point yet
    assert sources[-1] == "blob"


def test_a_hand_beside_a_pending_head_is_still_found():
    scene = draw_hand(draw_head(blank(), (640, 230), 160, eyes=False), (360, 450), 55, NAMED[2])
    (hand,) = HandDetector(mirrored_input=False).detect(scene, 0)
    assert hand.handedness == "Right"
    assert hand.geometry.finger_count == 2


@pytest.mark.parametrize("shape", ["fist", "round"])
def test_a_large_moving_fist_is_a_hand(shape):
    detector = HandDetector(mirrored_input=False)
    seen = []
    for i in range(20):
        at = (380 + 25 * i, 260)
        if shape == "fist":
            frame = draw_hand(blank(), at, 80, (), forearm=False)
        else:  # exactly head-shaped, so only its movement tells
            frame = draw_head(blank(), at, 160, neck=False, eyes=False)
        seen.append(len(detector.detect(frame, i * 33)))
        assert detector.head.source == "frame"
    assert seen[3:] == [1] * 17
