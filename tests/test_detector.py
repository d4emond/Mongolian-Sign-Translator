"""HandDetector: how many hands, which hand is which, and behaviour on difficult frames."""

import numpy as np
import pytest

from handtracker.detector import HandDetector
from handtracker.vision import SegmentationSettings
from synthetic import NAMED, blank, draw_hand, draw_head, noisy

RIGHT, LEFT = ((380, 420), 2, True), ((900, 420), 5, False)
BLUE = (210, 88, 29)


def scene(*hands):
    frame = draw_head(blank(), (640, 200), 130)
    for center, fingers, right in hands:
        draw_hand(frame, center, 50, NAMED[fingers], right=right)
    return frame


def detect(frame, mirrored=False, **kw):
    return HandDetector(mirrored_input=mirrored, **kw).detect(frame, 0)


def by_side(hands):
    return {h.handedness: h for h in hands}


def test_empty_scene_has_no_hands():
    assert detect(blank()) == []
    assert detect(noisy(blank(), 10)) == []


def test_two_hands_with_correct_sides():
    hands = by_side(detect(noisy(scene(RIGHT, LEFT))))
    assert set(hands) == {"Left", "Right"}
    assert hands["Right"].geometry.finger_count == 2
    assert hands["Left"].geometry.finger_count == 5
    assert hands["Right"].image_pts[0, 0] < 0.5 < hands["Left"].image_pts[0, 0]


def test_mirrored_input_swaps_sides():
    hands = by_side(detect(scene(RIGHT, LEFT)[:, ::-1].copy(), mirrored=True))
    assert hands["Right"].geometry.finger_count == 2
    assert hands["Left"].geometry.finger_count == 5


@pytest.mark.parametrize(("hand", "side"), [(RIGHT, "Right"), (LEFT, "Left")])
def test_single_hand_side(hand, side):
    (found,) = detect(scene(hand))
    assert found.handedness == side


def test_max_hands_keeps_the_largest():
    frame = draw_hand(scene(RIGHT), (950, 420), 75, NAMED[5], right=False)
    (only,) = detect(frame, max_hands=1)
    assert only.geometry.palm_center[0] > 0.5


def test_side_is_kept_while_a_hand_crosses_the_body():
    detector = HandDetector(mirrored_input=False)
    sides = []
    for i, x in enumerate(range(380, 900, 20)):
        sides += [h.handedness for h in detector.detect(scene(((x, 520), 2, True)), i * 33)]
    assert len(sides) >= 24
    assert set(sides) == {"Right"}


def test_a_still_hand_stays_detected():
    detector = HandDetector(mirrored_input=False)
    for i in range(5):
        assert detector.detect(scene(), i * 33) == []
    held = scene(RIGHT)
    assert min(len(detector.detect(held, 165 + i * 33)) for i in range(200)) == 1


def test_glove_colours_decide_the_side():
    settings = SegmentationSettings(mode="glove", glove_left=(60, 200, 200), glove_right=(110, 220, 210))
    detector = HandDetector(settings, mirrored_input=False)
    assert detector.mode == "glove"
    frame = draw_hand(blank(), (900, 400), 55, NAMED[3], color=BLUE, forearm=False)  # blue, image right
    hands = by_side(detector.detect(frame, 0))
    assert set(hands) == {"Right"}
    assert hands["Right"].geometry.finger_count == 3


def test_four_by_three_cameras():
    """The body midline must follow the frame's own shape, also when no background is kept."""
    glove = SegmentationSettings(mode="glove", glove_right=(110, 220, 210))
    frame = draw_hand(blank(640, 480), (380, 280), 36, NAMED[5], color=BLUE, forearm=False)
    (hand,) = detect(frame, settings=glove)
    assert (hand.handedness, hand.geometry.finger_count) == ("Right", 5)
    np.testing.assert_allclose(hand.geometry.palm_center * [640, 480], [380, 280], atol=9)

    bare = draw_hand(blank(640, 480), (380, 280), 36, NAMED[5], right=False)
    (hand,) = detect(bare, settings=SegmentationSettings(use_background=False))
    assert hand.handedness == "Left"  # right of the middle of an unmirrored picture


def test_configure_and_mask_preview():
    detector = HandDetector(mirrored_input=False)
    detector.detect(scene(RIGHT), 0)
    assert detector.mask.shape == (270, 480)
    assert (detector.mask > 0).any()
    detector.configure(SegmentationSettings(process_width=320))
    detector.detect(scene(RIGHT), 33)
    assert detector.mask.shape == (180, 320)
    assert detector.calibrate(blank(color=(110, 150, 205)))


@pytest.mark.parametrize("shape", [(0, 0, 3), (1, 1, 3), (8, 8, 3), (30, 30, 3), (720, 40, 3)])
def test_tiny_frames(shape):
    with HandDetector() as detector:
        assert detector.detect(np.zeros(shape, np.uint8), 0) == []


def test_noise_and_flat_colours_do_not_crash():
    detector = HandDetector()
    rng = np.random.default_rng(0)
    for i in range(12):
        detector.detect(rng.integers(0, 256, (270, 480, 3), dtype=np.uint8), i * 33)
    for color in ((0, 0, 0), (255, 255, 255), (120, 160, 215)):
        detector.detect(blank(480, 270, color), 1000)


def test_same_frames_give_the_same_result():
    frame = noisy(scene(RIGHT, LEFT))
    for a, b in zip(detect(frame), detect(frame), strict=True):
        np.testing.assert_array_equal(a.image_pts, b.image_pts)
        assert a.score == b.score
