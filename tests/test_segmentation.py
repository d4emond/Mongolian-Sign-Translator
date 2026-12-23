"""Colour masks, background handling, glove mode and calibration on drawn pictures."""

import cv2
import numpy as np
import pytest

from handtracker.vision import SegmentationSettings
from handtracker.vision.segmentation import HandSegmenter, clean, components, skin_mask
from synthetic import NAMED, SKIN, blank, draw_hand, noisy


@pytest.mark.parametrize("skin", [SKIN, (100, 130, 180), (70, 95, 140), (170, 195, 235)])
def test_skin_tones_are_found_and_wall_is_not(skin):
    frame = blank(320, 240)
    cv2.circle(frame, (160, 120), 50, skin, -1)
    mask = skin_mask(frame, SegmentationSettings())
    assert mask[120, 160] == 255
    assert mask[10, 10] == 0


def test_sensitivity_widens_the_ranges():
    frame = noisy(draw_hand(blank(480, 270), (240, 130), 25, color=(60, 80, 115)), 12)
    counts = [int((skin_mask(frame, SegmentationSettings(sensitivity=v)) > 0).sum()) for v in (0, 0.5, 1)]
    assert counts[0] <= counts[1] <= counts[2]
    assert counts[0] < counts[2]


def test_clean_drops_speckles_and_fills_small_holes_only():
    mask = np.zeros((200, 200), np.uint8)
    cv2.circle(mask, (100, 100), 60, 255, -1)
    cv2.circle(mask, (115, 100), 5, 0, -1)
    cv2.circle(mask, (75, 100), 22, 0, -1)
    mask[10, 10] = 255
    out = clean(mask, 5)
    assert out[10, 10] == 0
    assert out[100, 115] == 255
    assert out[100, 75] == 0


def test_components_respect_area_limits_and_order():
    mask = np.zeros((100, 100), np.uint8)
    mask[5:15, 5:15] = 255
    mask[40:80, 40:80] = 255
    mask[90:92, 90:92] = 255
    blobs = components(mask, 0.005, 0.5)
    assert [int((b > 0).sum()) for b in blobs] == [1600, 100]
    assert [int((b > 0).sum()) for b in components(mask, 0.005, 0.05)] == [100]


def hand_pixels(segmenter, frame, ts):
    seg = segmenter.split(frame, ts)
    segmenter.learn(seg, seg.hands)
    return int((seg.hands > 0).sum())


def test_a_hand_held_still_is_never_absorbed():
    segmenter = HandSegmenter()
    for i in range(10):
        assert hand_pixels(segmenter, blank(), i * 33) == 0
    frame = draw_hand(blank(), (640, 400), 60)
    sizes = [hand_pixels(segmenter, frame, 330 + i * 33) for i in range(300)]  # ten seconds
    assert min(sizes) > 0.95 * max(sizes) > 0


def test_still_skin_coloured_furniture_is_ignored_after_the_grace_time():
    scene = blank()
    cv2.rectangle(scene, (100, 300), (300, 600), SKIN, -1)
    segmenter = HandSegmenter()
    assert hand_pixels(segmenter, scene, 0) > 0
    for i in range(1, 20):
        size = hand_pixels(segmenter, noisy(scene, 3, seed=i), i * 170)
    assert size == 0
    seg = segmenter.split(draw_hand(scene.copy(), (800, 400), 60), 3400)
    blobs = components(seg.hands, 0.004, 0.35)
    assert len(blobs) == 1
    assert np.nonzero(blobs[0])[1].min() > 200  # the hand, not the furniture


def test_background_can_be_switched_off():
    scene = blank()
    cv2.rectangle(scene, (100, 300), (300, 600), SKIN, -1)
    segmenter = HandSegmenter(SegmentationSettings(use_background=False))
    assert all(hand_pixels(segmenter, scene, i * 170) > 0 for i in range(25))


def test_light_change_restarts_the_background():
    segmenter = HandSegmenter()
    hand_pixels(segmenter, blank(), 0)
    brighter = np.clip(blank().astype(int) + 60, 0, 255).astype(np.uint8)
    assert hand_pixels(segmenter, brighter, 33) == 0
    assert np.allclose(segmenter.background.mean, brighter[0, 0], atol=1)


def test_glove_calibration_and_masks():
    green, blue = (60, 200, 40), (210, 90, 20)
    segmenter = HandSegmenter(SegmentationSettings(mode="glove"))
    assert segmenter.calibrate(blank(color=green), "glove_left")
    assert segmenter.calibrate(blank(color=blue), "glove_right")
    frame = draw_hand(blank(), (400, 400), 60, NAMED[2], color=blue, forearm=False)
    draw_hand(frame, (900, 400), 60, NAMED[5], right=False, color=green, forearm=False)
    seg = segmenter.split(frame, 0)
    assert set(seg.gloves) == {"Left", "Right"}
    assert np.nonzero(seg.gloves["Right"])[1].max() < 240 < np.nonzero(seg.gloves["Left"])[1].min()
    assert not segmenter.calibrate(blank(color=(128, 128, 128)), "glove_left")  # grey has no hue
    with pytest.raises(ValueError, match="target"):
        segmenter.calibrate(frame, "hat")


def test_skin_calibration_adapts_to_an_unusual_tone():
    tone = (100, 175, 165)  # greenish light: outside the default ranges
    frame = noisy(blank(color=tone), 4)
    segmenter = HandSegmenter()
    assert (skin_mask(frame, segmenter.settings) > 0).mean() < 0.1
    assert segmenter.calibrate(frame)
    assert (skin_mask(frame, segmenter.settings) > 0).mean() > 0.8
    assert (skin_mask(blank(), segmenter.settings) > 0).mean() == 0
    assert not segmenter.calibrate(blank(color=(10, 10, 10)))


@pytest.mark.parametrize("shape", [(0, 0, 3), (1, 1, 3), (10, 400, 3)])
def test_tiny_frames_give_nothing(shape):
    segmenter = HandSegmenter()
    assert segmenter.split(np.zeros(shape, np.uint8), 0) is None
    assert not segmenter.calibrate(np.zeros(shape, np.uint8))
