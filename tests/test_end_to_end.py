"""The whole chain on drawn frames: pixels -> mask -> contour -> rig -> tracking -> features -> DTW.

Every other test feeds one step with prepared input. Here nothing is faked: the detector sees images,
examples are saved to disk as JSON, and a later performance (other place, speed and noise) is matched
against them. The drawings are far easier than real hands, so this proves the wiring, not real accuracy.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from handtracker.config import Config
from handtracker.pipeline import Pipeline
from handtracker.recognition.features import frame_vector
from handtracker.recognition.matcher import Matcher
from handtracker.recognition.segmenter import Segmenter
from handtracker.recognition.templates import TemplateStore
from synthetic import blank, draw_hand, draw_head

WIDTH, HEIGHT = 640, 480
STEP_MS = 33
ALL = ("thumb", "index", "middle", "ring", "pinky")

# Sign -> (extended fingers, path of the palm centre over time in pixels).
SIGNS = {
    "нэг": (("index",), lambda t: (200, 330 - 90 * t)),
    "тав": (ALL, lambda t: (200, 330 - 90 * t)),
    "баяртай": (ALL, lambda t: (200 + 60 * np.sin(2 * np.pi * 2 * t), 260)),
}


def perform(sign, frames=26, dx=0, dy=0, noise=0.0, seed=0):
    """Frames of one signed word, then an empty scene long enough to end the sign."""
    rng = np.random.default_rng(seed)
    fingers, path = SIGNS[sign]
    for i in range(frames + 16):
        frame = blank(WIDTH, HEIGHT)
        draw_head(frame, (WIDTH // 2, 120), 90)
        if i < frames:
            x, y = path(i / (frames - 1))
            draw_hand(frame, (int(x + dx), int(y + dy)), 34, fingers=fingers)
        if noise:
            frame = np.clip(frame + rng.normal(0, noise, frame.shape), 0, 255).astype(np.uint8)
        yield frame


def segments(clips):
    """Run clips back to back through one live pipeline and return the signs it cut out."""
    pipeline = Pipeline(Config(classifier="rules"), mirrored=False, controller=False)
    segmenter = Segmenter()
    found, ts = [], 0
    # An empty scene first, as when the studio starts before anyone signs.
    warmup = [blank(WIDTH, HEIGHT) for _ in range(10)]
    for clip in [warmup, *clips]:
        for frame in clip:
            result = pipeline.process(frame, ts)
            segment = segmenter.update(ts, frame_vector(result, WIDTH / HEIGHT))
            if segment is not None:
                found.append(segment)
            ts += STEP_MS
    pipeline.close()
    return found


def test_drawn_signs_are_recorded_and_recognized(tmp_path):
    names = list(SIGNS)
    recorded = segments([perform(name) for name in names])
    assert len(recorded) == len(names)

    store = TemplateStore(tmp_path)
    for name, segment in zip(names, recorded, strict=True):
        store.add(name, "day1", segment.frames, segment.fps)

    # A fresh start reads the examples back from disk.
    reloaded = TemplateStore(tmp_path)
    reloaded.load()
    matcher = Matcher(reloaded)

    again = segments([perform(name, frames=34, dx=14, dy=-10, noise=4.0, seed=3) for name in names])
    assert len(again) == len(names)
    for name, segment in zip(names, again, strict=True):
        matches = matcher.match(segment.frames)
        assert matches[0].label == name, [(m.label, round(m.distance, 3)) for m in matches]
        assert matches[0].accepted


def test_the_same_frames_always_give_the_same_numbers():
    first, second = (segments([perform("баяртай", noise=5.0, seed=1)]) for _ in range(2))
    assert len(first) == len(second) == 1
    np.testing.assert_array_equal(first[0].frames, second[0].frames)


@pytest.mark.parametrize("mirrored", [False, True])
def test_both_drawn_palms_face_the_camera_with_the_right_labels(mirrored):
    pipeline = Pipeline(Config(classifier="rules"), mirrored=mirrored, controller=False)
    for i in range(6):
        frame = blank(WIDTH, HEIGHT)
        draw_head(frame, (WIDTH // 2, 120), 90)
        draw_hand(frame, (180, 300), 34)  # the signer's right hand is on the left of the picture
        draw_hand(frame, (460, 300), 34, right=False)
        result = pipeline.process(cv2.flip(frame, 1) if mirrored else frame, i * STEP_MS)
    found = {h.handedness: (h.image_pts[0, 0] < 0.5, result.feats[h.id].palm_facing) for h in result.hands}
    assert found == {"Right": (not mirrored, "camera"), "Left": (mirrored, "camera")}
    assert all(result.feats[h.id].extended_count == 5 for h in result.hands)
