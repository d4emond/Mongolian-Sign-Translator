"""HandDetector scheduling and result conversion, with fake MediaPipe landmarkers."""

from types import SimpleNamespace

import numpy as np
import pytest

from handtracker.detector import HandDetector, to_detected_hands


def _pt(x, y, z=0.0):
    return SimpleNamespace(x=x, y=y, z=z)


def _result(n_hands, label="Right"):
    lms = [[_pt(0.1 * i, 0.2) for _ in range(21)] for i in range(n_hands)]
    world = [[_pt(0.0, 0.0, 0.01) for _ in range(21)] for _ in range(n_hands)]
    handed = [[SimpleNamespace(category_name=label, score=0.9)] for _ in range(n_hands)]
    return SimpleNamespace(hand_landmarks=lms, hand_world_landmarks=world, handedness=handed)


class FakeLandmarker:
    def __init__(self, num_hands, script):
        self.num_hands, self.script, self.calls, self.closed = num_hands, script, 0, False

    def detect_for_video(self, image, ts):
        self.calls += 1
        return _result(self.script(self.num_hands))

    def close(self):
        self.closed = True


def make_detector(max_hands=2, scan_interval=3, visible=1):
    made = {}

    def factory(n):
        made[n] = FakeLandmarker(n, lambda cap: min(cap, visible))
        return made[n]

    det = HandDetector(
        "missing.task", max_hands=max_hands, scan_interval=scan_interval, landmarker_factory=factory
    )
    return det, made


FRAME = np.zeros((48, 64, 3), dtype=np.uint8)


def test_conversion_shapes_and_scores():
    hands = to_detected_hands(_result(2), mirrored_input=True)
    assert len(hands) == 2
    assert hands[0].image_pts.shape == (21, 3)
    assert hands[0].world_pts.dtype == np.float64
    assert hands[1].image_pts[0, 0] == pytest.approx(0.1)
    assert hands[0].handedness == "Right"
    assert hands[0].score == pytest.approx(0.9)


@pytest.mark.parametrize(("raw", "expected"), [("Right", "Left"), ("Left", "Right")])
def test_unmirrored_input_swaps_handedness(raw, expected):
    assert to_detected_hands(_result(1, raw), mirrored_input=False)[0].handedness == expected


def test_missing_model_raises_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"download_model\.sh"):
        HandDetector(tmp_path / "nope.task")


def test_single_hand_mode_uses_only_one_landmarker():
    det, made = make_detector(max_hands=1)
    for t in range(5):
        det.detect(FRAME, t)
    assert set(made) == {1}
    assert made[1].calls == 5
    assert det.mode == "single"


def test_multi_landmarker_only_scans_periodically_with_one_hand():
    det, made = make_detector(scan_interval=3, visible=1)
    for t in range(9):
        det.detect(FRAME, t)
    assert made[2].calls == 3  # frames 0, 3, 6
    assert made[1].calls == 6
    assert det.mode == "single"


def test_multi_landmarker_runs_every_frame_while_two_hands_visible():
    det, made = make_detector(scan_interval=5, visible=2)
    for t in range(6):
        det.detect(FRAME, t)
    assert made[2].calls == 6
    assert made[1].calls == 0
    assert det.mode == "multi"


def test_context_manager_closes_landmarkers():
    det, made = make_detector()
    with det:
        pass
    assert made[1].closed
    assert made[2].closed
