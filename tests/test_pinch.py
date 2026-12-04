from types import SimpleNamespace

import pytest

from conftest import hand_obj, pose
from handtracker.config import Config
from handtracker.gestures import GestureEngine
from handtracker.gestures.base import PoseClassifier
from handtracker.gestures.pinch import PinchTracker


def feats(d):
    return SimpleNamespace(pinch={"index": d})


class NoPose(PoseClassifier):
    def classify(self, hand, feats):
        return None


def run(tracker, distances, dt=33):
    out = []
    for i, d in enumerate(distances):
        out.append(tracker.update(hand_obj(pose("open_palm"), ts=i * dt), d))
    return out


def test_press_and_release_with_hysteresis():
    tr = PinchTracker(press=0.30, release=0.40, release_ms=60)
    # hovering between the thresholds after pressing must not release
    got = run(tr, [0.5, 0.29, 0.35, 0.38, 0.33, 0.39, 0.45, 0.45, 0.45])
    assert got == [None, "down", None, None, None, None, None, None, "up"]


def test_hovering_near_press_threshold_does_not_flicker():
    tr = PinchTracker(press=0.30, release=0.40)
    got = run(tr, [0.29, 0.31, 0.29, 0.32, 0.28, 0.31])
    assert got.count("down") == 1
    assert "up" not in got


def test_single_noisy_open_frame_keeps_drag():
    tr = PinchTracker(press=0.30, release=0.40, release_ms=60)
    got = run(tr, [0.2, 0.2, 0.6, 0.2, 0.2])  # one 33 ms spike open
    assert got == ["down", None, None, None, None]
    assert tr.state.down


def test_release_must_exceed_press():
    with pytest.raises(ValueError, match="above the press"):
        PinchTracker(press=0.4, release=0.3)


def test_engine_emits_pinch_events_with_point():
    eng = GestureEngine(Config(), classifier=NoPose())
    got = []
    eng.bus.subscribe(got.append)
    t = 0
    for d in [0.6, 0.2, 0.2, 0.6, 0.6, 0.6]:
        eng.update([hand_obj(pose("open_palm"), ts=t)], {1: feats(d)}, t)
        t += 33
    names = [e.name for e in got if e.kind == "pinch"]
    assert names == ["pinch_down", "pinch_up"]
    assert "point" in got[0].data
    assert eng.pinch(1).down is False


def test_lost_hand_releases_pinch():
    cfg = Config()
    eng = GestureEngine(cfg, classifier=NoPose())
    got = []
    eng.bus.subscribe(got.append)
    eng.update([hand_obj(pose("open_palm"), ts=0)], {1: feats(0.1)}, 0)
    assert eng.pinch(1).down
    t = cfg.track_max_missing_ms + 100
    eng.update([], {}, t)
    ups = [e for e in got if e.name == "pinch_up"]
    assert len(ups) == 1
    assert ups[0].data.get("lost")
    assert ups[0].timestamp_ms == t
    assert eng.pinch(1) is None
