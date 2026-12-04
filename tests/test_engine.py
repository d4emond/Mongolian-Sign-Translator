from collections import deque

from conftest import hand_obj, pose
from handtracker.config import Config
from handtracker.gestures import GestureEngine
from handtracker.gestures.base import PoseClassifier


class Scripted(PoseClassifier):
    name = "scripted"

    def __init__(self):
        self.label = None

    def classify(self, hand, feats):
        return (self.label, 0.9) if self.label else None


def test_engine_publishes_pose_and_hold_events():
    cfg = Config()
    clf = Scripted()
    eng = GestureEngine(cfg, classifier=clf)
    got = []
    eng.bus.subscribe(got.append)
    hist = deque(maxlen=30)
    clf.label = "fist"
    for i in range(40):
        h = hand_obj(pose("fist"), ts=i * 33, history=hist)
        hist.append(h)
        eng.update([h], {1: None}, i * 33)
    names = [e.name for e in got]
    assert names == ["fist", "fist_hold"]
    assert eng.pose(1) == "fist"
    assert got[0].confidence == 0.9


def test_brief_dropout_keeps_state():
    cfg = Config()
    clf = Scripted()
    eng = GestureEngine(cfg, classifier=clf)
    got = []
    eng.bus.subscribe(got.append)
    clf.label = "peace"
    t = 0
    for _i in range(10):
        eng.update([hand_obj(pose("peace"), ts=t)], {1: None}, t)
        t += 33
    eng.update([], {}, t)
    t += 33  # one missed frame
    for _i in range(10):
        eng.update([hand_obj(pose("peace"), ts=t)], {1: None}, t)
        t += 33
    assert [e.name for e in got] == ["peace"]


def test_listener_error_does_not_break_engine(caplog):
    clf = Scripted()
    clf.label = "ok"
    eng = GestureEngine(Config(), classifier=clf)
    eng.bus.subscribe(lambda e: 1 / 0)
    got = []
    eng.bus.subscribe(got.append)
    for i in range(10):
        eng.update([hand_obj(pose("ok"), ts=i * 33)], {1: None}, i * 33)
    assert [e.name for e in got] == ["ok"]
    assert any("failed on ok" in r.getMessage() and r.exc_info for r in caplog.records)
