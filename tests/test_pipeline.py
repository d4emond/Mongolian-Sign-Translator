"""End-to-end frame processing with a fake detector: detect -> track -> features -> gestures."""

import numpy as np

from conftest import pose
from handtracker.config import Config
from handtracker.detector import DetectedHand
from handtracker.gestures import GestureEngine
from handtracker.gestures.rules import RuleClassifier
from handtracker.pipeline import Pipeline
from handtracker.vision.types import DetectedHead

FRAME = np.zeros((48, 64, 3), dtype=np.uint8)


class FakeDetector:
    mode = "skin"
    head = DetectedHead(np.array([0.5, 0.2]), 0.12)
    mask = np.zeros((48, 64), dtype=np.uint8)

    def __init__(self, world=None):
        self.world = world
        self.mirrored_input = True
        self.closed = False

    def detect(self, frame, ts):
        if self.world is None:
            return []
        image = np.full((21, 3), 0.5)
        return [DetectedHand(image_pts=image, world_pts=self.world, handedness="Right", score=0.95)]

    def close(self):
        self.closed = True


def make_pipeline(world):
    cfg = Config(classifier="rules")
    det = FakeDetector(world)
    return Pipeline(cfg, detector=det, engine=GestureEngine(cfg, classifier=RuleClassifier(cfg))), det


def test_empty_frame_gives_empty_result():
    pipe, _ = make_pipeline(None)
    result = pipe.process(FRAME, 0)
    assert result.hands == []
    assert result.feats == {}
    assert result.events == []
    assert result.timestamp_ms == 0
    assert result.head is FakeDetector.head  # reference point and mask come from the detector
    assert result.mask is FakeDetector.mask


def test_held_pose_produces_one_event_and_stable_id():
    pipe, _ = make_pipeline(pose("fist"))
    events, ids = [], set()
    for i in range(20):
        r = pipe.process(FRAME, i * 33)
        events += r.events
        ids |= {h.id for h in r.hands}
        assert set(r.feats) == {h.id for h in r.hands}
    assert [e.name for e in events] == ["fist"]
    assert len(ids) == 1


def test_lost_hand_is_carried_but_not_counted_as_seen():
    pipe, det = make_pipeline(pose("open_palm"))
    assert len(pipe.process(FRAME, 0).seen) == 1
    det.world = None
    result = pipe.process(FRAME, 33)
    assert [h.coasting for h in result.hands] == [True]
    assert result.seen == []
    assert set(result.feats) == {result.hands[0].id}  # still drawable
    assert pipe.process(FRAME, 1000).hands == []


def test_profiler_records_every_stage():
    pipe, _ = make_pipeline(pose("open_palm"))
    pipe.process(FRAME, 0)
    assert {"detect", "track", "features", "gestures"} <= set(pipe.profiler.recent())


def test_set_mirrored_and_close_reach_the_detector():
    pipe, det = make_pipeline(None)
    pipe.set_mirrored(False)
    assert det.mirrored_input is False
    pipe.close()
    assert det.closed
