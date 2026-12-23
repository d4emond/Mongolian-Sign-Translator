"""Frame processing shared by the live app, video replay and the benchmark:
detect -> track/smooth -> features -> gestures."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import features
from .config import Config
from .detector import HandDetector
from .features import HandFeatures
from .gestures import GestureEngine, GestureEvent
from .hand import Hand, HandTracker
from .profiler import Profiler
from .vision.flow import small_gray
from .vision.types import DetectedHead


@dataclass
class FrameResult:
    timestamp_ms: int
    hands: list[Hand]
    feats: dict[int, HandFeatures]
    events: list[GestureEvent] = field(default_factory=list)
    head: DetectedHead | None = None  # reference point for where a sign is made
    mask: np.ndarray | None = field(default=None, repr=False)  # segmentation, for the settings preview

    @property
    def seen(self) -> list[Hand]:
        """Hands measured in this frame, without those carried through a brief loss."""
        return [hand for hand in self.hands if not hand.coasting]


class Pipeline:
    def __init__(
        self,
        cfg: Config,
        mirrored: bool = True,
        detector: HandDetector | None = None,
        engine: GestureEngine | None = None,
        profiler: Profiler | None = None,
        *,
        controller: bool = True,
    ) -> None:
        self.cfg = cfg
        self.detector = detector or HandDetector(
            cfg.segmentation, max_hands=cfg.max_hands, mirrored_input=mirrored
        )
        self.tracker = HandTracker(cfg)
        self.engine = engine or GestureEngine(cfg)
        self.controller = controller
        self.profiler = profiler or Profiler()

    def set_mirrored(self, mirrored: bool) -> None:
        self.detector.mirrored_input = mirrored

    def process(self, frame: np.ndarray, timestamp_ms: int) -> FrameResult:
        p = self.profiler
        with p.stage("detect"):
            detections = self.detector.detect(frame, timestamp_ms)
        with p.stage("track"):
            hands = self.tracker.update(
                detections, timestamp_ms, self.detector.mirrored_input, small_gray(frame)
            )
        with p.stage("features"):
            feats = {h.id: features.compute(h, self.cfg) for h in hands}
        result = FrameResult(timestamp_ms, hands, feats, head=self.detector.head, mask=self.detector.mask)
        if self.controller:
            with p.stage("gestures"):
                result.events = self.engine.update(hands, feats, timestamp_ms)
        return result

    def close(self) -> None:
        self.detector.close()
