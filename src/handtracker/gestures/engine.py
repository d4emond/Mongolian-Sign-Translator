from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any

from ..config import Config
from ..features import HandFeatures
from ..hand import Hand
from .base import PoseClassifier
from .debounce import PoseDebouncer
from .events import PINCH, POSE, POSE_HOLD, SWIPE, EventBus, GestureEvent
from .pinch import PinchState, PinchTracker
from .rules import RuleClassifier
from .swipe import SwipeDetector

log = logging.getLogger(__name__)


def make_classifier(cfg: Config) -> PoseClassifier:
    """Pick the pose classifier from cfg.classifier: rules | ml | auto."""
    if cfg.classifier == "rules":
        return RuleClassifier(cfg)
    if cfg.classifier == "ml" or (cfg.classifier == "auto" and cfg.classifier_path.exists()):
        from .ml import MLClassifier

        try:
            return MLClassifier(cfg.classifier_path, cfg.ml_min_confidence)
        except Exception as e:
            if cfg.classifier == "ml":
                raise
            log.warning("couldn't load %s (%s); using rules", cfg.classifier_path, e)
    return RuleClassifier(cfg)


class _HandState:
    def __init__(self, cfg: Config) -> None:
        self.debouncer = PoseDebouncer(cfg.pose_hold_ms, cfg.pose_long_hold_ms, cfg.pose_refire_cooldown_ms)
        self.swipe = SwipeDetector(
            cfg.swipe_window_ms, cfg.swipe_min_distance, cfg.swipe_axis_ratio, cfg.swipe_cooldown_ms
        )
        self.pinch = PinchTracker(cfg.pinch_press, cfg.pinch_release, cfg.pinch_release_ms)
        self.hand: Hand | None = None
        self.raw: str | None = None
        self.confidence = 0.0
        self.last_seen_ms = 0


class GestureEngine:
    def __init__(
        self, cfg: Config, classifier: PoseClassifier | None = None, bus: EventBus | None = None
    ) -> None:
        self.cfg = cfg
        self.classifier = classifier or make_classifier(cfg)
        self.bus = bus or EventBus()
        self._states: dict[int, _HandState] = {}

    def pose(self, hand_id: int) -> str | None:
        """The hand's current debounced pose."""
        st = self._states.get(hand_id)
        return st.debouncer.active if st else None

    def pinch(self, hand_id: int) -> PinchState | None:
        """The hand's pinch state (down, point, distance), for drags and cursors."""
        st = self._states.get(hand_id)
        return st.pinch.state if st else None

    def update(
        self, hands: list[Hand], feats: dict[int, HandFeatures], timestamp_ms: int
    ) -> list[GestureEvent]:
        events: list[GestureEvent] = []
        for hand in hands:
            st = self._states.setdefault(hand.id, _HandState(self.cfg))
            st.last_seen_ms = timestamp_ms
            st.hand = hand
            pred = self.classifier.classify(hand, feats[hand.id])
            st.raw, st.confidence = pred if pred else (None, 0.0)

            for kind, label in st.debouncer.update(st.raw, hand.timestamp_ms):
                if kind == "start":
                    events.append(self._event(label, POSE, hand, st.confidence))
                elif kind == "hold":
                    events.append(self._event(f"{label}_hold", POSE_HOLD, hand, st.confidence))

            f = feats.get(hand.id)
            if f is not None:
                edge = st.pinch.update(hand, f.pinch["index"])
                if edge:
                    events.append(self._pinch_event(edge, hand, st.pinch.state))

            swipe = st.swipe.update(hand)
            if swipe:
                events.append(self._event(swipe[0], SWIPE, hand, 1.0, {"speed": swipe[1]}))

        # Keep state through brief dropouts (same grace period as the tracker), so a
        # one-frame miss doesn't reset debouncing and re-fire the pose.
        # A lost hand always releases its pinch, so a drag can't stay stuck down.
        for hid in [
            hid
            for hid, st in self._states.items()
            if timestamp_ms - st.last_seen_ms > self.cfg.track_max_missing_ms
        ]:
            st = self._states.pop(hid)
            if st.pinch.force_release() and st.hand is not None:
                events.append(self._pinch_event("up", st.hand, st.pinch.state, timestamp_ms, lost=True))

        for ev in events:
            self.bus.publish(ev)
        return events

    @classmethod
    def _pinch_event(
        cls, edge: str, hand: Hand, state: PinchState, t: int | None = None, lost: bool = False
    ) -> GestureEvent:
        data: dict[str, Any] = {"point": state.point, "distance": state.distance}
        if lost:
            data["lost"] = True
        ev = cls._event(f"pinch_{edge}", PINCH, hand, 1.0, data)
        return replace(ev, timestamp_ms=t) if t is not None else ev

    @staticmethod
    def _event(
        name: str, kind: str, hand: Hand, conf: float, data: dict[str, Any] | None = None
    ) -> GestureEvent:
        return GestureEvent(
            name=name,
            kind=kind,
            hand_id=hand.id,
            handedness=hand.handedness,
            timestamp_ms=hand.timestamp_ms,
            confidence=conf,
            data=data or {},
        )
