"""Stateful pinch tracking: press / release with hysteresis, for clicks and drags.

The pose classifier answers "is this hand pinching right now?" per frame, which
flickers when the fingertips hover near the threshold. This tracker keeps state:
- press when the thumb-index distance drops below `press`,
- release only once it rises above `release` (> press) and stays there for
  `release_ms`, so one noisy frame can't drop a drag.
Distances are thumb-tip to index-tip in palm sizes (features.pinch["index"]).
"""

from __future__ import annotations

from dataclasses import dataclass

from .. import skeleton as sk
from ..hand import Hand


@dataclass
class PinchState:
    down: bool = False
    since_ms: int = 0  # when the current press started
    point: tuple[float, float] = (0.0, 0.0)  # thumb-index midpoint, image coords 0..1
    distance: float = float("inf")


class PinchTracker:
    def __init__(self, press: float = 0.30, release: float = 0.40, release_ms: int = 60) -> None:
        if release <= press:
            raise ValueError("pinch release threshold must be above the press threshold")
        self.press = press
        self.release = release
        self.release_ms = release_ms
        self.state = PinchState()
        self._open_since: int | None = None

    def update(self, hand: Hand, distance: float) -> str | None:
        """Returns "down", "up" or None for this frame."""
        t = hand.timestamp_ms
        s = self.state
        s.distance = distance
        s.point = pinch_point(hand)

        if not s.down:
            if distance < self.press:
                s.down, s.since_ms, self._open_since = True, t, None
                return "down"
            return None

        if distance <= self.release:
            self._open_since = None
            return None
        if self._open_since is None:
            self._open_since = t
        if t - self._open_since >= self.release_ms:
            s.down, self._open_since = False, None
            return "up"
        return None

    def force_release(self) -> bool:
        """Release if pressed (e.g. the hand was lost). Returns True if it was down."""
        was = self.state.down
        self.state.down, self._open_since = False, None
        return was


def pinch_point(hand: Hand) -> tuple[float, float]:
    mid = (hand.image_pts[sk.THUMB_TIP, :2] + hand.image_pts[sk.INDEX_TIP, :2]) / 2.0
    return (float(mid[0]), float(mid[1]))
