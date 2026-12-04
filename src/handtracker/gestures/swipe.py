"""Swipe detection from a hand's recent wrist motion."""

from __future__ import annotations

from .. import skeleton as sk
from ..hand import Hand


class SwipeDetector:
    def __init__(
        self,
        window_ms: int = 350,
        min_distance: float = 0.18,
        axis_ratio: float = 2.0,
        cooldown_ms: int = 800,
    ) -> None:
        self.window_ms = window_ms
        self.min_distance = min_distance
        self.axis_ratio = axis_ratio
        self.cooldown_ms = cooldown_ms
        self._last_fired = -(10**9)

    def update(self, hand: Hand) -> tuple[str, float] | None:
        """Returns (swipe_<dir>, speed) when a swipe completes, in screen directions."""
        t = hand.timestamp_ms
        if t - self._last_fired < self.cooldown_ms:
            return None
        hist = list(hand.history)
        if len(hist) < 3:
            return None
        start = None
        for h in hist:
            if t - h.timestamp_ms <= self.window_ms:
                start = h
                break
        # Need a full window of history, otherwise a hand entering the frame looks like a swipe.
        if start is None or (start is hist[0] and t - hist[0].timestamp_ms < self.window_ms * 0.6):
            return None
        dt = (t - start.timestamp_ms) / 1000.0
        if dt <= 0:
            return None

        dx, dy = hand.image_pts[sk.WRIST, :2] - start.image_pts[sk.WRIST, :2]
        ax, ay = abs(dx), abs(dy)
        if max(ax, ay) < self.min_distance:
            return None
        if ax >= ay * self.axis_ratio:
            direction = "right" if dx > 0 else "left"
        elif ay >= ax * self.axis_ratio:
            direction = "down" if dy > 0 else "up"
        else:
            return None
        self._last_fired = t
        return (f"swipe_{direction}", float(max(ax, ay) / dt))
