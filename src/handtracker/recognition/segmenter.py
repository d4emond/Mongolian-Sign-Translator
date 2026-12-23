"""Cuts continuous video into separate movements.

A movement starts when a hand is seen in signing space and ends when the hands have been lowered or
gone for `gap_ms`. Time spent only predicting a lost hand does not extend it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .features import SLOT_WIDTH, seen

GAP_MS = 300
MIN_FRAMES = 6
MAX_MS = 5000


@dataclass
class Segment:
    frames: np.ndarray  # (T, WIDTH)
    extras: list[Any] = field(default_factory=list)  # one item per frame, e.g. points for playback
    start_ms: int = 0
    end_ms: int = 0

    @property
    def fps(self) -> float:
        span = self.end_ms - self.start_ms
        return (len(self.frames) - 1) * 1000.0 / span if span > 0 and len(self.frames) > 1 else 30.0


class Segmenter:
    def __init__(self, gap_ms: int = GAP_MS, min_frames: int = MIN_FRAMES, max_ms: int = MAX_MS) -> None:
        self.gap_ms, self.min_frames, self.max_ms = gap_ms, min_frames, max_ms
        self.reset()

    def reset(self) -> None:
        """Forget the movement in progress."""
        self._rows: list[tuple[int, np.ndarray, Any]] = []
        self._last_seen_ms = 0

    @property
    def capturing(self) -> bool:
        return bool(self._rows)

    def update(self, ts: int, vector: np.ndarray | None, extra: Any = None) -> Segment | None:
        """Add one frame. Returns the finished movement when this frame ends one."""
        if vector is not None and (self._rows or seen(vector)):
            self._rows.append((ts, vector, extra))
            if seen(vector):
                self._last_seen_ms = ts
            if ts - self._rows[0][0] >= self.max_ms:
                return self._finish()
        if self._rows and ts - self._last_seen_ms >= self.gap_ms:
            return self._finish()
        return None

    def flush(self) -> Segment | None:
        """End the movement now, e.g. at the end of a video file."""
        return self._finish() if self._rows else None

    def _finish(self) -> Segment | None:
        rows = [row for row in self._rows if row[0] <= self._last_seen_ms]  # drop predicted tail
        self.reset()
        if len(rows) < self.min_frames:
            return None
        frames = np.stack([vector for _, vector, _ in rows])
        for start in (0, SLOT_WIDTH):  # a hand predicted in the middle of a sign was still there
            frames[:, start] = (frames[:, start] > 0).astype(float)
        return Segment(frames, [extra for _, _, extra in rows], rows[0][0], rows[-1][0])
