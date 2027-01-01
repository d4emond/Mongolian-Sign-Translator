"""Rule-based head locator: the reference point that sign locations are measured from.

A head is a skin-coloured blob in the upper part of the frame that is about as wide as tall, fills an
ellipse well, stays where it is, and has dark spots (eyes, brows) on both sides of its upper half. These are
fixed rules, not a face model, and they fail with covered faces, strong shadows or profile views. Then
the last position is reused for a while, and finally an assumed position in the frame.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .segmentation import components
from .types import DetectedHead

FRAME_HEAD = DetectedHead(np.array([0.5, 0.3]), 0.15, 0.0, "frame")
HOLD_MS = 1500  # keep using a head that is no longer visible for this long
STILL_MS = 1500  # without visible eyes, a blob must rest this long to count as a head
MOVED = 0.25  # of its width: a blob that shifts further than this is not resting
ASPECT = 1.35  # face height / width
MIN_WIDTH, MAX_WIDTH = 0.05, 0.45  # of the frame width


@dataclass
class _Ellipse:
    x: float
    y: float
    width: float  # pixels
    score: float

    @property
    def axes(self) -> tuple[float, float]:
        return self.width / 2, self.width * ASPECT / 2


def _row_width(mask: np.ndarray) -> tuple[float, float, int]:
    """Width and centre of the upper part of a blob (above any neck and shoulders), and its top row."""
    rows = np.flatnonzero(mask.any(axis=1))
    top, bottom = int(rows[0]), int(rows[-1])
    widths = (mask > 0).sum(axis=1)
    upper = np.arange(top, top + max(3, int(0.6 * (bottom - top + 1))))
    row = int(upper[np.argmax(widths[upper])])
    xs = np.flatnonzero(mask[row])
    return float(np.percentile(widths[upper], 90)), (int(xs[0]) + int(xs[-1])) / 2, top


def _eyes(gray: np.ndarray, e: _Ellipse) -> bool:
    """Dark spots on both sides of the upper half of the ellipse."""
    a, b = e.axes
    x0, x1 = int(e.x - 0.75 * a), int(e.x + 0.75 * a)
    y0, y1 = int(e.y - 0.55 * b), int(e.y + 0.1 * b)
    x0, y0 = max(x0, 0), max(y0, 0)
    band = gray[y0:y1, x0:x1]
    if band.shape[0] < 4 or band.shape[1] < 8:
        return False
    dark = band < 0.72 * float(np.median(band))
    half = band.shape[1] // 2
    shares = (float(dark[:, :half].mean()), float(dark[:, half:].mean()))
    return min(shares) > 0.015 and max(shares) < 0.45


class HeadLocator:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._head: _Ellipse | None = None
        self._seen_ms = 0
        self._resting: tuple[float, float, int] | None = None  # x, y, since
        self._moved_ms: int | None = None
        self.pending: _Ellipse | None = None  # probably a head, still being watched

    def update(self, skin: np.ndarray, bgr: np.ndarray, ts: int) -> DetectedHead:
        h, w = skin.shape
        found = self._find(skin, bgr, ts)
        if found is not None:
            old = self._head
            if old is not None and abs(old.x - found.x) < 0.5 * old.width:
                found = _Ellipse(  # settle: heads do not jump
                    0.7 * old.x + 0.3 * found.x,
                    0.7 * old.y + 0.3 * found.y,
                    0.85 * old.width + 0.15 * found.width,
                    found.score,
                )
            self._head, self._seen_ms = found, ts
            return self._result(found, w, h, "blob")
        if self._head is not None:
            if self._covered(skin, self._head) > 0.7:
                self._seen_ms = ts  # still skin there: a hand is touching the face
            if ts - self._seen_ms <= HOLD_MS:
                return self._result(self._head, w, h, "memory")
            self._head = None
        return DetectedHead(FRAME_HEAD.center.copy(), FRAME_HEAD.width, 0.0, "frame")

    @staticmethod
    def _result(e: _Ellipse, w: int, h: int, source: str) -> DetectedHead:
        return DetectedHead(np.array([e.x / w, e.y / h]), e.width / w, e.score, source)

    @staticmethod
    def _covered(skin: np.ndarray, e: _Ellipse) -> float:
        area = np.zeros(skin.shape, np.uint8)
        a, b = e.axes
        cv2.ellipse(area, (round(e.x), round(e.y)), (round(0.8 * a), round(0.8 * b)), 0, 0, 360, 255, -1)
        return float((skin[area > 0] > 0).mean()) if area.any() else 0.0

    def _find(self, skin: np.ndarray, bgr: np.ndarray, ts: int) -> _Ellipse | None:
        h, w = skin.shape
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        best: _Ellipse | None = None
        plain: _Ellipse | None = None
        for blob in components(skin, 0.004, 0.3)[:6]:
            e = self._fit(blob, w, h)
            if e is None:
                continue
            if _eyes(gray, e):
                if best is None or e.score * e.width > best.score * best.width:
                    best = e
            elif plain is None or e.width > plain.width:
                plain = e
        if best is not None:
            self._resting = self.pending = None
            return best
        return self._rested(plain, ts, w)

    def _continues(self, e: _Ellipse | None) -> bool:
        """The same head as before, with the eyes hidden or blurred for now."""
        old = self._head
        if e is None or old is None:
            return False
        near = np.hypot(old.x - e.x, old.y - e.y) < 0.5 * old.width
        return bool(near and 0.7 < e.width / old.width < 1.4)

    def _rested(self, e: _Ellipse | None, ts: int, frame_width: int) -> _Ellipse | None:
        """A head without visible eyes: accepted only after resting in one place.

        Until then it is `pending`: not a reference point yet, but not a hand either. A blob that moves
        is a hand, so it stops being pending until it has rested again.
        """
        self.pending = None
        if e is None or self._head is not None:
            self._resting = None
            return e if self._continues(e) else None
        if self._resting is None:
            self._resting = (e.x, e.y, ts)
        elif np.hypot(self._resting[0] - e.x, self._resting[1] - e.y) > MOVED * e.width:
            self._resting, self._moved_ms = (e.x, e.y, ts), ts
        if e.width <= 0.1 * frame_width or e.score <= 0.9:
            return None
        if ts - self._resting[2] >= STILL_MS:
            return e
        if self._moved_ms is None or ts - self._moved_ms >= STILL_MS:
            self.pending = e
        return None

    def _fit(self, blob: np.ndarray, w: int, h: int) -> _Ellipse | None:
        width, x, top = _row_width(blob)
        if not MIN_WIDTH * w <= width <= MAX_WIDTH * w:
            return None
        rows = np.flatnonzero(blob.any(axis=1))
        height = float(int(rows[-1]) - int(rows[0]) + 1)
        if height < 0.95 * width or rows[-1] >= h - 1:  # wider than tall, or an arm from below
            return None
        e = _Ellipse(x, top + width * ASPECT / 2, width, 0.0)
        if e.y > 0.62 * h:
            return None
        a, b = e.axes
        area = np.zeros(blob.shape, np.uint8)
        cv2.ellipse(area, (round(e.x), round(e.y)), (round(a), round(b)), 0, 0, 360, 255, -1)
        filled = float((blob[area > 0] > 0).mean()) if area.any() else 0.0
        above = blob[: int(e.y)] > 0
        spill = float((above & (area[: int(e.y)] == 0)).sum()) / max(float(above.sum()), 1.0)
        e.score = float(np.clip(filled - spill, 0, 1))
        return e if e.score > 0.72 else None

    def occupied(self, head: DetectedHead, w: int, h: int) -> DetectedHead | None:
        """The head-like blob that must not be read as a hand: located, remembered or pending."""
        if self.pending is not None:
            return self._result(self.pending, w, h, "blob")
        return None if head.source == "frame" else head

    @staticmethod
    def region(shape: tuple[int, ...], head: DetectedHead | None) -> np.ndarray:
        """Pixels of the head and the neck below it."""
        area = np.zeros(shape[:2], np.uint8)
        if head is None:
            return area
        h, w = shape[:2]
        x, y, width = head.center[0] * w, head.center[1] * h, head.width * w
        a, b = 0.6 * width, 0.62 * width * ASPECT
        cv2.ellipse(area, (round(x), round(y)), (round(a), round(b)), 0, 0, 360, 255, -1)
        neck = 0.36 * width
        bottom = min(h, round(y + 1.15 * width * ASPECT))
        area[max(0, round(y)) : bottom, max(0, round(x - neck)) : max(0, round(x + neck))] = 255
        return area
