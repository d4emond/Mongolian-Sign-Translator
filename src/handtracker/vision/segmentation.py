"""From a camera frame to hand-pixel masks: colour ranges, a running-average background, clean-up.

Skin has to pass fixed ranges in two colour spaces (HSV and YCrCb). A running average of the scene
then removes skin-coloured things that never move, such as wood or a warm wall. The average is not
updated underneath a hand or head, so a hand that is held still is never absorbed.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from .types import HsvColor, SegmentationSettings

MIN_SIDE = 24  # frames smaller than this hold no usable hand
GRACE_MS = 3000  # skin-coloured areas present at start get this long to show any movement
STILL_FRACTION = 0.02  # less than this share of changed pixels counts as "never moved"
RELIGHT_FRACTION = 0.6  # this much of the background changing at once means the light changed
SMALL_HOLE = 0.04  # holes below this share of a blob are noise and get filled
Box = tuple[float, float, float, float]
CENTER_BOX: Box = (0.44, 0.40, 0.56, 0.60)


@dataclass
class Segmented:
    frame: np.ndarray  # scaled-down, blurred BGR
    skin: np.ndarray  # everything skin-coloured (used to find the head)
    hands: np.ndarray  # skin-coloured and not part of the background, or any glove
    gloves: dict[str, np.ndarray] = field(default_factory=dict)  # "Left" / "Right" -> mask


def ellipse_kernel(size: int) -> np.ndarray:
    size = max(1, int(size)) | 1
    return np.asarray(cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))


def shrink(frame: np.ndarray, width: int) -> np.ndarray:
    """Scale down to `width` (never up), then blur away sensor noise."""
    h, w = frame.shape[:2]
    if w > width:
        size = (width, max(1, round(h * width / w)))
        frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    return np.asarray(cv2.GaussianBlur(frame, (5, 5), 0))


def skin_mask(bgr: np.ndarray, s: SegmentationSettings) -> np.ndarray:
    """Pixels inside the skin ranges of both HSV and YCrCb. Sensitivity moves every limit."""
    d = 2.0 * (float(np.clip(s.sensitivity, 0, 1)) - 0.5)  # -1 strict .. 1 permissive
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    low = _clip(s.hsv_low, (0, -20 * d, -25 * d))
    high = _clip(s.hsv_high, (6 * d, 25 * d, 0))
    hue_ok = cv2.inRange(hsv, low, high)
    wrap = int(np.clip(s.hue_wrap - 6 * d, 0, 180))
    if wrap < 180:
        hue_ok = cv2.bitwise_or(hue_ok, cv2.inRange(hsv, (wrap, low[1], low[2]), (179, high[1], high[2])))
    chroma_ok = cv2.inRange(
        ycc, _clip(s.ycrcb_low, (-15 * d, -5 * d, -8 * d)), _clip(s.ycrcb_high, (0, 6 * d, 6 * d))
    )
    return np.asarray(cv2.bitwise_and(hue_ok, chroma_ok))


def _clip(color: HsvColor, delta: tuple[float, float, float]) -> tuple[int, int, int]:
    a, b, c = (int(np.clip(round(v + dv), 0, 255)) for v, dv in zip(color, delta, strict=True))
    return a, b, c


def glove_mask(bgr: np.ndarray, color: HsvColor, tolerance: HsvColor) -> np.ndarray:
    """Pixels near one glove colour. Hue distance wraps around at 180."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.int16)
    hue = np.abs(hsv[..., 0] - color[0])
    hue = np.minimum(hue, 180 - hue)
    near = (
        (hue <= tolerance[0])
        & (np.abs(hsv[..., 1] - color[1]) <= tolerance[1])
        & (np.abs(hsv[..., 2] - color[2]) <= tolerance[2])
    )
    return np.asarray(near.astype(np.uint8) * 255)


def clean(mask: np.ndarray, kernel: int) -> np.ndarray:
    """Drop speckles, close cracks, fill small holes. Large holes (a ring of fingers) stay open."""
    mask = cv2.medianBlur(mask, 5)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, ellipse_kernel(kernel))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ellipse_kernel(3))
    contours, tree = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if tree is None:
        return np.asarray(mask)
    for i, (_next, _prev, _child, parent) in enumerate(np.asarray(tree).reshape(-1, 4)):
        if parent >= 0 and cv2.contourArea(contours[i]) < SMALL_HOLE * cv2.contourArea(contours[int(parent)]):
            cv2.drawContours(mask, contours, i, 255, -1)
    return np.asarray(mask)


def components(mask: np.ndarray, min_area: float, max_area: float) -> list[np.ndarray]:
    """One mask per connected blob whose area is within the limits (fractions of the frame), largest first."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    total = mask.shape[0] * mask.shape[1]
    areas = stats[1:count, cv2.CC_STAT_AREA] / total
    keep = [i for i in range(count - 1) if min_area <= areas[i] <= max_area]
    keep.sort(key=lambda i: (-areas[i], i))
    return [np.asarray((labels == i + 1).astype(np.uint8) * 255) for i in keep]


class Background:
    """Running average of the scene. `foreground` marks what differs from it or was never seen bare."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.mean: np.ndarray | None = None
        self.known: np.ndarray | None = None  # 255 where the bare background has been seen
        self._moved: np.ndarray | None = None
        self._start_ms = 0
        self._settled = False

    def _start(self, bgr: np.ndarray, skin: np.ndarray, ts: int) -> None:
        self.mean = bgr.astype(np.float32)
        self.known = cv2.bitwise_not(cv2.dilate(skin, ellipse_kernel(9)))
        self._moved = np.zeros(skin.shape, np.uint8)
        self._start_ms, self._settled = ts, False

    def foreground(self, bgr: np.ndarray, skin: np.ndarray, ts: int, threshold: int) -> np.ndarray:
        if self.mean is None or self.known is None or self.mean.shape != bgr.shape:
            self._start(bgr, skin, ts)
            return np.full(skin.shape, 255, np.uint8)
        b, g, r = cv2.split(cv2.absdiff(bgr, cv2.convertScaleAbs(self.mean)))
        changed = np.asarray(cv2.threshold(cv2.max(cv2.max(b, g), r), threshold, 255, cv2.THRESH_BINARY)[1])
        bare = cv2.bitwise_and(self.known, cv2.bitwise_not(skin))
        visible = cv2.countNonZero(bare)
        if visible and cv2.countNonZero(cv2.bitwise_and(changed, bare)) > RELIGHT_FRACTION * visible:
            self._start(bgr, skin, ts)  # the light changed everywhere: start over
            return np.full(skin.shape, 255, np.uint8)
        if not self._settled:
            self._watch_still(changed, ts)
        return np.asarray(cv2.bitwise_or(changed, cv2.bitwise_not(self.known)))

    def _watch_still(self, changed: np.ndarray, ts: int) -> None:
        """Skin-coloured areas from the first frame that never change are furniture, not hands."""
        assert self._moved is not None
        assert self.known is not None
        self._moved |= cv2.medianBlur(changed, 3)
        if ts - self._start_ms < GRACE_MS:
            return
        self._settled = True
        count, labels = cv2.connectedComponents(cv2.bitwise_not(self.known))
        for i in range(1, count):
            area = labels == i
            if float((self._moved[area] > 0).mean()) < STILL_FRACTION:
                self.known[area] = 255

    def learn(self, bgr: np.ndarray, occupied: np.ndarray, rate: float) -> None:
        """Follow slow light changes, but only where no hand or head is."""
        if self.mean is None or self.known is None:
            return
        free = cv2.bitwise_not(cv2.dilate(occupied, ellipse_kernel(9)))
        fresh = cv2.bitwise_and(free, cv2.bitwise_not(self.known))
        if cv2.countNonZero(fresh):  # seen bare for the first time
            cv2.copyTo(bgr.astype(np.float32), fresh, self.mean)
            self.known |= fresh
        cv2.accumulateWeighted(bgr, self.mean, rate, mask=cv2.bitwise_and(free, self.known))


class HandSegmenter:
    """Settings plus background state. `split` turns one frame into masks."""

    def __init__(self, settings: SegmentationSettings | None = None) -> None:
        self.settings = settings or SegmentationSettings()
        self.background = Background()

    def split(self, frame_bgr: np.ndarray, ts: int) -> Segmented | None:
        if frame_bgr is None or frame_bgr.ndim != 3 or min(frame_bgr.shape[:2]) < MIN_SIDE:
            return None
        s = self.settings
        small = shrink(frame_bgr, s.process_width)
        raw = skin_mask(small, s)
        skin = clean(raw, s.morph_kernel)
        if s.mode == "glove":
            colors = {"Left": s.glove_left, "Right": s.glove_right}
            gloves = {
                side: clean(glove_mask(small, color, s.glove_tolerance), s.morph_kernel)
                for side, color in colors.items()
                if color is not None
            }
            union = np.zeros(skin.shape, np.uint8)
            for mask in gloves.values():
                union |= mask
            return Segmented(small, skin, union, gloves)
        if not s.use_background:
            return Segmented(small, skin, skin.copy())
        front = self.background.foreground(small, skin, ts, s.background_threshold)
        return Segmented(small, skin, clean(cv2.bitwise_and(raw, front), s.morph_kernel))

    def learn(self, seg: Segmented, occupied: np.ndarray) -> None:
        if self.settings.use_background and self.settings.mode != "glove":
            self.background.learn(seg.frame, occupied, self.settings.background_rate)

    def calibrate(self, frame_bgr: np.ndarray, target: str = "skin", box: Box | None = None) -> bool:
        """Set the colour ranges from the pixels inside `box`. False if they are not one clear colour."""
        if frame_bgr is None or frame_bgr.ndim != 3 or min(frame_bgr.shape[:2]) < MIN_SIDE:
            return False
        small = shrink(frame_bgr, self.settings.process_width)
        h, w = small.shape[:2]
        x0, y0, x1, y1 = box or CENTER_BOX
        roi = small[int(y0 * h) : max(int(y1 * h), int(y0 * h) + 1), int(x0 * w) : max(int(x1 * w), 1)]
        if roi.size == 0:
            return False
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float64)
        if target in ("glove_left", "glove_right"):
            vivid = hsv[(hsv[:, 1] > 60) & (hsv[:, 2] > 40)]
            if len(vivid) < 0.5 * len(hsv):
                return False
            hue, spread = _hue_center(vivid[:, 0])
            if spread > 15:
                return False
            color = (round(hue) % 180, int(np.median(vivid[:, 1])), int(np.median(vivid[:, 2])))
            if target == "glove_left":
                self.settings = replace(self.settings, glove_left=color)
            else:
                self.settings = replace(self.settings, glove_right=color)
            return True
        if target != "skin":
            raise ValueError(f"unknown calibration target: {target}")
        return self._calibrate_skin(roi, hsv)

    def _calibrate_skin(self, roi: np.ndarray, hsv: np.ndarray) -> bool:
        hue, spread = _hue_center(hsv[:, 0])
        if spread > 15 or np.median(hsv[:, 1]) < 12 or np.median(hsv[:, 2]) < 30:
            return False
        offset = (hsv[:, 0] - hue + 90) % 180 - 90  # signed distance from the centre hue
        lo_h, hi_h = hue + np.percentile(offset, 5) - 5, hue + np.percentile(offset, 95) + 5
        sat, val = np.percentile(hsv[:, 1], [5, 95]), np.percentile(hsv[:, 2], [5, 95])
        ycc = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb).reshape(-1, 3).astype(np.float64)
        cr, cb = np.percentile(ycc[:, 1], [5, 95]), np.percentile(ycc[:, 2], [5, 95])
        wraps = lo_h < 0 or hi_h >= 180
        low_hue, high_hue = (0.0, hi_h % 180) if wraps else (lo_h, hi_h)
        self.settings = replace(
            self.settings,
            hsv_low=_color(low_hue, sat[0] - 25, val[0] - 45),
            hsv_high=_color(high_hue, sat[1] + 25, 255),
            hue_wrap=int(lo_h % 180) if wraps else 180,
            ycrcb_low=_color(max(val[0] - 60, 20), cr[0] - 6, cb[0] - 6),
            ycrcb_high=_color(255, cr[1] + 6, cb[1] + 6),
        )
        return True


def _color(a: float, b: float, c: float) -> HsvColor:
    x, y, z = (int(np.clip(round(v), 0, 255)) for v in (a, b, c))
    return x, y, z


def _hue_center(hues: np.ndarray) -> tuple[float, float]:
    """Circular mean of OpenCV hues (0-179) and their typical distance from it."""
    angle = hues * np.pi / 90
    center = float(np.arctan2(np.sin(angle).mean(), np.cos(angle).mean()) * 90 / np.pi) % 180
    offset = np.abs((hues - center + 90) % 180 - 90)
    return center, float(np.percentile(offset, 80))
