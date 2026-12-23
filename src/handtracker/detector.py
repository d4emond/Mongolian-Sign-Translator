"""Hand detection with classical computer vision: colour, background, contours and geometry.

Nothing here is trained. `HandDetector` finds skin- or glove-coloured blobs, sets the head aside, measures
each remaining blob (vision/contours.py) and fills in an estimated 21-point rig (vision/rig.py), so the
rest of the app can keep working with named joints.

What a silhouette cannot show stays unknown: overlapping fingers, joints inside the palm and true depth.
`DetectedHand.geometry` holds what was actually seen.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .vision.contours import Outline, measure, outline
from .vision.head import HeadLocator
from .vision.rig import build_rig
from .vision.segmentation import Box, HandSegmenter, Segmented, components
from .vision.types import DetectedHead, HandGeometry, SegmentationSettings

__all__ = ["DetectedHand", "DetectedHead", "HandDetector", "HandGeometry", "SegmentationSettings"]

MEMORY_MS = 600  # a hand seen again within this time keeps its left/right label
MEMORY_DISTANCE = 0.22  # in frame heights
MIN_SOLIDITY = 0.42  # ragged blobs (hair, patterned cloth) are emptier than any hand


@dataclass
class DetectedHand:
    image_pts: np.ndarray  # (21, 3): x, y in 0..1 of the frame; z relative depth (smaller = closer)
    world_pts: np.ndarray  # (21, 3): metre-like units, wrist to middle knuckle = 0.092
    handedness: str  # "Left" or "Right": the person's real hand
    score: float  # 0..1: how cleanly the outline could be measured
    geometry: HandGeometry | None = None


@dataclass
class _Seen:
    center: np.ndarray  # aspect-true
    handedness: str
    ts: int


class HandDetector:
    """Finds up to `max_hands` hands per frame. Keeps only a background and short position memory."""

    def __init__(
        self,
        settings: SegmentationSettings | None = None,
        max_hands: int = 2,
        mirrored_input: bool = True,
    ) -> None:
        self._segmenter = HandSegmenter(settings)
        self._heads = HeadLocator()
        self._memory: list[_Seen] = []
        self.max_hands = max(1, max_hands)
        self.mirrored_input = mirrored_input  # the frame is a mirror image (selfie view)
        self.head: DetectedHead | None = None
        self.mask: np.ndarray | None = None

    # ---- settings -------------------------------------------------------

    @property
    def settings(self) -> SegmentationSettings:
        return self._segmenter.settings

    @property
    def mode(self) -> str:
        return self.settings.mode

    def configure(self, settings: SegmentationSettings) -> None:
        """Use new settings from the next frame on."""
        old = self.settings
        self._segmenter.settings = settings
        if (old.process_width, old.mode) != (settings.process_width, settings.mode):
            self._segmenter.background.reset()
            self._heads.reset()

    def calibrate(self, frame_bgr: np.ndarray, target: str = "skin", box: Box | None = None) -> bool:
        """Take the skin or glove colour from a box in the frame. False if the box shows no clear colour."""
        done = self._segmenter.calibrate(frame_bgr, target, box)
        if done:
            self.reset_background()
        return done

    def reset_background(self) -> None:
        self._segmenter.background.reset()

    # ---- per frame ------------------------------------------------------

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> list[DetectedHand]:
        seg = self._segmenter.split(frame_bgr, timestamp_ms)
        if seg is None:
            self.head, self.mask = None, None
            return []
        self.head = self._heads.update(seg.skin, seg.frame, timestamp_ms)
        h, w = seg.skin.shape
        face = self._heads.occupied(self.head, w, h)
        head_area = self._heads.region(seg.skin.shape, face)
        found = self._outlines(seg, head_area, face)
        aspect = w / h
        labels = self._handedness(
            [o.position / h for o, _side in found], [side for _o, side in found], aspect, timestamp_ms
        )
        hands = []
        used = np.zeros(seg.skin.shape, np.uint8)
        for (shape, _side), label in zip(found, labels, strict=True):
            shape.paste(used)
            hand = self._measure(shape, label, aspect)
            if hand is not None:
                hands.append(hand)
        self.mask = used
        self._segmenter.learn(seg, used | head_area)
        return hands

    def _outlines(
        self, seg: Segmented, head_area: np.ndarray, face: DetectedHead | None
    ) -> list[tuple[Outline, str | None]]:
        """Hand-like blobs, largest first, with the glove's hand when the colour tells."""
        s = self.settings
        masks: list[tuple[np.ndarray, str | None]] = []
        if s.mode == "glove":
            for glove, mask in seg.gloves.items():
                masks += [(blob, glove) for blob in components(mask, s.min_area, s.max_area)[:1]]
        else:
            free = np.where(head_area > 0, 0, seg.hands).astype(np.uint8)
            masks += [(blob, None) for blob in components(free, s.min_area, s.max_area)]
        out: list[tuple[Outline, str | None]] = []
        for blob, side in masks:
            if side is None and face is not None and _is_head_remnant(blob, face):
                continue
            shape = outline(blob)
            if shape is not None:
                out.append((shape, side))
            if len(out) >= self.max_hands:
                break
        return out

    def _measure(self, shape: Outline, label: str, aspect: float) -> DetectedHand | None:
        # With the palm to the camera and fingers up, a right hand shows its thumb on the right of an
        # unmirrored picture. That is the expected side; a clearly visible thumb overrules it.
        expected = 1 if (label == "Right") != self.mirrored_input else -1
        measured = measure(shape, expected)
        if measured is None:
            return None
        geometry, side = measured
        if geometry.solidity < MIN_SOLIDITY:
            return None
        image, world = build_rig(geometry, aspect, side, palm_to_camera=side == expected)
        return DetectedHand(image, world, label, _quality(shape, geometry), geometry)

    def _handedness(
        self, centers: list[np.ndarray], known: list[str | None], aspect: float, ts: int
    ) -> list[str]:
        """Left/right per hand: glove colour, then recent position, then side of the body."""
        self._memory = [m for m in self._memory if ts - m.ts <= MEMORY_MS]
        labels: list[str | None] = list(known)
        free = list(self._memory)
        pairs = sorted(
            (float(np.linalg.norm(c - m.center)), i, j)
            for i, c in enumerate(centers)
            for j, m in enumerate(free)
            if labels[i] is None
        )
        taken: set[int] = set()
        for distance, i, j in pairs:
            if distance <= MEMORY_DISTANCE and labels[i] is None and j not in taken:
                labels[i] = free[j].handedness
                taken.add(j)
        middle = float(self.head.center[0] if self.head is not None else 0.5) * aspect
        if len(centers) == 2 and labels[0] == labels[1]:
            labels = [None, None]
        if len(centers) == 2 and None in labels:
            if labels == [None, None]:
                first = 0 if centers[0][0] <= centers[1][0] else 1
                labels[first], labels[1 - first] = self._side(-1.0), self._side(1.0)
            else:
                i = labels.index(None)
                labels[i] = "Left" if labels[1 - i] == "Right" else "Right"
        out = [label or self._side(float(c[0]) - middle) for label, c in zip(labels, centers, strict=True)]
        seen = [_Seen(c, label, ts) for c, label in zip(centers, out, strict=True)]
        kept = {m.handedness for m in seen}
        self._memory = seen + [m for m in self._memory if m.handedness not in kept]
        return out

    def _side(self, offset: float) -> str:
        """The hand on this side of the body: a right hand is left of the head unless mirrored."""
        return "Right" if (offset < 0) != self.mirrored_input else "Left"

    def close(self) -> None:
        self._segmenter.background.reset()
        self._memory.clear()

    def __enter__(self) -> HandDetector:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _quality(shape: Outline, geometry: HandGeometry) -> float:
    """How far the measurement can be trusted: large, complete outlines score highest."""
    score = float(np.clip(shape.radius / 16.0, 0.3, 1.0))
    if geometry.touches_edge:
        score *= 0.7
    if not shape.has_arm and geometry.finger_count == 0:
        score *= 0.8  # nothing shows which way the hand points
    return round(score, 3)


def _is_head_remnant(blob: np.ndarray, head: DetectedHead) -> bool:
    """Ears, hairline and collar left over around the removed head: small and hugging it."""
    h, w = blob.shape
    width = head.width * w
    ys, xs = np.nonzero(blob)
    dx = np.abs(xs - head.center[0] * w) / width
    dy = (ys - head.center[1] * h) / width
    near = (dx < 0.95) & (dy > -1.2) & (dy < 1.9)
    return bool(near.mean() > 0.9 and len(xs) < 0.45 * width * width)
