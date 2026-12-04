"""Hand data model, tracking, smoothing and normalization (Section 5).

The `Hand` object is what every later feature (features, gestures, recorder)
reads from.
"""

from __future__ import annotations

import itertools
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from . import skeleton as sk
from .config import Config
from .detector import DetectedHand
from .filters import OneEuroFilter


@dataclass
class Hand:
    id: int  # stable across frames while the hand stays in view
    handedness: str  # "Left" | "Right": the person's real hand
    score: float
    image_pts: np.ndarray  # (21, 3) smoothed, image-normalized
    world_pts: np.ndarray  # (21, 3) smoothed, metres
    timestamp_ms: int
    mirrored: bool  # whether the source frame was mirrored
    history: deque[Hand] = field(default_factory=deque, repr=False)

    @property
    def geometrically_right(self) -> bool:
        """True if the points have right-hand shape in image space.

        A mirrored frame shows a real right hand with left-hand geometry.
        """
        return (self.handedness == "Right") != self.mirrored

    @property
    def palm_size(self) -> float:
        """Wrist to middle knuckle distance in metres: the scale reference."""
        return float(np.linalg.norm(self.world_pts[sk.MIDDLE_MCP] - self.world_pts[sk.WRIST]))

    def normalized(self) -> np.ndarray:
        """Pose-only landmarks: (21, 3), independent of position, size, rotation and side."""
        return normalize_landmarks(self.world_pts, self.geometrically_right)


def normalize_landmarks(world_pts: np.ndarray, geometrically_right: bool = True) -> np.ndarray:
    """Map a hand into a canonical frame.

    1. Wrist at the origin.
    2. Scaled so wrist -> middle knuckle has length 1.
    3. Rotated so +y points wrist -> middle knuckle and +x points index -> pinky knuckle.
    4. Left-hand geometry reflected into right-hand geometry, so one model covers both.
    """
    pts = np.asarray(world_pts, dtype=np.float64).copy()
    if not geometrically_right:
        pts[:, 0] = -pts[:, 0]

    pts -= pts[sk.WRIST]
    scale = np.linalg.norm(pts[sk.MIDDLE_MCP])
    if scale < 1e-9:
        return np.asarray(pts, dtype=np.float64)
    pts /= scale

    y = pts[sk.MIDDLE_MCP] / np.linalg.norm(pts[sk.MIDDLE_MCP])
    x = pts[sk.PINKY_MCP] - pts[sk.INDEX_MCP]
    x = x - np.dot(x, y) * y
    nx = np.linalg.norm(x)
    if nx < 1e-9:
        return np.asarray(pts, dtype=np.float64)
    x /= nx
    z = np.cross(x, y)
    rotation = np.stack([x, y, z])  # rows are the new axes
    return np.asarray(pts @ rotation.T, dtype=np.float64)


class _Track:
    def __init__(self, track_id: int, cfg: Config) -> None:
        self.id = track_id
        self.last_seen_ms = 0
        self.last_wrist: np.ndarray | None = None
        self.handedness: str | None = None
        self.history: deque[Hand] = deque(maxlen=cfg.history_length)
        self.image_filter = OneEuroFilter(cfg.filter_min_cutoff, cfg.filter_beta_image, cfg.filter_d_cutoff)
        self.world_filter = OneEuroFilter(cfg.filter_min_cutoff, cfg.filter_beta_world, cfg.filter_d_cutoff)


class HandTracker:
    """Turns per-frame detections into Hands with stable IDs, smoothing and history."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.smoothing = cfg.smoothing
        self._tracks: dict[int, _Track] = {}
        self._ids = itertools.count(1)

    def update(self, detections: list[DetectedHand], timestamp_ms: int, mirrored: bool) -> list[Hand]:
        assignments = self._match(detections)
        t = timestamp_ms / 1000.0
        hands: list[Hand] = []

        for det, track in zip(detections, assignments, strict=False):
            if track is None:
                track = _Track(next(self._ids), self.cfg)
                self._tracks[track.id] = track

            if self.smoothing:
                image_pts = track.image_filter(det.image_pts, t)
                world_pts = track.world_filter(det.world_pts, t)
            else:
                image_pts, world_pts = det.image_pts.copy(), det.world_pts.copy()
                # Keep the filters current so turning smoothing back on doesn't jump.
                track.image_filter(det.image_pts, t)
                track.world_filter(det.world_pts, t)

            track.last_seen_ms = timestamp_ms
            track.last_wrist = det.image_pts[sk.WRIST, :2].copy()
            track.handedness = det.handedness

            hand = Hand(
                id=track.id,
                handedness=det.handedness,
                score=det.score,
                image_pts=image_pts,
                world_pts=world_pts,
                timestamp_ms=timestamp_ms,
                mirrored=mirrored,
                history=track.history,
            )
            track.history.append(hand)
            hands.append(hand)

        # Forget hands that have been out of view too long.
        for tid in [
            tid
            for tid, tr in self._tracks.items()
            if timestamp_ms - tr.last_seen_ms > self.cfg.track_max_missing_ms
        ]:
            del self._tracks[tid]

        return hands

    # Added to the matching cost when Left/Right labels disagree. When two hands cross,
    # their wrists pass close together and nearest-wrist alone can swap their IDs.
    # Kept small because MediaPipe's label occasionally flickers for a frame.
    HANDEDNESS_PENALTY = 0.08

    def _match(self, detections: list[DetectedHand]) -> list[_Track | None]:
        """Greedy matching between detections and existing tracks: nearest wrist,
        preferring the same handedness."""
        pairs = []
        for di, det in enumerate(detections):
            wrist = det.image_pts[sk.WRIST, :2]
            for track in self._tracks.values():
                if track.last_wrist is None:
                    continue
                dist = float(np.linalg.norm(wrist - track.last_wrist))
                if dist <= self.cfg.track_match_distance:
                    cost = dist + (self.HANDEDNESS_PENALTY if det.handedness != track.handedness else 0.0)
                    pairs.append((cost, di, track))
        pairs.sort(key=lambda p: p[0])

        result: list[_Track | None] = [None] * len(detections)
        used = set()
        for _, di, track in pairs:
            if result[di] is None and track.id not in used:
                result[di] = track
                used.add(track.id)
        return result
