"""Hand data model, tracking, smoothing and normalization (Section 5).

The `Hand` object is what every later feature (features, gestures, recorder)
reads from.

Tracking is arithmetic on the detections: each hand is matched to the nearest predicted position,
with small penalties for a different side or outline. A hand that disappears for a moment is carried
on by optical flow or its last velocity and marked `coasting`.
"""

from __future__ import annotations

import itertools
import math
from collections import deque
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np

from . import skeleton as sk
from .config import Config
from .filters import OneEuroFilter
from .vision.flow import region_flow
from .vision.types import HandGeometry

if TYPE_CHECKING:
    from .detector import DetectedHand

COAST_MS = 150  # keep showing a hand this long after the detector loses it
VOTE_FRAMES = 15  # left/right is the majority over this many frames
_MAX_PREDICT_MS = 150  # don't extrapolate a velocity further than this
_VELOCITY_BLEND = 0.5  # weight of the newest velocity measurement
_COAST_DAMPING_S = 0.1  # a coasting hand slows down with this time constant


@dataclass
class Hand:
    id: int  # stable across frames while the hand stays in view
    handedness: str  # "Left" | "Right": the person's real hand
    score: float  # how clean the outline is, 0..1 (not a probability)
    image_pts: np.ndarray  # (21, 3) smoothed, image-normalized: the estimated rig
    world_pts: np.ndarray  # (21, 3) smoothed, estimated, wrist to middle knuckle = 0.092
    timestamp_ms: int
    mirrored: bool  # whether the source frame was mirrored
    history: deque[Hand] = field(default_factory=deque, repr=False)
    geometry: HandGeometry | None = field(default=None, repr=False)  # the measured outline
    coasting: bool = False  # not seen in this frame: position carried over a brief loss

    @property
    def geometrically_right(self) -> bool:
        """True if the points have right-hand shape in image space.

        A mirrored frame shows a real right hand with left-hand geometry.
        """
        return (self.handedness == "Right") != self.mirrored

    @property
    def palm_size(self) -> float:
        """Wrist to middle knuckle distance in rig units: the scale reference."""
        return float(np.linalg.norm(self.world_pts[sk.MIDDLE_MCP] - self.world_pts[sk.WRIST]))

    def normalized(self) -> np.ndarray:
        """Pose-only landmarks: (21, 3), independent of position, size, rotation and side."""
        return normalize_landmarks(self.world_pts, self.geometrically_right)


def shift_geometry(geometry: HandGeometry, delta: np.ndarray) -> HandGeometry:
    """The same outline moved by `delta` (image coords)."""
    return replace(
        geometry,
        contour=geometry.contour + delta,
        palm_center=geometry.palm_center + delta,
        wrist=geometry.wrist + delta,
        fingertips=geometry.fingertips + delta,
        valleys=geometry.valleys + delta,
    )


def mirror_hand(hand: Hand) -> Hand:
    """The hand as it appears on a horizontally flipped frame, for drawing: rig and outline together."""
    points = hand.image_pts.copy()
    points[:, 0] = 1.0 - points[:, 0]
    geometry = hand.geometry
    if geometry is not None:

        def flip(xy: np.ndarray) -> np.ndarray:
            out = np.array(xy, dtype=np.float64, copy=True)
            out[..., 0] = 1.0 - out[..., 0]
            return out

        # Clockwise becomes anticlockwise: bin 0 stays on the axis, the others swap sides.
        signature = np.roll(geometry.signature[::-1], 1)
        geometry = replace(
            geometry,
            contour=flip(geometry.contour),
            palm_center=flip(geometry.palm_center),
            wrist=flip(geometry.wrist),
            axis=geometry.axis * [-1.0, 1.0],
            fingertips=flip(geometry.fingertips),
            valleys=flip(geometry.valleys),
            signature=signature,
        )
    return replace(hand, image_pts=points, geometry=geometry)


def shape_difference(a: HandGeometry, b: HandGeometry) -> float:
    """0 = same outline and size, 1 = very different."""
    outline = float(np.mean(np.abs(a.signature - b.signature)))  # in palm radii
    size = abs(math.log(max(a.palm_radius, 1e-6) / max(b.palm_radius, 1e-6)))
    return 0.5 * min(outline, 1.0) + 0.5 * min(size, 1.0)


def normalize_landmarks(world_pts: np.ndarray, geometrically_right: bool = True) -> np.ndarray:
    """Map a hand into a canonical frame.

    1. Wrist at the origin.
    2. Scaled so wrist -> middle knuckle has length 1.
    3. Rotated so +y points wrist -> middle knuckle and +x points index -> pinky knuckle.
    4. Left-hand geometry reflected into right-hand geometry, so one set of examples covers both.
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
        self.last_wrist: np.ndarray | None = None  # where the detector last saw it
        self.position: np.ndarray | None = None  # last_wrist, moved along while coasting
        self.position_ms = 0
        self.velocity = np.zeros(2)  # image units per second
        self.handedness = "Right"
        self.votes: deque[str] = deque(maxlen=VOTE_FRAMES)
        self.geometry: HandGeometry | None = None
        self.hand: Hand | None = None  # last emitted
        self.history: deque[Hand] = deque(maxlen=cfg.history_length)
        self.image_filter = OneEuroFilter(cfg.filter_min_cutoff, cfg.filter_beta_image, cfg.filter_d_cutoff)
        self.world_filter = OneEuroFilter(cfg.filter_min_cutoff, cfg.filter_beta_world, cfg.filter_d_cutoff)

    def predicted(self, timestamp_ms: int) -> np.ndarray:
        """Where the wrist should be now if it kept its velocity."""
        assert self.position is not None
        dt = min(max(timestamp_ms - self.position_ms, 0), _MAX_PREDICT_MS) / 1000.0
        return np.asarray(self.position + self.velocity * dt)

    def observe(self, det: DetectedHand, timestamp_ms: int) -> None:
        wrist = det.image_pts[sk.WRIST, :2].copy()
        dt = (timestamp_ms - self.last_seen_ms) / 1000.0
        if self.last_wrist is not None and dt > 0:
            measured = (wrist - self.last_wrist) / dt
            self.velocity = _VELOCITY_BLEND * measured + (1 - _VELOCITY_BLEND) * self.velocity
        self.last_wrist = self.position = wrist
        self.last_seen_ms = self.position_ms = timestamp_ms
        self.geometry = det.geometry
        self.votes.append(det.handedness)
        rights = self.votes.count("Right")
        lefts = len(self.votes) - rights
        if len(self.votes) == 1 or rights != lefts:  # a tie keeps the current side
            self.handedness = "Right" if rights > lefts else "Left"


def _other(side: str) -> str:
    return "Left" if side == "Right" else "Right"


class HandTracker:
    """Turns per-frame detections into Hands with stable IDs, sides, smoothing and history."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.smoothing = cfg.smoothing
        self._tracks: dict[int, _Track] = {}
        self._ids = itertools.count(1)
        self._gray: np.ndarray | None = None  # previous small grey frame, for optical flow

    def update(
        self,
        detections: list[DetectedHand],
        timestamp_ms: int,
        mirrored: bool,
        gray: np.ndarray | None = None,
    ) -> list[Hand]:
        """Hands seen in this frame (in detection order), then hands coasting through a brief loss.

        `gray` is an optional small grey copy of the frame; with it a lost hand follows the picture.
        """
        if len(detections) > self.cfg.max_hands:
            best = sorted(range(len(detections)), key=lambda i: (-detections[i].score, i))
            detections = [detections[i] for i in sorted(best[: self.cfg.max_hands])]

        seen: list[tuple[_Track, DetectedHand]] = []
        for det, track in zip(detections, self._match(detections, timestamp_ms), strict=True):
            if track is None:
                track = _Track(next(self._ids), self.cfg)
                self._tracks[track.id] = track
            track.observe(det, timestamp_ms)
            seen.append((track, det))
        if len(seen) == 2:
            self._separate_sides(seen[0][0], seen[1][0], mirrored)
        hands = [self._emit(track, det, timestamp_ms, mirrored) for track, det in seen]

        seen_ids = {track.id for track, _ in seen}
        for track in list(self._tracks.values()):
            if track.id in seen_ids:
                continue
            missing = timestamp_ms - track.last_seen_ms
            if missing > self.cfg.track_max_missing_ms:
                del self._tracks[track.id]  # out of view too long: forget it
            elif (
                missing <= COAST_MS
                and len(hands) < self.cfg.max_hands
                # The same side showing up elsewhere means the hand jumped, not that there are two.
                and track.handedness not in {h.handedness for h in hands}
            ):
                hands.append(self._coast(track, timestamp_ms, mirrored, gray))
        self._gray = gray
        return hands

    def _emit(self, track: _Track, det: DetectedHand, timestamp_ms: int, mirrored: bool) -> Hand:
        t = timestamp_ms / 1000.0
        # Always run the filters, so turning smoothing back on doesn't jump.
        image_pts, world_pts = track.image_filter(det.image_pts, t), track.world_filter(det.world_pts, t)
        if not self.smoothing:
            image_pts, world_pts = det.image_pts.copy(), det.world_pts.copy()
        hand = Hand(
            id=track.id,
            handedness=track.handedness,
            score=det.score,
            image_pts=image_pts,
            world_pts=world_pts,
            timestamp_ms=timestamp_ms,
            mirrored=mirrored,
            history=track.history,
            geometry=track.geometry,
        )
        track.hand = hand
        track.history.append(hand)
        return hand

    def _coast(self, track: _Track, timestamp_ms: int, mirrored: bool, gray: np.ndarray | None) -> Hand:
        """Carry a lost hand on: along the optical flow if it can be measured, else its velocity."""
        last = track.hand
        assert last is not None
        assert track.position is not None
        dt = max(timestamp_ms - track.position_ms, 0) / 1000.0
        delta = None
        if gray is not None and self._gray is not None:
            region = track.geometry.contour if track.geometry is not None else _box(last.image_pts)
            delta = region_flow(self._gray, gray, region)
        if delta is None:
            delta = track.velocity * dt
            track.velocity = track.velocity * math.exp(-dt / _COAST_DAMPING_S)
        track.position = track.position + delta
        track.position_ms = timestamp_ms
        if track.geometry is not None:
            track.geometry = shift_geometry(track.geometry, delta)
        image_pts = last.image_pts.copy()
        image_pts[:, :2] += delta
        hand = replace(
            last,
            image_pts=image_pts,
            timestamp_ms=timestamp_ms,
            mirrored=mirrored,
            geometry=track.geometry,
            coasting=True,
        )
        track.hand = hand
        track.history.append(hand)
        return hand

    # Added to the matching cost when Left/Right labels disagree. When two hands cross,
    # their wrists pass close together and nearest-wrist alone can swap their IDs.
    # Kept small because the side read from an outline occasionally flickers for a frame.
    HANDEDNESS_PENALTY = 0.08
    SHAPE_PENALTY = 0.06  # times shape_difference (0..1)

    def _match(self, detections: list[DetectedHand], timestamp_ms: int) -> list[_Track | None]:
        """Cheapest pairing of detections and tracks: distance to the predicted wrist, plus
        penalties for a different side or outline. Every pairing is tried (there are only a few)."""
        tracks = [t for t in self._tracks.values() if t.last_wrist is not None]
        options: list[list[tuple[float, _Track | None]]] = []
        for det in detections:
            wrist = det.image_pts[sk.WRIST, :2]
            row: list[tuple[float, _Track | None]] = []
            for track in tracks:
                ahead = float(np.linalg.norm(wrist - track.predicted(timestamp_ms)))
                jump = float(np.linalg.norm(wrist - track.last_wrist))
                if min(ahead, jump) > self.cfg.track_match_distance:
                    continue
                cost = ahead
                if det.handedness != track.handedness:
                    cost += self.HANDEDNESS_PENALTY
                if det.geometry is not None and track.geometry is not None:
                    cost += self.SHAPE_PENALTY * shape_difference(det.geometry, track.geometry)
                row.append((cost, track))
            row.append((_UNMATCHED, None))
            options.append(row)

        best: tuple[float, list[_Track | None]] = (math.inf, [None] * len(detections))
        for combo in itertools.product(*options):
            used = [track.id for _, track in combo if track is not None]
            total = sum(cost for cost, _ in combo)
            if len(set(used)) == len(used) and total < best[0]:
                best = (total, [track for _, track in combo])
        return best[1]

    @staticmethod
    def _separate_sides(a: _Track, b: _Track, mirrored: bool) -> None:
        """Two hands never share a side: the one with less evidence for it takes the other."""
        if a.handedness != b.handedness:
            return
        side = a.handedness
        for_a, for_b = a.votes.count(side), b.votes.count(side)
        if for_a != for_b:
            weaker = a if for_a < for_b else b
        else:
            # Equal evidence: assume uncrossed arms. In a mirrored picture Left is on the left.
            assert a.last_wrist is not None
            assert b.last_wrist is not None
            leftmost, rightmost = (a, b) if a.last_wrist[0] <= b.last_wrist[0] else (b, a)
            weaker = rightmost if (side == "Left") == mirrored else leftmost
        weaker.handedness = _other(side)
        weaker.votes[-1] = weaker.handedness  # remember the decision, so it stays put


_UNMATCHED = 10.0  # more than any real cost: a detection within reach is always matched


def _box(image_pts: np.ndarray) -> np.ndarray:
    (x0, y0), (x1, y1) = image_pts[:, :2].min(axis=0), image_pts[:, :2].max(axis=0)
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
