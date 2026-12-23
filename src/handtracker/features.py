"""Turn a hand's 21 points into numbers that describe its pose (Section 6).

The points are a rig estimated from the outline, so bends are estimates too: a finger that points at
the camera looks the same as a folded one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import skeleton as sk
from .config import Config
from .hand import Hand

EXTENDED, HALF, CURLED = "extended", "half", "curled"


@dataclass
class HandFeatures:
    angles: np.ndarray  # (15,) flexion degrees, 0 = straight; order = skeleton.FLEXION_JOINTS
    finger_states: dict[str, str]  # finger name -> extended | half | curled
    pinch: dict[str, float]  # thumb tip -> other fingertip distance / palm size
    palm_normal: np.ndarray  # (3,) unit vector out of the palm, camera space
    palm_facing: str  # "camera" | "away" | "side"
    velocity: tuple[float, float]  # wrist speed in image units per second (x, y)

    @property
    def extended_count(self) -> int:
        return sum(s == EXTENDED for s in self.finger_states.values())


def flexion_angles(pts: np.ndarray) -> np.ndarray:
    """Bend at each of the 15 finger joints, in degrees (0 = straight)."""
    out = np.empty(len(sk.FLEXION_JOINTS))
    for i, (a, b, c) in enumerate(sk.FLEXION_JOINTS):
        u = pts[b] - pts[a]
        v = pts[c] - pts[b]
        denom = np.linalg.norm(u) * np.linalg.norm(v)
        if denom < 1e-12:
            out[i] = 0.0
            continue
        cos = np.clip(np.dot(u, v) / denom, -1.0, 1.0)
        out[i] = np.degrees(np.arccos(cos))
    return out


def finger_states(angles: np.ndarray, cfg: Config) -> dict[str, str]:
    states: dict[str, str] = {}
    for f, name in enumerate(sk.FINGER_NAMES):
        cmc_or_mcp, mid, distal = angles[3 * f : 3 * f + 3]
        if name == "thumb":
            # The CMC joint moves a lot even with a straight thumb, so use MCP + IP only.
            bend = mid + distal
            lo, hi = cfg.thumb_extended_max, cfg.thumb_curled_min
        else:
            bend = cmc_or_mcp + mid + distal
            lo, hi = cfg.finger_extended_max, cfg.finger_curled_min
        states[name] = EXTENDED if bend < lo else CURLED if bend > hi else HALF
    return states


def pinch_distances(pts: np.ndarray) -> dict[str, float]:
    palm = np.linalg.norm(pts[sk.MIDDLE_MCP] - pts[sk.WRIST]) or 1.0
    thumb = pts[sk.THUMB_TIP]
    return {
        name: float(np.linalg.norm(pts[sk.FINGERS[name][-1]] - thumb) / palm) for name in sk.FINGER_NAMES[1:]
    }


def palm_normal(world_pts: np.ndarray, geometrically_right: bool) -> np.ndarray:
    """Unit vector pointing out of the palm, in camera space (x right, y down, z away from camera).

    Seen from the front with the fingers up, the palm of a right hand has its thumb on the right.
    """
    u = world_pts[sk.INDEX_MCP] - world_pts[sk.WRIST]
    v = world_pts[sk.PINKY_MCP] - world_pts[sk.WRIST]
    n = np.cross(u, v)
    if not geometrically_right:
        n = -n
    norm = np.linalg.norm(n)
    return n / norm if norm > 1e-12 else n


def palm_facing(normal: np.ndarray, threshold: float = 0.5) -> str:
    if normal[2] < -threshold:
        return "camera"
    if normal[2] > threshold:
        return "away"
    return "side"


def wrist_velocity(hand: Hand, window: int = 5) -> tuple[float, float]:
    hist = list(hand.history)[-window:]
    if len(hist) < 2:
        return (0.0, 0.0)
    dt = (hist[-1].timestamp_ms - hist[0].timestamp_ms) / 1000.0
    if dt <= 0:
        return (0.0, 0.0)
    d = hist[-1].image_pts[sk.WRIST, :2] - hist[0].image_pts[sk.WRIST, :2]
    return (float(d[0] / dt), float(d[1] / dt))


def compute(hand: Hand, cfg: Config) -> HandFeatures:
    angles = flexion_angles(hand.world_pts)
    normal = palm_normal(hand.world_pts, hand.geometrically_right)
    return HandFeatures(
        angles=angles,
        finger_states=finger_states(angles, cfg),
        pinch=pinch_distances(hand.world_pts),
        palm_normal=normal,
        palm_facing=palm_facing(normal),
        velocity=wrist_velocity(hand),
    )


FEATURE_VECTOR_SIZE = sk.NUM_LANDMARKS * 3 + len(sk.FLEXION_JOINTS)  # 63 + 15 = 78


def vector(hand: Hand) -> np.ndarray:
    """Fixed-length pose descriptor for template matching: normalized coords + flexion angles / 180."""
    return np.concatenate(
        [
            hand.normalized().ravel(),
            flexion_angles(hand.world_pts) / 180.0,
        ]
    )
