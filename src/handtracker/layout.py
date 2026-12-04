"""Finger layout of a tracked hand: what each finger is doing, ready to draw.

Shared by the desktop sign window and the web studio. The skeleton is turned upright
(wrist at the bottom, middle finger up) and fitted into a unit box, so the drawing
stays steady while the hand moves around the frame.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import skeleton as sk
from .features import CURLED, EXTENDED, HALF, HandFeatures
from .hand import Hand

FINGER_MN = {"thumb": "Эрхий", "index": "Долоовор", "middle": "Дунд", "ring": "Ядам", "pinky": "Чигчий"}
STATE_MN = {EXTENDED: "тэнийсэн", HALF: "хагас", CURLED: "атгасан"}
PALM_MN = {"camera": "камер руу", "away": "гадагш", "side": "хажуу тийш"}
SIDE_MN = {"Left": "Зүүн гар", "Right": "Баруун гар"}

# Summed flexion that counts as fully bent, for the bend bars.
_FULL_BEND = {"thumb": 110.0, "finger": 230.0}


def upright_points(hand: Hand, aspect: float, mirror: bool) -> np.ndarray:
    """(21, 2) points in 0..1, wrist down and middle knuckle up, aspect preserved."""
    xy = hand.image_pts[:, :2] * [aspect, 1.0]
    if mirror:
        xy[:, 0] = aspect - xy[:, 0]
    up = xy[sk.MIDDLE_MCP] - xy[sk.WRIST]
    angle = np.arctan2(up[0], -up[1])  # rotation that brings `up` to (0, -1)
    c, s = np.cos(angle), np.sin(angle)
    rotated = (xy - xy[sk.WRIST]) @ np.array([[c, -s], [s, c]])
    lo, hi = rotated.min(axis=0), rotated.max(axis=0)
    span = float(max(hi - lo)) or 1.0
    centered = (rotated - (lo + hi) / 2) / span
    return np.asarray(centered * 0.9 + 0.5)


def bends(angles: np.ndarray) -> list[float]:
    """0 = straight, 1 = fully bent, per finger."""
    out = []
    for f, name in enumerate(sk.FINGER_NAMES):
        row = angles[3 * f : 3 * f + 3]
        if name == "thumb":
            out.append(float(np.clip((row[1] + row[2]) / _FULL_BEND["thumb"], 0, 1)))
        else:
            out.append(float(np.clip(row.sum() / _FULL_BEND["finger"], 0, 1)))
    return out


def hand_layout(hand: Hand, feats: HandFeatures, aspect: float, mirror: bool) -> dict[str, Any]:
    """JSON-ready description of one hand's finger layout."""
    angles = feats.angles.reshape(5, 3)
    fingers = []
    for name, bend, row in zip(sk.FINGER_NAMES, bends(feats.angles), angles, strict=True):
        state = feats.finger_states[name]
        fingers.append(
            {
                "name": name,
                "name_mn": FINGER_MN[name],
                "state": state,
                "state_mn": STATE_MN[state],
                "bend": round(bend, 3),
                "angles": [round(float(a)) for a in row],
            }
        )
    side = hand.handedness
    return {
        "id": hand.id,
        "handedness": side,
        "handedness_mn": SIDE_MN.get(side, side),
        "points": np.round(upright_points(hand, aspect, mirror), 4).tolist(),
        "fingers": fingers,
        "extended": feats.extended_count,
        "palm": feats.palm_facing,
        "palm_mn": PALM_MN.get(feats.palm_facing, feats.palm_facing),
    }
