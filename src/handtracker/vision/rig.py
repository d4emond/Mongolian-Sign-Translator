"""An estimated 21-point hand from contour geometry, for drawing, joint angles and gestures.

A silhouette shows where the palm, the wrist and the visible fingertips are. It does not show joints or
depth. The rig fills those in from fixed hand proportions: visible fingers run from their knuckle to the
measured tip, foreshortened fingers bend by the amount that explains their visible length, and hidden
fingers are drawn folded. Treat joint angles as estimates, not measurements.
"""

from __future__ import annotations

import numpy as np

from .. import skeleton as sk
from .types import HandGeometry

# A hand with the wrist at the origin, fingers up (-y) and the thumb on the -x side, in metres.
KNUCKLES = {
    "index": (-0.030, -0.088),
    "middle": (-0.008, -0.092),
    "ring": (0.013, -0.086),
    "pinky": (0.032, -0.075),
}
BONES = {
    "index": (0.040, 0.025, 0.020),
    "middle": (0.045, 0.028, 0.022),
    "ring": (0.042, 0.027, 0.021),
    "pinky": (0.032, 0.020, 0.018),
}
THUMB_BASE = (-0.025, -0.025)
THUMB_BONES = (0.035, 0.030, 0.025)
THUMB_ANGLE = 40.0  # degrees from the axis, before bending
PALM_CENTER = (0.0, -0.050)
PALM_RADIUS = 0.042
FOLD = (70.0, 100.0, 60.0)  # joint bends of a fully folded finger, in degrees
THUMB_FOLD = (0.0, 55.0, 55.0)


def build_rig(
    geometry: HandGeometry, aspect: float, thumb_side: int = 1, palm_to_camera: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """(image_pts, world_pts), both (21, 3).

    `thumb_side`: 1 if the thumb is clockwise of the hand axis on screen, -1 otherwise.
    Hidden and bent fingers curl toward the camera when the palm faces it, away otherwise.
    """
    axis = np.asarray(geometry.axis, dtype=np.float64)
    to_pinky = np.array([-axis[1], axis[0]]) * -thumb_side  # screen direction of the little finger
    scale = geometry.palm_radius / PALM_RADIUS  # frame heights per metre
    center = geometry.palm_center * [aspect, 1.0]
    curl = -1.0 if palm_to_camera else 1.0

    def place(x: float, y: float) -> np.ndarray:
        """Canonical metres -> aspect-true image position."""
        return np.asarray(center + (to_pinky * (x - PALM_CENTER[0]) - axis * (y - PALM_CENTER[1])) * scale)

    flat = np.zeros((21, 2))
    depth = np.zeros(21)  # metres
    flat[sk.WRIST] = place(0.0, 0.0)
    tips = {
        name: tip * [aspect, 1.0]
        for name, tip in zip(geometry.finger_names, geometry.fingertips, strict=True)
    }
    extension = dict(zip(sk.FINGER_NAMES, geometry.extension, strict=True))
    for name, knuckle in KNUCKLES.items():
        chain = sk.FINGERS[name]
        base = place(*knuckle)
        flat[chain[0]] = base
        folded = 1.0 - float(extension[name]) if name in tips else 1.0
        bends = np.radians(np.cumsum(np.array(FOLD) * folded))
        bones = np.array(BONES[name]) * scale
        direction = axis
        if name in tips:
            line = tips[name] - base
            length = float(np.linalg.norm(line))
            shown = float(np.sum(bones * np.cos(bends)))
            if length > 1e-6 and shown > 1e-6:
                direction = line / length
                bones = bones * length / shown  # the projected chain ends exactly on the seen tip
        flat[chain[1:]] = base + np.cumsum(bones * np.cos(bends))[:, None] * direction
        depth[chain[1:]] = curl * np.cumsum(bones * np.sin(bends)) / scale

    chain = sk.FINGERS["thumb"]
    base = place(*THUMB_BASE)
    flat[chain[0]] = base
    if "thumb" in tips:
        share = np.cumsum(THUMB_BONES) / sum(THUMB_BONES)
        flat[chain[1:]] = base + share[:, None] * (tips["thumb"] - base)
    else:
        x, y, angle = *THUMB_BASE, THUMB_ANGLE
        for joint, bone, bend in zip(chain[1:], THUMB_BONES, THUMB_FOLD, strict=True):
            angle -= bend
            x -= bone * float(np.sin(np.radians(angle)))
            y -= bone * float(np.cos(np.radians(angle)))
            flat[joint] = place(x, y)

    world = np.column_stack([(flat - flat[sk.WRIST]) / scale, depth])
    world *= 0.092 / max(float(np.linalg.norm(world[sk.MIDDLE_MCP])), 1e-9)
    image = np.column_stack([flat[:, 0] / aspect, flat[:, 1], depth * scale / aspect])
    image[sk.WRIST, :2] = geometry.wrist  # the wrist is measured, so keep the measurement
    return image, world
