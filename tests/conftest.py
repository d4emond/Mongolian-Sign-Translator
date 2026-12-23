"""Synthetic hand builder: an open hand in rig space
(x right, y down, z away from camera), palm facing the camera, fingers up."""

from __future__ import annotations

import numpy as np
import pytest

from handtracker import skeleton as sk

# MCP knuckle positions (metres) and bone lengths (proximal, middle, distal).
_KNUCKLES = {
    "index": (-0.030, -0.088),
    "middle": (-0.008, -0.092),
    "ring": (0.013, -0.086),
    "pinky": (0.032, -0.075),
}
_LENGTHS = {
    "index": (0.040, 0.025, 0.020),
    "middle": (0.045, 0.028, 0.022),
    "ring": (0.042, 0.027, 0.021),
    "pinky": (0.032, 0.020, 0.018),
}


def make_hand(bends: dict[str, tuple[float, float, float]] | None = None) -> np.ndarray:
    """bends: finger -> (base, middle, distal) bend in degrees. Fingers curl toward the camera (-z)."""
    bends = bends or {}
    pts = np.zeros((21, 3))

    # Thumb: from CMC, angled up-left, bending toward the palm centre (+x) in the image plane.
    cmc = np.array([-0.025, -0.025, 0.0])
    pts[sk.THUMB_CMC] = cmc
    psi = np.radians(40.0)
    b = bends.get("thumb", (0.0, 0.0, 0.0))
    p = cmc
    for i, (length, bend) in enumerate(zip((0.035, 0.030, 0.025), b, strict=False)):
        psi -= np.radians(bend)
        p = p + length * np.array([-np.sin(psi), -np.cos(psi), 0.0])
        pts[sk.FINGERS["thumb"][i + 1]] = p

    for name, (x, y) in _KNUCKLES.items():
        chain = sk.FINGERS[name]
        p = np.array([x, y, 0.0])
        pts[chain[0]] = p
        phi = 0.0
        for i, (length, bend) in enumerate(
            zip(_LENGTHS[name], bends.get(name, (0.0, 0.0, 0.0)), strict=False)
        ):
            phi += np.radians(bend)
            p = p + length * np.array([0.0, -np.cos(phi), -np.sin(phi)])
            pts[chain[i + 1]] = p
    return pts


CURL = (70.0, 100.0, 60.0)
THUMB_CURL = (0.0, 50.0, 50.0)


@pytest.fixture
def open_hand() -> np.ndarray:
    return make_hand()


@pytest.fixture
def fist() -> np.ndarray:
    return make_hand({"thumb": THUMB_CURL, "index": CURL, "middle": CURL, "ring": CURL, "pinky": CURL})


@pytest.fixture
def pointing() -> np.ndarray:
    return make_hand({"thumb": THUMB_CURL, "middle": CURL, "ring": CURL, "pinky": CURL})


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def make_geometry(x=0.5, y=0.5, radius=0.08, tips=5, lumps=0.6):
    """A plausible measured outline around palm centre (x, y): a circle with `tips` fingers above it."""
    from handtracker.vision.types import SIGNATURE_BINS, HandGeometry

    turn = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    contour = np.column_stack([x + radius * np.cos(turn), y + radius * np.sin(turn)])
    across = np.linspace(-radius, radius, tips) if tips else np.empty(0)
    fingertips = np.column_stack([x + across, np.full(tips, y - 2.2 * radius)])
    return HandGeometry(
        contour=contour,
        area=float(np.pi * radius**2),
        palm_center=np.array([x, y]),
        palm_radius=radius,
        wrist=np.array([x, y + 1.3 * radius]),
        axis=np.array([0.0, -1.0]),
        fingertips=fingertips,
        finger_names=list(sk.FINGER_NAMES[:tips]),
        extension=np.array([float(i < tips) for i in range(5)]),
        valleys=np.empty((0, 2)),
        solidity=0.8,
        elongation=1.4,
        signature=np.full(SIGNATURE_BINS, 1.0 + lumps),
    )


def hand_obj(world, hid=1, handedness="Right", mirrored=False, ts=0, image=None, history=None, geometry=None):
    from collections import deque

    from handtracker.hand import Hand

    return Hand(
        id=hid,
        handedness=handedness,
        score=1.0,
        image_pts=np.zeros((21, 3)) if image is None else image,
        world_pts=world,
        timestamp_ms=ts,
        mirrored=mirrored,
        history=deque() if history is None else history,
        geometry=geometry,
    )


POSES = {
    "open_palm": {},
    "fist": {"thumb": THUMB_CURL, "index": CURL, "middle": CURL, "ring": CURL, "pinky": CURL},
    "point": {"thumb": THUMB_CURL, "middle": CURL, "ring": CURL, "pinky": CURL},
    "peace": {"thumb": THUMB_CURL, "ring": CURL, "pinky": CURL},
    "thumbs_up": {"index": CURL, "middle": CURL, "ring": CURL, "pinky": CURL},
}


def pose(name: str) -> np.ndarray:
    if name in POSES:
        return make_hand(POSES[name])
    if name == "ok":
        pts = make_hand({"index": (20.0, 40.0, 30.0)})
    elif name == "pinch":
        pts = make_hand({"index": (20.0, 40.0, 30.0), "middle": CURL, "ring": CURL, "pinky": CURL})
    else:
        raise KeyError(name)
    pts[sk.THUMB_TIP] = pts[sk.INDEX_TIP] + np.array([0.004, 0.0, 0.0])
    return pts
