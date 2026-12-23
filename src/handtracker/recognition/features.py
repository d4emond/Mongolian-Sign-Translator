"""One frame of signing as numbers: where each hand is and what its outline looks like.

Every column is a measurement (a position, a length ratio, an angle), never the output of a trained
model. Positions are measured from the head in head widths, so they do not depend on camera distance
or image size. Column layout (also in docs/TEMPLATE_FORMAT.md):

    0..36   left hand slot      37..73  right hand slot      74..76  both hands

A slot holds presence, palm position, finger extension and bend, finger count, palm direction and
facing, outline shape, a 16-direction outline profile and velocity.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from .. import skeleton as sk
from ..vision.types import SIGNATURE_BINS, DetectedHead

if TYPE_CHECKING:
    from ..features import HandFeatures
    from ..hand import Hand
    from ..pipeline import FrameResult

FEATURE_VERSION = 3
SLOTS = ("Left", "Right")

# (first column inside a slot, number of columns)
PRESENT = (0, 1)  # 1 seen, 0.5 predicted through a brief tracking loss, 0 absent
POSITION = (1, 2)  # palm centre from the head, in head widths (x right, y down)
EXTENSION = (3, 5)  # thumb..pinky, 0 folded or hidden .. 1 fully visible
BENDS = (8, 5)  # thumb..pinky, summed joint bend / FULL_BEND
COUNT = (13, 1)  # visible fingers / 5
AXIS = (14, 2)  # unit vector wrist -> palm on screen
FACING = (16, 1)  # -1 palm to the camera .. 1 palm away
SHAPE = (17, 2)  # solidity, elongation / 3
SIGNATURE = (19, SIGNATURE_BINS)  # outline distance in palm radii / 3
VELOCITY = (19 + SIGNATURE_BINS, 2)  # head widths per second / FAST
SLOT_WIDTH = 19 + SIGNATURE_BINS + 2
PAIR = 2 * SLOT_WIDTH  # right palm minus left palm (x, y) and their distance, in head widths
WIDTH = PAIR + 3

# Importance of each group in the distance between two frames. Chosen by hand from what the contour
# measures reliably: position and outline count most, bend and facing (estimates) least.
GROUP_WEIGHTS: dict[tuple[int, int], float] = {
    PRESENT: 3.0,
    POSITION: 1.0,
    EXTENSION: 0.35,
    BENDS: 0.10,
    COUNT: 1.0,
    AXIS: 0.35,
    FACING: 0.05,
    SHAPE: 0.5,
    SIGNATURE: 0.25,
    VELOCITY: 1.0,
}
PAIR_WEIGHT = 0.15

REST_BELOW = 3.5  # a palm this many head widths below the head centre is resting
FULL_BEND = np.array([110.0, 230.0, 230.0, 230.0, 230.0])  # degrees, thumb..pinky
FAST = 8.0  # head widths per second that counts as full speed
ONE_HANDED = 0.25  # below this share of two-hand frames a sign counts as one-handed
STEPS = 24  # every movement is resampled to this many steps before matching
# Used when no head has been located: where a head normally is in a webcam picture.
FRAME_HEAD = DetectedHead(np.array([0.5, 0.3]), 0.15, 0.0, "frame")


def make_weights() -> np.ndarray:
    slot = np.zeros(SLOT_WIDTH)
    for (start, size), weight in GROUP_WEIGHTS.items():
        slot[start : start + size] = weight
    return np.asarray(np.r_[slot, slot, np.full(3, PAIR_WEIGHT)])


WEIGHTS = make_weights()


def column(group: tuple[int, int], slot: int = 0) -> slice:
    """Columns of one feature group in one hand slot."""
    start = slot * SLOT_WIDTH + group[0]
    return slice(start, start + group[1])


# ---------------------------------------------------------------- one frame


def _palm(hand: Hand, aspect: float) -> tuple[np.ndarray, float, np.ndarray]:
    """Palm centre and radius (aspect-true) and the wrist -> palm direction."""
    geometry = hand.geometry
    if geometry is not None:
        return geometry.palm_center * [aspect, 1.0], max(geometry.palm_radius, 1e-6), geometry.axis
    points = hand.image_pts[:, :2] * [aspect, 1.0]
    wrist = points[sk.WRIST]
    knuckles = points[[sk.INDEX_MCP, sk.MIDDLE_MCP, sk.RING_MCP, sk.PINKY_MCP]].mean(axis=0)
    direction = knuckles - wrist
    length = float(np.linalg.norm(direction))
    axis = direction / length if length > 1e-9 else np.array([0.0, -1.0])
    return wrist + 0.6 * direction, max(0.45 * length, 1e-6), axis


def _rig_signature(
    hand: Hand, aspect: float, center: np.ndarray, radius: float, axis: np.ndarray
) -> np.ndarray:
    """Outline profile from the 21 points, for hands that come without a contour."""
    points = hand.image_pts[:, :2] * [aspect, 1.0]
    bones = [*sk.PALM_BONES, *(bone for chain in sk.FINGER_BONES.values() for bone in chain)]
    along = np.linspace(0, 1, 9)[:, None]
    samples = np.concatenate([points[a] + (points[b] - points[a]) * along for a, b in bones]) - center
    reach = np.linalg.norm(samples, axis=1) / radius
    turn = np.arctan2(samples[:, 1], samples[:, 0]) - math.atan2(axis[1], axis[0])
    bins = np.round(turn / (2 * np.pi / SIGNATURE_BINS)).astype(int) % SIGNATURE_BINS
    out = np.ones(SIGNATURE_BINS)
    np.maximum.at(out, bins, reach)
    return out


def _slot(hand: Hand, feats: HandFeatures, head: DetectedHead, aspect: float) -> np.ndarray:
    unit = max(head.width * aspect, 1e-6)
    center, radius, axis = _palm(hand, aspect)
    angles = feats.angles.reshape(5, 3)
    bends = np.r_[angles[0, 1:].sum(), angles[1:].sum(axis=1)] / FULL_BEND
    geometry = hand.geometry
    if geometry is not None:
        extension, count = geometry.extension, geometry.finger_count / 5
        shape, signature = (geometry.solidity, geometry.elongation / 3), geometry.signature
    else:
        extension = 1 - np.clip(bends, 0, 1)
        count = float(np.sum(extension > 0.6)) / 5
        shape, signature = (0.8, 0.5), _rig_signature(hand, aspect, center, radius, axis)
    velocity = np.asarray(feats.velocity) * [aspect, 1.0] / unit / FAST
    values = np.r_[
        0.5 if hand.coasting else 1.0,
        np.clip((center - head.center * [aspect, 1.0]) / unit, -6, 6),
        np.clip(extension, 0, 1),
        np.clip(bends, 0, 1.2),
        count,
        axis,
        feats.palm_normal[2],
        np.clip(shape, 0, 1.5),
        np.clip(np.asarray(signature) / 3, 0, 1.5),
        np.clip(velocity, -1, 1),
    ]
    return np.asarray(values)


def frame_vector(result: FrameResult, aspect: float) -> np.ndarray | None:
    """Features of one frame, or None when no hand is in signing space."""
    head = result.head or FRAME_HEAD
    hands = sorted(result.hands, key=lambda h: h.image_pts[sk.WRIST, 0])[:2]
    labels = [h.handedness for h in hands]
    if len(hands) == 2 and labels[0] == labels[1]:
        # Unclear which hand is which: a mirrored picture shows the left hand on the left.
        labels = list(SLOTS) if hands[0].mirrored else list(SLOTS[::-1])
    out = np.zeros(WIDTH)
    active = 0
    for hand, label in zip(hands, labels, strict=True):
        if label not in SLOTS or hand.id not in result.feats:
            continue
        values = _slot(hand, result.feats[hand.id], head, aspect)
        if values[POSITION[0] + 1] > REST_BELOW or not np.isfinite(values).all():
            continue  # a resting hand takes no part in the sign
        start = SLOTS.index(label) * SLOT_WIDTH
        out[start : start + SLOT_WIDTH] = values
        active += 1
    if not active:
        return None
    if active == 2:
        gap = out[column(POSITION, 1)] - out[column(POSITION, 0)]
        out[PAIR:] = [*gap, float(np.linalg.norm(gap))]
    return out


# ---------------------------------------------------------------- whole movements


def seen(vector: np.ndarray) -> bool:
    """True if at least one hand was measured in this frame, not only predicted."""
    return bool(max(vector[0], vector[SLOT_WIDTH]) > 0.75)


def mirror(frames: np.ndarray) -> np.ndarray:
    """The same movement seen in a mirror, so a left-handed signer matches right-handed examples."""
    out = np.array(frames, dtype=np.float64, copy=True)
    out[..., :SLOT_WIDTH], out[..., SLOT_WIDTH:PAIR] = (
        np.asarray(frames)[..., SLOT_WIDTH:PAIR],
        np.asarray(frames)[..., :SLOT_WIDTH],
    )
    turned = -np.arange(SIGNATURE_BINS) % SIGNATURE_BINS  # clockwise becomes counter-clockwise
    for slot in range(2):
        for group in (POSITION, AXIS, VELOCITY):
            out[..., slot * SLOT_WIDTH + group[0]] *= -1
        columns = column(SIGNATURE, slot)
        out[..., columns] = out[..., columns][..., turned]
    # The hands swapped sides, so (right - left) keeps its x and flips its y.
    out[..., PAIR + 1] *= -1
    return out


def canonical(frames: np.ndarray) -> np.ndarray:
    """Put a one-handed movement in one fixed slot.

    A contour alone often cannot tell a left hand from a right one, and the label may flip during a
    sign. For a one-handed sign it does not matter, so the label is dropped.
    """
    frames = np.asarray(frames, dtype=np.float64)
    present = np.stack([frames[:, 0] > 0, frames[:, SLOT_WIDTH] > 0], axis=1)
    if present.all(axis=1).mean() >= ONE_HANDED:
        return frames
    main = int(present[:, 1].sum() >= present[:, 0].sum())
    use = np.where(present[:, main], main, 1 - main)
    out = np.zeros_like(frames)
    out[:, SLOT_WIDTH:PAIR] = np.where(use[:, None] == 1, frames[:, SLOT_WIDTH:PAIR], frames[:, :SLOT_WIDTH])
    return out


def smooth(frames: np.ndarray) -> np.ndarray:
    """Light [1 2 1] / 4 smoothing over time, only where the same hands stay in view."""
    if len(frames) < 3:
        return frames
    hands = frames[:, [0, SLOT_WIDTH]] > 0
    steady = (hands[:-2] == hands[1:-1]).all(axis=1) & (hands[2:] == hands[1:-1]).all(axis=1)
    out = frames.copy()
    blurred = 0.25 * frames[:-2] + 0.5 * frames[1:-1] + 0.25 * frames[2:]
    out[1:-1][steady] = blurred[steady]
    return np.asarray(out)


def resample(frames: np.ndarray, steps: int = STEPS) -> np.ndarray:
    """(T, D) -> (steps, D) by linear interpolation over time."""
    frames = np.asarray(frames, dtype=np.float64)
    if len(frames) == 1:
        return np.repeat(frames, steps, axis=0)
    position = np.linspace(0, len(frames) - 1, steps)
    lower = np.floor(position).astype(int)
    upper = np.minimum(lower + 1, len(frames) - 1)
    share = (position - lower)[:, None]
    return np.asarray(frames[lower] * (1 - share) + frames[upper] * share)


def prepare(frames: np.ndarray) -> np.ndarray:
    """A recorded movement as the fixed-length sequence the matcher compares."""
    return resample(smooth(canonical(frames)))
