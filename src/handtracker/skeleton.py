"""Hand rig topology: 21 points named after hand anatomy.

The points are estimated from the hand's outline (vision/rig.py): the wrist and visible fingertips are
measured, the joints between them follow from typical hand proportions.

This is the single source of truth for joint indices and bones. Every other
module (rendering, features, gestures) should refer to these names instead of
raw numbers.
"""

from __future__ import annotations

import itertools

WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

NUM_LANDMARKS = 21

LANDMARK_NAMES: list[str] = [
    "WRIST",
    "THUMB_CMC",
    "THUMB_MCP",
    "THUMB_IP",
    "THUMB_TIP",
    "INDEX_MCP",
    "INDEX_PIP",
    "INDEX_DIP",
    "INDEX_TIP",
    "MIDDLE_MCP",
    "MIDDLE_PIP",
    "MIDDLE_DIP",
    "MIDDLE_TIP",
    "RING_MCP",
    "RING_PIP",
    "RING_DIP",
    "RING_TIP",
    "PINKY_MCP",
    "PINKY_PIP",
    "PINKY_DIP",
    "PINKY_TIP",
]

FINGER_NAMES: tuple[str, ...] = ("thumb", "index", "middle", "ring", "pinky")

# Each finger's chain from its base joint to its tip.
FINGERS: dict[str, list[int]] = {
    "thumb": [THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP],
    "index": [INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP],
    "middle": [MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP],
    "ring": [RING_MCP, RING_PIP, RING_DIP, RING_TIP],
    "pinky": [PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP],
}

FINGERTIPS: list[int] = [chain[-1] for chain in FINGERS.values()]

# The grey frame of the palm.
PALM_BONES: list[tuple[int, int]] = [
    (WRIST, THUMB_CMC),
    (WRIST, INDEX_MCP),
    (INDEX_MCP, MIDDLE_MCP),
    (MIDDLE_MCP, RING_MCP),
    (RING_MCP, PINKY_MCP),
    (WRIST, PINKY_MCP),
]

# Bones inside each finger: consecutive pairs along the chain.
FINGER_BONES: dict[str, list[tuple[int, int]]] = {
    name: list(itertools.pairwise(chain)) for name, chain in FINGERS.items()
}

# Joints drawn red in the rig: the wrist and the knuckles.
KNUCKLES: list[int] = [WRIST, THUMB_CMC, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]

# (previous, joint, next) triples for the 15 flexion angles: 3 per finger.
# The wrist acts as the "previous" point for each finger's base joint.
FLEXION_JOINTS: list[tuple[int, int, int]] = []
for _chain in FINGERS.values():
    _points = [WRIST, *_chain]
    for _i in range(1, 4):
        FLEXION_JOINTS.append((_points[_i - 1], _points[_i], _points[_i + 1]))
