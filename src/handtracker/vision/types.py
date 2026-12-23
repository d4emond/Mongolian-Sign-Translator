"""Plain data passed between the vision steps and the rest of the app.

Coordinates: "image coords" are 0..1 of the frame (x by width, y by height). "Aspect-true" values are
measured in frame heights, i.e. (x * aspect, y), so distances and angles are not stretched.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SIGNATURE_BINS = 16

HsvColor = tuple[int, int, int]


@dataclass
class SegmentationSettings:
    """How hand pixels are separated from everything else. All values can be changed while running."""

    mode: str = "skin"  # "skin" (bare hands) | "glove" (a coloured glove or band per hand)
    process_width: int = 480  # frames are scaled down to this width before any processing
    sensitivity: float = 0.5  # 0 strict .. 1 permissive: widens or narrows the colour ranges
    # Skin ranges in OpenCV units (H 0-179, others 0-255). A pixel must be inside both colour spaces.
    hsv_low: HsvColor = (0, 30, 50)
    hsv_high: HsvColor = (25, 190, 255)
    hue_wrap: int = 165  # reddish skin wraps around hue 0: hues from here up also count
    ycrcb_low: HsvColor = (40, 133, 77)
    ycrcb_high: HsvColor = (255, 180, 135)
    # Running-average background: still, skin-coloured furniture and walls are ignored.
    use_background: bool = True
    background_rate: float = 0.01  # how fast the background follows slow light changes
    background_threshold: int = 22  # grey-level change that counts as "not background"
    morph_kernel: int = 5  # pixels, at process_width
    min_area: float = 0.004  # smallest hand, as a fraction of the frame area
    max_area: float = 0.35
    # HSV colour of the glove on each hand (the signer's own left and right), for mode="glove".
    glove_left: HsvColor | None = None
    glove_right: HsvColor | None = None
    glove_tolerance: HsvColor = (12, 70, 80)


@dataclass
class HandGeometry:
    """What one hand's outline shows. Nothing here is guessed beyond the visible contour, except
    `finger_names`, which is the most plausible assignment of the visible fingers."""

    contour: np.ndarray  # (N, 2) image coords
    area: float  # fraction of the frame area
    palm_center: np.ndarray  # (2,) image coords: centre of the largest circle inside the hand
    palm_radius: float  # radius of that circle, in frame heights: the scale reference
    wrist: np.ndarray  # (2,) image coords
    axis: np.ndarray  # (2,) aspect-true unit vector from the wrist through the palm
    fingertips: np.ndarray  # (K, 2) image coords
    finger_names: list[str]  # K names from skeleton.FINGER_NAMES, same order as fingertips
    extension: np.ndarray  # (5,) thumb..pinky: 0 folded or hidden .. 1 fully visible length
    valleys: np.ndarray  # (M, 2) image coords: convexity-defect points between fingers
    solidity: float  # contour area / convex hull area
    elongation: float  # long / short side of the tightest rotated box
    # Distance from the palm centre to the outline in SIGNATURE_BINS directions, in palm radii,
    # starting at `axis` and going clockwise on screen. Independent of position, size and rotation.
    signature: np.ndarray = field(default_factory=lambda: np.zeros(SIGNATURE_BINS))
    touches_edge: bool = False  # part of the hand is outside the frame

    @property
    def finger_count(self) -> int:
        return len(self.fingertips)


@dataclass
class DetectedHead:
    """Reference point for sign locations (forehead, chin, chest). Found by rules, not a face model."""

    center: np.ndarray  # (2,) image coords
    width: float  # fraction of the frame width
    score: float = 1.0  # 0..1: how head-like the blob is
    source: str = "blob"  # "blob" seen now | "memory" seen recently | "frame" assumed from the framing
