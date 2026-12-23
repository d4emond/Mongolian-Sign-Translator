"""Optical flow of one image region: how far did this hand move between two frames?

Used to carry a hand through a short segmentation dropout. Pyramidal Lucas-Kanade solves a small
least-squares problem per point on the two images, so there is no model and nothing to train.
"""

from __future__ import annotations

import cv2
import numpy as np

MAX_POINTS = 40
MIN_POINTS = 6
MIN_AGREEMENT = 0.4  # share of the points that must survive the forward-backward check
MAX_ROUND_TRIP = 1.0  # pixels: a point tracked forth and back must land this close to its start
FLOW_WIDTH = 320  # frames are compared at this width

_WINDOW = (15, 15)
_LEVELS = 3
_STOP = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03)


def small_gray(frame_bgr: np.ndarray, width: int = FLOW_WIDTH) -> np.ndarray:
    """Grey copy of a frame, scaled down for optical flow."""
    h, w = frame_bgr.shape[:2]
    if w > width:
        size = (width, max(1, round(h * width / w)))
        frame_bgr = cv2.resize(frame_bgr, size, interpolation=cv2.INTER_AREA)
    if frame_bgr.ndim == 2:
        return np.asarray(frame_bgr)
    return np.asarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY))


def _follow(a: np.ndarray, b: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Where `points` of image `a` are in image `b`, and which of them were found."""
    moved, found, _ = cv2.calcOpticalFlowPyrLK(
        a, b, points, None, winSize=_WINDOW, maxLevel=_LEVELS, criteria=_STOP
    )
    if moved is None or found is None:
        return None
    return np.asarray(moved, dtype=np.float32), np.asarray(found).ravel() == 1


def region_flow(previous: np.ndarray, current: np.ndarray, region: np.ndarray) -> np.ndarray | None:
    """Median displacement (dx, dy in image coords, 0..1) of the texture inside `region`.

    `region` is a polygon of (N, 2) image coords in the previous frame. Returns None when there is
    too little texture or the points disagree, so callers can fall back to another estimate.
    """
    if previous.shape != current.shape or len(region) < 3:
        return None
    h, w = previous.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    polygon = np.round(np.asarray(region, dtype=np.float64)[:, :2] * [w, h]).astype(np.int32)
    cv2.fillPoly(mask, [polygon.reshape(-1, 1, 2)], 255)
    points = cv2.goodFeaturesToTrack(previous, MAX_POINTS, 0.01, 4, mask=mask)
    if points is None or len(points) < MIN_POINTS:
        return None
    points = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    forward = _follow(previous, current, points)
    if forward is None:
        return None
    moved, found = forward
    backward = _follow(current, previous, moved)
    if backward is None:
        return None
    back, returned = backward
    round_trip = np.linalg.norm((back - points).reshape(-1, 2), axis=1)
    good = found & returned & (round_trip < MAX_ROUND_TRIP)
    if good.sum() < max(MIN_POINTS, MIN_AGREEMENT * len(points)):
        return None
    shift = np.median((moved - points).reshape(-1, 2)[good], axis=0)
    return np.asarray(shift / [w, h], dtype=np.float64)
