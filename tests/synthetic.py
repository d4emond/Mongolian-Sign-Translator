"""Draws simple hands and heads as pictures, so the vision code can be tested without a camera.

A drawn hand follows the usual proportions: finger lengths, a narrower wrist and a bare forearm. It has flat
colour with optional noise, so results on it are an upper bound for what a real webcam gives.
"""

from __future__ import annotations

import cv2
import numpy as np

SKIN = (120, 160, 215)  # BGR
WALL = (150, 120, 90)
ALL = ("thumb", "index", "middle", "ring", "pinky")
NAMED = {
    0: (),
    1: ("index",),
    2: ("index", "middle"),
    3: ("index", "middle", "ring"),
    4: ("index", "middle", "ring", "pinky"),
    5: ALL,
}
# Base and tip in palm radii from the palm centre: x toward the thumb side, y toward the fingers.
FINGERS = {
    "thumb": ((0.55, -0.15), (2.02, 0.98), 0.27),
    "index": ((0.62, 0.70), (1.05, 2.86), 0.23),
    "middle": ((0.18, 0.80), (0.24, 3.22), 0.24),
    "ring": ((-0.26, 0.75), (-0.58, 2.95), 0.23),
    "pinky": ((-0.66, 0.55), (-1.28, 2.15), 0.20),
}
WRIST = 1.25


def blank(width: int = 1280, height: int = 720, color: tuple[int, int, int] = WALL) -> np.ndarray:
    return np.full((height, width, 3), color, np.uint8)


def noisy(frame: np.ndarray, sigma: float = 6.0, seed: int = 0) -> np.ndarray:
    noise = np.random.default_rng(seed).normal(0, sigma, frame.shape)
    return np.clip(frame + noise, 0, 255).astype(np.uint8)


def hand_points(
    center: tuple[float, float], radius: float, angle: float = 0.0, right: bool = True
) -> dict[str, np.ndarray]:
    """True pixel positions: "wrist" and each fingertip."""
    local = {"wrist": (0.0, -WRIST), **{name: tip for name, (_b, tip, _w) in FINGERS.items()}}
    return {name: _place(p, center, radius, angle, right) for name, p in local.items()}


def _place(
    p: tuple[float, float], center: tuple[float, float], radius: float, angle: float, right: bool
) -> np.ndarray:
    x, y = (p[0] if right else -p[0]) * radius, -p[1] * radius
    a = np.radians(angle)
    return np.array([center[0] + x * np.cos(a) - y * np.sin(a), center[1] + x * np.sin(a) + y * np.cos(a)])


def draw_hand(
    frame: np.ndarray,
    center: tuple[float, float],
    radius: float,
    fingers: tuple[str, ...] = ALL,
    angle: float = 0.0,
    right: bool = True,
    color: tuple[int, int, int] = SKIN,
    forearm: bool = True,
    arm_length: float = 12.0,
) -> np.ndarray:
    """Draw in place. `angle` turns clockwise in degrees; 0 = fingers up.

    `right=True` is a right hand with its palm to an unmirrored camera: thumb on the image right.
    """

    def at(x: float, y: float) -> tuple[int, int]:
        px = _place((x, y), center, radius, angle, right)
        return round(px[0]), round(px[1])

    def line(a: tuple[float, float], b: tuple[float, float], half_width: float) -> None:
        cv2.line(frame, at(*a), at(*b), color, max(1, round(2 * half_width * radius)), cv2.LINE_AA)

    cv2.circle(frame, (round(center[0]), round(center[1])), round(radius), color, -1, cv2.LINE_AA)
    corners = [(-0.86, 0.72), (0.86, 0.72), (0.84, -0.4), (0.62, -WRIST), (-0.62, -WRIST), (-0.84, -0.4)]
    cv2.fillPoly(frame, [np.array([at(*c) for c in corners])], color, cv2.LINE_AA)
    for name in fingers:
        base, tip, half_width = FINGERS[name]
        d = np.subtract(tip, base)
        end = np.subtract(tip, d / np.linalg.norm(d) * half_width)  # round caps add half a width
        line(base, (float(end[0]), float(end[1])), half_width)
    if forearm:
        shape = [(-0.6, -1.1), (0.6, -1.1), (0.85, -arm_length), (-0.85, -arm_length)]
        cv2.fillPoly(frame, [np.array([at(*c) for c in shape])], color, cv2.LINE_AA)
    return frame


def draw_head(
    frame: np.ndarray,
    center: tuple[float, float],
    width: float,
    color: tuple[int, int, int] = SKIN,
    neck: bool = True,
    eyes: bool = True,
) -> np.ndarray:
    x, y = center
    if neck:
        cv2.rectangle(
            frame,
            (round(x - 0.28 * width), round(y)),
            (round(x + 0.28 * width), round(y + 1.0 * width)),
            color,
            -1,
        )
    cv2.ellipse(frame, (round(x), round(y)), (round(width / 2), round(0.67 * width)), 0, 0, 360, color, -1)
    if not eyes:  # a face in shadow or behind glare
        return frame
    dark = (40, 40, 45)
    for side in (-1, 1):
        eye = (round(x + side * 0.2 * width), round(y - 0.12 * width))
        cv2.ellipse(frame, eye, (round(0.09 * width), round(0.05 * width)), 0, 0, 360, dark, -1)
    mouth = (round(x), round(y + 0.3 * width))
    cv2.ellipse(frame, mouth, (round(0.13 * width), round(0.035 * width)), 0, 0, 360, (80, 70, 150), -1)
    return frame
