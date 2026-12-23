"""Draws the measured outline, the estimated hand rig and the HUD onto frames (Section 4).

Outline, palm circle, fingertips and valleys are what the camera image shows. The coloured rig over
them is estimated from that outline.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from . import skeleton as sk
from .config import Config
from .features import CURLED, EXTENDED, HandFeatures
from .hand import Hand
from .vision.types import HandGeometry

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (60, 60, 255)
GREEN = (90, 230, 90)
OUTLINE = (220, 220, 120)  # measured contour
VALLEY = (255, 160, 60)  # gaps between fingers

_STATE_GLYPH = {EXTENDED: "+", CURLED: "-"}


@dataclass
class DebugFlags:
    show_indices: bool = False
    show_bbox: bool = False
    show_features: bool = True
    show_outline: bool = True  # contour, palm circle, fingertips and valleys
    show_world: bool = False  # 3D side view of the first hand
    show_profile: bool = False  # per-stage timings


class Renderer:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.flags = DebugFlags()
        self._joint_color: dict[int, tuple[int, int, int]] = {}
        for name, chain in sk.FINGERS.items():
            for idx in chain:
                self._joint_color[idx] = cfg.finger_colors[name]
        for idx in sk.KNUCKLES:
            self._joint_color[idx] = cfg.knuckle_color

    # ---- per hand -------------------------------------------------------

    def draw_hand(
        self, frame: np.ndarray, hand: Hand, feats: HandFeatures | None = None, pose: str | None = None
    ) -> None:
        h, w = frame.shape[:2]
        px = np.column_stack([hand.image_pts[:, 0] * w, hand.image_pts[:, 1] * h])
        pts = px.round().astype(int)

        # Size everything from the hand's on-screen palm width, so far hands stay readable.
        palm_px = float(np.linalg.norm(px[sk.INDEX_MCP] - px[sk.PINKY_MCP])) or 1.0
        thickness = int(np.clip(palm_px / 18, 2, 10))
        base_radius = np.clip(palm_px / 12, 3, 16)
        if hand.coasting:  # carried over a brief loss, not seen in this frame
            thickness, base_radius = max(1, thickness // 2), base_radius * 0.6
        if self.flags.show_outline and hand.geometry is not None:
            self._draw_outline(frame, hand.geometry, hand.coasting)

        for a, b in sk.PALM_BONES:
            cv2.line(frame, tuple(pts[a]), tuple(pts[b]), self.cfg.palm_color, thickness, cv2.LINE_AA)
        for name, bones in sk.FINGER_BONES.items():
            color = self.cfg.finger_colors[name]
            for a, b in bones:
                cv2.line(frame, tuple(pts[a]), tuple(pts[b]), color, thickness, cv2.LINE_AA)

        # Image z is depth relative to the wrist, roughly in x units: negative = closer.
        # Closer joints get drawn slightly bigger. Draw far joints first so near ones sit on top.
        z = hand.image_pts[:, 2]
        for idx in np.argsort(-z):
            r = round(base_radius * float(np.clip(1.0 - z[idx] * 4.0, 0.7, 1.6)))
            cv2.circle(frame, tuple(pts[idx]), r, self._joint_color[idx], -1, cv2.LINE_AA)
            cv2.circle(frame, tuple(pts[idx]), r, WHITE, 1, cv2.LINE_AA)

        if self.flags.show_indices:
            for idx, p in enumerate(pts):
                _text(frame, str(idx), (p[0] + 6, p[1] - 6), 0.4)

        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        if self.flags.show_bbox:
            cv2.rectangle(frame, (x0 - 10, y0 - 10), (x1 + 10, y1 + 10), WHITE, 1, cv2.LINE_AA)

        lines = [f"#{hand.id} {hand.handedness} {hand.score:.2f}"]
        if pose:
            lines.append(f"[{pose}]")
        if feats is not None and self.flags.show_features:
            fingers = " ".join(
                f"{n[0].upper()}{_STATE_GLYPH.get(s, '~')}" for n, s in feats.finger_states.items()
            )
            lines += [
                fingers,
                f"palm: {feats.palm_facing}",
                f"pinch: {feats.pinch['index']:.2f}",
            ]
        wx, wy = pts[sk.WRIST]
        y = min(wy + 28, h - 18 * len(lines))
        for line in lines:
            _text(frame, line, (max(wx - 40, 4), y), 0.5)
            y += 18

    def _draw_outline(self, frame: np.ndarray, geometry: HandGeometry, coasting: bool) -> None:
        h, w = frame.shape[:2]

        def px(points: np.ndarray) -> np.ndarray:
            return np.asarray(np.round(np.asarray(points).reshape(-1, 2) * [w, h]).astype(np.int32))

        def dots(points: np.ndarray, radius: int, color: tuple[int, int, int], filled: int) -> None:
            for x, y in px(points).tolist():
                cv2.circle(frame, (x, y), radius, color, filled, cv2.LINE_AA)

        width = 1 if coasting else 2
        if len(geometry.contour) >= 3:
            outline = px(geometry.contour).reshape(-1, 1, 2)
            cv2.polylines(frame, [outline], True, OUTLINE, width, cv2.LINE_AA)
        palm = max(2, round(geometry.palm_radius * h))
        dots(geometry.palm_center, palm, OUTLINE, 1)
        dots(geometry.wrist, max(4, palm // 6), OUTLINE, width)
        dots(geometry.fingertips, max(6, palm // 4), WHITE, width)
        dots(geometry.valleys, max(3, palm // 10), VALLEY, -1)

    # ---- 3D side view ---------------------------------------------------

    def draw_world_view(self, frame: np.ndarray, hand: Hand, t_s: float, size: int = 240) -> None:
        """Inset in the bottom-right corner: the hand's estimated 3D rig, slowly
        turning around the vertical axis so depth is visible."""
        h, w = frame.shape[:2]
        size = min(size, h // 2, w // 3)
        x0, y0 = w - size - 10, h - size - 50
        roi = frame[y0 : y0 + size, x0 : x0 + size]
        roi[:] = (roi * 0.35).astype(roi.dtype)  # darken the background
        cv2.rectangle(frame, (x0, y0), (x0 + size, y0 + size), (90, 90, 90), 1, cv2.LINE_AA)

        pts = hand.world_pts - hand.world_pts.mean(axis=0)
        a = t_s * 0.8  # radians; about one turn per 8 s
        rot = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        pts = pts @ rot.T
        scale = size / 0.22  # pixels per metre: a hand is ~0.2 m
        px = (
            np.column_stack([pts[:, 0] * scale + x0 + size / 2, pts[:, 1] * scale + y0 + size / 2])
            .round()
            .astype(int)
        )
        depth = pts[:, 2]

        bones = [(a_, b_, self.cfg.palm_color) for a_, b_ in sk.PALM_BONES]
        for name, fb in sk.FINGER_BONES.items():
            bones += [(a_, b_, self.cfg.finger_colors[name]) for a_, b_ in fb]
        # Painter's algorithm: far bones first.
        for a_, b_, color in sorted(bones, key=lambda b: -(depth[b[0]] + depth[b[1]])):
            cv2.line(frame, tuple(px[a_]), tuple(px[b_]), color, 3, cv2.LINE_AA)
        for idx in np.argsort(-depth):
            cv2.circle(frame, tuple(px[idx]), 4, self._joint_color[idx], -1, cv2.LINE_AA)
        _text(frame, f"3D  #{hand.id} {hand.handedness}", (x0 + 6, y0 + 18), 0.45)

    def draw_profile(self, frame: np.ndarray, timings: dict[str, float]) -> None:
        _h, w = frame.shape[:2]
        lines = [f"{k:<9}{v:5.1f} ms" for k, v in timings.items()]
        y = 24
        for line in lines:
            _text(frame, line, (w - 190, y), 0.5)
            y += 20

    # ---- HUD ------------------------------------------------------------

    def draw_hud(self, frame: np.ndarray, status: HudStatus) -> None:
        rows = [
            f"FPS {status.fps:5.1f}   detect {status.detect_ms:4.1f} ms ({status.detector_mode})",
            f"hands {status.hands}   classifier {status.classifier}",
            f"smooth {'on' if status.smoothing else 'off'}  mirror {'on' if status.mirror else 'off'}",
        ]
        y = 24
        for row in rows:
            _text(frame, row, (10, y), 0.55)
            y += 22

        cmd = "commands ARMED" if status.commands_armed else "commands off"
        _text(frame, cmd, (10, y), 0.55, RED if status.commands_armed else WHITE)
        y += 30

        for warning in status.warnings:
            _text(frame, warning, (10, y), 0.7, RED, 2)
            y += 30

        if status.event:
            _text(frame, status.event, (10, y), 1.0, GREEN, 2)
            y += 34

        if status.rec_line:
            _text(frame, status.rec_line, (10, y), 0.6, RED if status.recording else WHITE)

        h = frame.shape[0]
        _text(
            frame,
            "Q quit  L labels  B box  F features  W 3D  P timings  S smooth  M mirror  C commands  N camera",
            (10, h - 30),
            0.45,
        )
        _text(frame, "R record  V static/sequence  0-9 pick label", (10, h - 12), 0.45)


@dataclass
class HudStatus:
    fps: float = 0.0
    detect_ms: float = 0.0
    detector_mode: str = "skin"
    hands: int = 0
    classifier: str = "rules"
    smoothing: bool = True
    mirror: bool = True
    commands_armed: bool = False
    event: str | None = None
    recording: bool = False
    rec_line: str | None = None
    warnings: list[str] = field(default_factory=list)


def _text(
    frame: np.ndarray,
    text: str,
    org: tuple[int, int],
    scale: float,
    color: tuple[int, int, int] = WHITE,
    thickness: int = 1,
) -> None:
    x, y = int(org[0]), int(org[1])
    # Outline with same-weight offset copies: in OpenCV 5 a thicker stroke also makes
    # glyphs wider, so a thick black pass doesn't line up with the coloured text.
    for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1), (0, 2), (2, 0), (0, -2), (-2, 0)):
        cv2.putText(frame, text, (x + dx, y + dy), FONT, scale, BLACK, thickness, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), FONT, scale, color, thickness, cv2.LINE_AA)
