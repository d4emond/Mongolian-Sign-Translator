"""Sign-only camera and video window. All controls act inside the preview.

The preview shows the estimated finger rig on every hand, a finger-layout card per hand, the closest
saved signs with their distances, and the text so far. For dictionary videos, manual correction and
the template manager, use `handtracker studio`.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import skeleton as sk
from .camera import CameraError, open_camera
from .config import DEFAULT_FINGER_COLORS, Config
from .hand import mirror_hand
from .layout import hand_layout
from .pipeline import FrameResult, Pipeline
from .recognition.features import frame_vector
from .recognition.matcher import THRESHOLD, Match, Matcher
from .recognition.segmenter import Segment, Segmenter
from .recognition.templates import (
    BACKGROUND,
    LABELS,
    TEMPLATES,
    TemplateStore,
    valid_label,
    valid_session,
)
from .recognition.transcript import Transcript
from .renderer import Renderer

TITLE = "Mongolian Sign Language"
SETUP = "No saved examples yet, so nothing can be recognized. Record some with --session day1"
FONT_NAMES = (
    "DejaVuSans.ttf",
    "segoeui.ttf",
    "arial.ttf",
    "Arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
)

# Panel styling (BGR for OpenCV, RGB for text).
PANEL = (28, 24, 22)
ACCENT = (90, 230, 90)
MUTED_RGB = (170, 176, 186)
TEXT_RGB = (240, 242, 245)


@dataclass
class Fonts:
    small: ImageFont.FreeTypeFont
    body: ImageFont.FreeTypeFont
    big: ImageFont.FreeTypeFont


def load_font() -> Fonts:
    for name in FONT_NAMES:
        try:
            return Fonts(*(ImageFont.truetype(name, size) for size in (14, 17, 34)))
        except OSError:
            continue
    raise ValueError("Install a Cyrillic font (DejaVu Sans or Arial) for the sign preview.")


@dataclass
class Hud:
    matches: list[Match] = field(default_factory=list)  # closest signs for the last movement
    accepted: str | None = None  # the sign that was added to the text
    text: str = ""
    help: str = "D дэлгэрэнгүй   M толь   C арилгах   Q гарах"
    notes: list[str] = field(default_factory=list)


def _panel(canvas: np.ndarray, x0: int, y0: int, x1: int, y1: int, alpha: float = 0.72) -> None:
    h, w = canvas.shape[:2]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 <= x0 or y1 <= y0:
        return
    roi = canvas[y0:y1, x0:x1]
    roi[:] = (roi * (1 - alpha) + np.array(PANEL) * alpha).astype(roi.dtype)


CARD_CHROME = 40 + 5 * 22 + 12  # title, five finger rows and padding around the skeleton


def draw_layout_card(
    canvas: np.ndarray,
    layout: dict,
    x: int,
    y: int,
    w: int,
    texts: list[tuple],
    colors: dict,
    max_h: int | None = None,
) -> int:
    """One hand's finger layout: upright skeleton plus a bend bar per finger. Returns height."""
    size = w - 24 if max_h is None else max(60, min(w - 24, max_h - CARD_CHROME))
    rows_h = 5 * 22
    h = 40 + size + rows_h + 12
    _panel(canvas, x, y, x + w, y + h)
    texts.append(((x + 12, y + 10), f"{layout['handedness_mn']} · {layout['palm_mn']}", "body", TEXT_RGB))

    ox, oy = x + (w - size) // 2, y + 36
    pts = (np.asarray(layout["points"]) * size + [ox, oy]).round().astype(int)
    for a, b in sk.PALM_BONES:
        cv2.line(canvas, tuple(pts[a]), tuple(pts[b]), (150, 150, 150), 3, cv2.LINE_AA)
    for name, bones in sk.FINGER_BONES.items():
        for a, b in bones:
            cv2.line(canvas, tuple(pts[a]), tuple(pts[b]), colors[name], 4, cv2.LINE_AA)
    for idx, p in enumerate(pts):
        color = (48, 48, 235) if idx in sk.KNUCKLES else (245, 245, 245)
        cv2.circle(canvas, tuple(p), 5 if idx in sk.KNUCKLES else 4, color, -1, cv2.LINE_AA)

    ry = oy + size + 6
    for finger in layout["fingers"]:
        color = colors[finger["name"]]
        cv2.circle(canvas, (x + 18, ry + 9), 6, color, -1, cv2.LINE_AA)
        texts.append(((x + 30, ry), finger["name_mn"], "small", TEXT_RGB))
        bx0, bx1 = x + 118, x + w - 88
        cv2.rectangle(canvas, (bx0, ry + 5), (bx1, ry + 13), (70, 66, 62), -1)
        fill = bx0 + round((bx1 - bx0) * (1 - finger["bend"]))
        cv2.rectangle(canvas, (bx0, ry + 5), (max(bx0 + 2, fill), ry + 13), color, -1)
        texts.append(((bx1 + 8, ry), finger["state_mn"], "small", MUTED_RGB))
        ry += 22
    return h


def preview(
    frame: np.ndarray,
    result: FrameResult,
    mirror: bool,
    debug: bool,
    renderer: Renderer,
    hud: Hud,
    fonts: Fonts,
) -> np.ndarray:
    canvas = cv2.flip(frame, 1) if mirror else frame.copy()
    h, w = canvas.shape[:2]
    aspect = w / h
    texts: list[tuple] = []
    colors = renderer.cfg.finger_colors or DEFAULT_FINGER_COLORS
    renderer.flags.show_features = debug

    # The estimated rig on every hand.
    for hand in result.hands:
        renderer.draw_hand(canvas, mirror_hand(hand) if mirror else hand, result.feats.get(hand.id))

    # Finger-layout cards down the right edge.
    card_w = min(290, w // 4)
    y = 12
    shown = sorted(result.hands, key=lambda hd: hd.handedness)[:2]
    # Both cards must fit between the top edge and the transcript strip.
    card_max_h = (h - 64 - 12 - 10 * len(shown)) // max(len(shown), 1) - (42 if debug else 0)
    for hand in shown:
        feats = result.feats.get(hand.id)
        if feats is None:
            continue
        layout = hand_layout(hand, feats, aspect, mirror)
        x = w - card_w - 12
        y += draw_layout_card(canvas, layout, x, y, card_w, texts, colors, card_max_h) + 10
        if debug:
            vx, vy = feats.velocity
            angles = "  ".join("/".join(f"{a}" for a in f["angles"]) for f in layout["fingers"])
            texts.append(((w - card_w - 12, y), f"{angles}", "small", MUTED_RGB))
            texts.append(((w - card_w - 12, y + 18), f"wrist {vx:+.2f}, {vy:+.2f} /s", "small", MUTED_RGB))
            y += 42

    # Sign card, top left: the closest signs, nearest first.
    rows = hud.matches[:5]
    card_bottom = 104 + 20 * max(len(rows) - 1, 0)
    _panel(canvas, 12, 12, 372, card_bottom)
    best = rows[0] if rows else None
    texts.append(((26, 20), "Дохио" if hud.accepted or best is None else "Хамгийн ойр", "small", MUTED_RGB))
    name = hud.accepted or (best.label if best else "—")
    texts.append(((26, 38), name, "big", TEXT_RGB if hud.accepted else MUTED_RGB))
    bar_x0, bar_x1 = 230, 356
    closeness = best.similarity if best else 0.0
    cv2.rectangle(canvas, (bar_x0, 56), (bar_x1, 66), (70, 66, 62), -1)
    fill = bar_x0 + round((bar_x1 - bar_x0) * min(max(closeness, 0.0), 1.0))
    cv2.rectangle(canvas, (bar_x0, 56), (max(bar_x0 + 2, fill), 66), ACCENT, -1)
    if best is not None:
        line = f"зай {best.distance:.2f} · төстэй {closeness:.2f}"
        texts.append(((bar_x0 - 20, 72), line, "small", MUTED_RGB))
    for number, match in enumerate(rows[1:], 2):
        line = f"{number}. {match.label}   зай {match.distance:.2f}"
        texts.append(((26, 58 + 20 * number), line, "small", MUTED_RGB))

    # Notes (setup, recording) under the sign card.
    ny = card_bottom + 10
    for note in hud.notes:
        if note:
            texts.append(((14, ny), note, "body", TEXT_RGB))
            ny += 24

    # Transcript strip and help, bottom.
    _panel(canvas, 0, h - 64, w, h, 0.78)
    texts.append(((16, h - 58), "Текст: " + (hud.text[-80:] or "…"), "body", TEXT_RGB))
    texts.append(((16, h - 28), hud.help, "small", MUTED_RGB))

    image = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    for (tx, ty), text, size, color in texts:
        draw.text((tx, ty), text, fill=color, font=getattr(fonts, size))
    return np.asarray(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR))


@dataclass
class Recognizer:
    """Turns finished movements into words, or into new examples while recording is armed."""

    store: TemplateStore
    matcher: Matcher
    transcript: Transcript = field(default_factory=Transcript)
    matches: list[Match] = field(default_factory=list)
    accepted: str | None = None

    def recognize(self, segment: Segment) -> None:
        self.matches = self.matcher.match(segment.frames)
        best = self.matcher.decide(self.matches)
        self.accepted = best.label if best else None
        if best is not None:
            self.transcript.add(best.label)

    def record(self, segment: Segment, label: str, session: str, aspect: float) -> str:
        self.store.add(label, session, segment.frames, segment.fps, aspect=aspect)
        return f"Хадгалсан: {label} ({session}, {self.store.counts()[session][label]} дахь)"


def run(args: argparse.Namespace) -> int:
    store = TemplateStore(args.templates)
    if not store.load():
        print(SETUP)
    recognizer = Recognizer(store, Matcher(store, args.threshold))
    labels: tuple[str, ...] = args.labels
    cfg = Config(classifier="rules")
    mirror, debug = not args.no_mirror, False
    segmenter = Segmenter()
    renderer = Renderer(cfg)
    fonts = None if args.headless else load_font()
    label_index = 0
    armed = False
    status = ""
    seen = tracked = 0

    def finish(segment: Segment, aspect: float) -> None:
        nonlocal armed, status
        if armed:
            status = recognizer.record(segment, labels[label_index], args.session, aspect)
            armed = False
        else:
            recognizer.recognize(segment)

    with open_camera(
        args.camera, cfg.width, cfg.height, False, str(args.video) if args.video else None
    ) as cam:
        pipeline = Pipeline(cfg, mirrored=False, controller=False)
        aspect = cfg.width / cfg.height
        try:
            while (item := cam.read()) is not None:
                frame, ts = item
                aspect = frame.shape[1] / frame.shape[0]
                result = pipeline.process(frame, ts)
                seen += 1
                tracked += bool(result.hands)
                segment = segmenter.update(ts, frame_vector(result, aspect))
                if segment is not None:
                    finish(segment, aspect)
                if fonts is None:
                    continue
                hud = Hud(recognizer.matches, recognizer.accepted, recognizer.transcript.text)
                if not len(store):
                    hud.notes.append("Жишээ алга: --session day1 гэж нээгээд дохио бичнэ үү.")
                if args.session:
                    ready = "БИЧИЖ БАЙНА: дохиолоод гараа буулгана уу" if armed else "R бичих"
                    choice = f"1-{len(labels)}: {labels[label_index]}"
                    hud.notes += [f"Сесс {args.session}   {choice}   {ready}", status]
                cv2.imshow(TITLE, preview(frame, result, mirror, debug, renderer, hud, fonts))
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")) or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key == ord("c"):
                    recognizer.transcript.clear()
                elif key == ord("d"):
                    debug = not debug
                elif key == ord("m"):
                    mirror = not mirror
                elif args.session and ord("1") <= key < ord("1") + len(labels):
                    label_index = key - ord("1")
                    status = ""
                elif args.session and key == ord("r"):
                    armed = not armed
                    segmenter.reset()  # save a whole movement, not the end of the current one
                    status = ""
            last = segmenter.flush()
            if last is not None:
                finish(last, aspect)
        finally:
            pipeline.close()
            if fonts is not None:
                cv2.destroyAllWindows()
    print(f"{seen} frames, hands in {tracked}. Text: {recognizer.transcript.text}")
    return 0 if seen else 1


def parse_labels(text: str) -> tuple[str, ...]:
    words = [" ".join(w.split()) for w in text.split(",") if w.strip()]
    if BACKGROUND not in words:
        words.append(BACKGROUND)
    if not 2 <= len(words) <= 9:
        raise argparse.ArgumentTypeError("give 1-8 comma-separated signs (background is added)")
    if not all(valid_label(word) for word in words):
        raise argparse.ArgumentTypeError("use letters, digits, spaces and hyphens in sign names")
    return tuple(words)


def main(argv: Sequence[str]) -> int:
    p = argparse.ArgumentParser(prog="handtracker sign", description=__doc__)
    p.add_argument("--video", type=Path, help="local video file")
    p.add_argument("--headless", action="store_true", help="print final transcript without a preview")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--no-mirror", action="store_true")
    p.add_argument("--session", help="enable recording examples under this session name")
    p.add_argument(
        "--labels",
        type=parse_labels,
        default=LABELS,
        help="comma-separated signs for keys 1-8 while recording (default: the starter numerals)",
    )
    p.add_argument("--templates", type=Path, default=TEMPLATES, help="folder with your examples")
    p.add_argument("--threshold", type=float, default=THRESHOLD, help="largest distance that still matches")
    args = p.parse_args(argv)
    if args.headless and (not args.video or args.session):
        p.error("--headless requires a local --video without recording controls")
    if args.video and not args.video.is_file():
        p.error("--video requires an existing local file")
    if args.session and not valid_session(args.session):
        p.error("--session takes letters, digits, - and _ (up to 40 characters)")
    try:
        return run(args)
    except (CameraError, OSError, ValueError, KeyError) as exc:
        p.exit(1, f"{exc}\n")
