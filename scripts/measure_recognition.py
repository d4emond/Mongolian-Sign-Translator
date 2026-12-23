"""Measure the matcher on synthetic signs. Seeded and camera-free; takes well under a minute.

    python scripts/measure_recognition.py

The hands are drawn by geometry, so these numbers show how the matching copes with speed, position
and measurement noise. They are NOT the accuracy on a real person in front of a real camera: use
`handtracker templates eval` on your own recordings for that.
"""

from __future__ import annotations

import tempfile
import time
from collections import deque
from pathlib import Path

import numpy as np

from handtracker import features as hand_features
from handtracker import skeleton as sk
from handtracker.config import Config
from handtracker.hand import Hand
from handtracker.pipeline import FrameResult
from handtracker.recognition.features import frame_vector
from handtracker.recognition.matcher import THRESHOLD, Matcher
from handtracker.recognition.templates import TemplateStore
from handtracker.vision.types import DetectedHead

ASPECT = 16 / 9
CFG = Config()
KNUCKLES = {
    "index": (-0.030, -0.088),
    "middle": (-0.008, -0.092),
    "ring": (0.013, -0.086),
    "pinky": (0.032, -0.075),
}
LENGTHS = {
    "index": (0.040, 0.025, 0.020),
    "middle": (0.045, 0.028, 0.022),
    "ring": (0.042, 0.027, 0.021),
    "pinky": (0.032, 0.020, 0.018),
}
CURL = np.array([70.0, 100.0, 60.0])
# Which fingers are straight (thumb..pinky).
SHAPES = {
    "open": "11111",
    "fist": "00000",
    "point": "01000",
    "two": "01100",
    "three": "01110",
    "thumb": "10000",
}
# Palm path over the sign, in head widths from the head: start, middle, end.
PATHS = {
    "chin": ((0.6, 1.0), (0.6, 1.0), (0.6, 1.0)),
    "chest": ((0.4, 2.3), (0.4, 2.3), (0.4, 2.3)),
    "side": ((-0.6, 1.8), (0.4, 1.8), (1.5, 1.8)),
    "down": ((0.8, 0.4), (0.8, 1.4), (0.8, 2.6)),
    "arc": ((-0.4, 2.2), (0.6, 0.9), (1.6, 2.2)),
}
Sign = tuple[str, str, bool]  # hand shape, path, two hands


def world_hand(bend: np.ndarray, turn: float) -> np.ndarray:
    """21 points of a right hand; `bend` is 0 straight .. 1 curled per finger, `turn` in radians."""
    points = np.zeros((21, 3))
    position, psi = np.array([-0.025, -0.025, 0.0]), np.radians(40.0)
    points[sk.THUMB_CMC] = position
    for i, (length, full) in enumerate(((0.035, 0.0), (0.030, 50.0), (0.025, 50.0))):
        psi -= np.radians(full * bend[0])
        position = position + length * np.array([-np.sin(psi), -np.cos(psi), 0.0])
        points[sk.FINGERS["thumb"][i + 1]] = position
    for f, (name, (x, y)) in enumerate(KNUCKLES.items(), 1):
        position, phi = np.array([x, y, 0.0]), 0.0
        points[sk.FINGERS[name][0]] = position
        for i, length in enumerate(LENGTHS[name]):
            phi += np.radians(CURL[i] * bend[f])
            position = position + length * np.array([0.0, -np.cos(phi), -np.sin(phi)])
            points[sk.FINGERS[name][i + 1]] = position
    c, s = np.cos(turn), np.sin(turn)
    return points @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])


def perform(sign: Sign, rng: np.random.Generator, noise: float) -> np.ndarray:
    """One performance of a sign as frame features. noise=0 is exact; 1 is a different take."""
    shape, path, two_hands = sign
    count = max(8, round(30 * (1 + noise * rng.uniform(-0.35, 0.45))))
    pace = np.linspace(0, 1, count) ** (1 + noise * rng.uniform(-0.3, 0.4))
    offset = noise * rng.normal(0, 0.18, 2)
    tilt = noise * rng.normal(0, 0.12)
    size = 1 + noise * rng.normal(0, 0.05)
    base = np.array([1.0 - int(ch) for ch in SHAPES[shape]])
    base = np.clip(base + noise * rng.normal(0, 0.08, 5), 0, 1)
    head = DetectedHead(np.array([0.5, 0.25]), 0.11)
    unit = head.width * ASPECT
    points = np.array(PATHS[path])
    history: dict[str, deque[Hand]] = {"Left": deque(maxlen=30), "Right": deque(maxlen=30)}
    rows = []
    for step, progress in enumerate(pace):
        where = np.array([np.interp(progress, (0, 0.5, 1), points[:, k]) for k in range(2)]) + offset
        hands, feats = [], {}
        for side in ("Right", "Left") if two_hands else ("Right",):
            flip = np.array([1, 1, 1.0]) if side == "Right" else np.array([-1, 1, 1.0])
            world = world_hand(np.clip(base + noise * rng.normal(0, 0.05, 5), 0, 1), tilt) * flip * size
            world = world + noise * rng.normal(0, 0.0015, world.shape)
            center = np.array([-where[0], where[1]]) if side == "Left" else where
            center = center + noise * rng.normal(0, 0.03, 2)
            true = world[:, :2] * 2.2 + head.center * [ASPECT, 1] + center * unit
            image = np.c_[true / [ASPECT, 1], world[:, 2]]
            hand = Hand(1 + (side == "Left"), side, 1.0, image, world, step * 33, False, history[side])
            history[side].append(hand)
            hands.append(hand)
            feats[hand.id] = hand_features.compute(hand, CFG)
        vector = frame_vector(FrameResult(step * 33, hands, feats, head=head), ASPECT)
        if vector is not None:
            rows.append(vector)
    return np.stack(rows)


def vocabulary() -> tuple[dict[str, Sign], list[Sign]]:
    """24 signs to save and 12 different movements that must be rejected."""
    one = ("chin", "chest", "side", "down")
    known = [(s, p, False) for s in ("open", "fist", "point", "two") for p in one]
    known += [(s, p, True) for s in ("open", "point") for p in ("chest", "side", "down", "arc")]
    unknown = [(s, "arc", False) for s in ("open", "fist", "point", "two", "three", "thumb")]
    unknown += [(s, p, True) for s in ("three", "thumb") for p in ("chin", "chest", "side")]
    return {"-".join(("sign", s, p, "2h" if t else "1h")): (s, p, t) for s, p, t in known}, unknown


def main() -> None:
    rng = np.random.default_rng(7)
    known, unknown = vocabulary()
    with tempfile.TemporaryDirectory() as folder:
        store = TemplateStore(Path(folder))
        for label, sign in known.items():
            for _ in range(3):
                store.add(label, "synthetic", perform(sign, rng, 1.0), 30.0)
        matcher = Matcher(store)
        groups: dict[str, list[tuple[bool, bool, bool]]] = {"static": [], "dynamic": []}
        same, other, wrong = [], [], []
        for label, sign in known.items():
            for _ in range(10):
                query = perform(sign, rng, 1.0)
                matches = matcher.match(query)
                names = [m.label for m in matches]
                kind = "static" if sign[1] in ("chin", "chest") else "dynamic"
                groups[kind].append((names[0] == label, label in names, matches[0].accepted))
                same.append(matcher.match(query, allowed={label})[0].distance)
                wrong.append(min(m.distance for m in matches if m.label != label))
        for sign in unknown:
            other += [matcher.match(perform(sign, rng, 1.0))[0].distance for _ in range(10)]
        q = np.percentile
        print(f"{len(known)} synthetic signs, 3 saved examples each, 10 new performances each")
        for kind, rows in groups.items():
            table = np.array(rows)
            first, five, within = table.mean(axis=0)
            print(
                f"  {kind:<8} right sign first {first:.1%}  in top five {five:.1%}  "
                f"within threshold {within:.1%}  (n={len(rows)})"
            )
        print(f"  distance to the right sign:         median {q(same, 50):.3f}, 95th pct {q(same, 95):.3f}")
        print(f"  distance to the nearest wrong sign: median {q(wrong, 50):.3f}, 5th pct {q(wrong, 5):.3f}")
        print(f"  distance of unknown movements:      median {q(other, 50):.3f}, 5th pct {q(other, 5):.3f}")
        rejected = np.mean(np.array(other) > THRESHOLD)
        print(f"  unknown movements rejected at threshold {THRESHOLD}: {rejected:.1%}  (n={len(other)})")
        for threshold in (0.1, 0.15, 0.2, 0.25, 0.3, 0.4):
            keep, reject = np.mean(np.array(same) <= threshold), np.mean(np.array(other) > threshold)
            print(f"    threshold {threshold:.2f}: known kept {keep:.1%}, unknown rejected {reject:.1%}")
        base = list(store.templates)
        query = perform(known["sign-open-side-1h"], rng, 1.0)
        for size in (100, 500, 2000):
            store.templates = [base[i % len(base)] for i in range(size)]
            store.version += 1
            matcher.match(query)  # prepares the examples once
            times = []
            for _ in range(15):
                start = time.perf_counter()
                matcher.match(query)
                times.append((time.perf_counter() - start) * 1000)
            print(f"  matching against {size:>4} examples: median {np.median(times):.1f} ms")


if __name__ == "__main__":
    main()
