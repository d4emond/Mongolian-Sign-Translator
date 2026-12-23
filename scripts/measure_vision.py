"""Measure what outline-based hand detection can and cannot do, on drawn pictures.

    python scripts/measure_vision.py

Seeded and repeatable, about half a minute. Drawn hands have clean outlines, so these numbers are an upper
bound. A real webcam, real light and overlapping fingers give worse results.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / part) for part in ("src", "tests")]

from handtracker.detector import HandDetector  # noqa: E402
from synthetic import NAMED, SKIN, blank, draw_hand, draw_head, hand_points, noisy  # noqa: E402

W, H = 640, 360
ANGLES = (-90, -45, -20, 0, 20, 45, 90, 180)


def lit(frame: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Uneven light from one side plus sensor noise."""
    ramp = np.linspace(rng.uniform(0.75, 1.0), rng.uniform(0.95, 1.1), frame.shape[1])[None, :, None]
    return np.clip(frame * ramp + rng.normal(0, 7, frame.shape), 0, 255).astype(np.uint8)


def fingers(rng: np.random.Generator) -> None:
    hit = {(n, a): 0 for n in NAMED for a in ANGLES}
    named = total = missed = 0
    wrist_error, tip_error = [], []
    trials = [(radius, right) for radius in (18, 27, 38) for right in (True, False)]
    for (count, angle), (radius, right) in ((k, t) for k in hit for t in trials):
        center = (W * (0.42 if right else 0.58) + rng.uniform(-15, 15), H / 2 + rng.uniform(-10, 10))
        frame = lit(draw_hand(blank(W, H), center, radius, NAMED[count], angle, right), rng)
        hands = HandDetector(mirrored_input=False).detect(frame, 0)
        total += 1
        if len(hands) != 1 or hands[0].geometry is None:
            missed += 1
            continue
        geometry = hands[0].geometry
        true = hand_points(center, radius, angle, right)
        wrist_error.append(np.linalg.norm(geometry.wrist * [W, H] - true["wrist"]) / radius)
        hit[count, angle] += geometry.finger_count == count
        if tuple(geometry.finger_names) == NAMED[count]:
            named += 1
            for name, tip in zip(geometry.finger_names, geometry.fingertips, strict=True):
                tip_error.append(np.linalg.norm(tip * [W, H] - true[name]) / radius)
    print(f"finger count, {total} drawn hands (palm radius 18-38 px at {W}x{H}, uneven light, noise)")
    print(f"  hand found {total - missed}/{total}, count correct {sum(hit.values()) / total:.1%}, ", end="")
    print(f"all names correct {named / total:.1%}")
    for n in NAMED:
        print(f"  {n} fingers: {sum(hit[n, a] for a in ANGLES) / (len(ANGLES) * len(trials)):.0%}")
    for a in ANGLES:
        print(f"  turned {a:>4} deg: {sum(hit[n, a] for n in NAMED) / (len(NAMED) * len(trials)):.0%}")
    for label, errors in (("wrist", wrist_error), ("fingertip", tip_error)):
        print(
            f"  {label} error in palm radii: median {np.median(errors):.2f},"
            f" p90 {np.percentile(errors, 90):.2f}"
        )


def empty_scenes(rng: np.random.Generator) -> None:
    walls = 0
    for i in range(60):
        color = tuple(
            int(c) for c in rng.choice([(150, 120, 90), (200, 200, 200), (90, 110, 80), (40, 40, 45)])
        )
        walls += bool(HandDetector().detect(noisy(blank(W, H, color), 12, seed=i), 0))
    print(f"false hands on plain noisy walls: {walls}/60 frames")
    scene = blank(W, H)
    cv2.rectangle(scene, (60, 150), (170, 320), SKIN, -1)
    detector = HandDetector()
    before = after = 0
    for i in range(80):
        found = bool(detector.detect(noisy(scene, 5, seed=i), i * 100))
        before, after = before + (found and i < 30), after + (found and i > 30)
    print(f"false hands on still skin-coloured furniture: first 3 s {before}/30 frames, then {after}/49")


def heads(rng: np.random.Generator) -> None:
    located = alone = one_hand = 0
    for _ in range(50):
        width = rng.uniform(50, 85)
        at = (W / 2 + rng.uniform(-40, 40), rng.uniform(80, 120))
        scene = draw_head(blank(W, H), at, width)
        detector = HandDetector(mirrored_input=False)
        alone += not detector.detect(lit(scene, rng), 0)
        located += detector.head is not None and detector.head.source == "blob"
        hand = (at[0] - rng.uniform(130, 190), rng.uniform(190, 230))
        frame = draw_hand(scene, hand, 0.4 * width, NAMED[int(rng.integers(0, 6))])
        one_hand += len(detector.detect(lit(frame, rng), 33)) == 1
    print(f"head: located {located}/50, not mistaken for a hand {alone}/50, one hand beside it {one_hand}/50")
    fists = 0
    for _ in range(50):
        spot = (rng.uniform(150, 490), rng.uniform(100, 220))
        detector = HandDetector(mirrored_input=False)
        hands = detector.detect(lit(draw_hand(blank(W, H), spot, 30, (), forearm=False), rng), 0)
        fists += len(hands) == 1
    print(f"lone fist without an arm read as a hand, not a head: {fists}/50")


def speed() -> None:
    one = draw_hand(draw_head(blank(), (640, 200), 130), (380, 420), 55)
    two = draw_hand(one.copy(), (900, 420), 55, right=False)
    for label, frame in (("no hands", blank()), ("one hand", one), ("two hands", two)):
        frame = noisy(frame)
        detector = HandDetector(mirrored_input=False)
        times = []
        for i in range(60):
            start = time.perf_counter()
            detector.detect(frame, i * 33)
            times.append((time.perf_counter() - start) * 1000)
        print(
            f"1280x720, {label}: median {np.median(times[5:]):.1f} ms,"
            f" p90 {np.percentile(times[5:], 90):.1f} ms"
        )


def main() -> None:
    rng = np.random.default_rng(7)
    fingers(rng)
    empty_scenes(rng)
    heads(rng)
    speed()


if __name__ == "__main__":
    main()
