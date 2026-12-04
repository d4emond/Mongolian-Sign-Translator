"""Record a short test clip for replay checks (Section 9).

    .venv/bin/python -m handtracker.record_clip tests/fixtures/open_then_swipe.mp4 --seconds 8

Shows a mirrored preview with a 3-second countdown, then saves the raw
(unmirrored) frames. Afterwards create the expected result with
`python -m handtracker.replay <clip> --save` and check it looks right.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import cv2

from .camera import Camera, CameraError, find_camera

COUNTDOWN_S = 3


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Record a test clip from the webcam.")
    p.add_argument("out", type=Path)
    p.add_argument("--seconds", type=float, default=8.0)
    p.add_argument("--camera", type=int)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    a = p.parse_args(argv)

    index = a.camera if a.camera is not None else find_camera()
    if index is None:
        print("no camera with a picture found", file=sys.stderr)
        return 1
    try:
        cam = Camera(index, a.width, a.height, mirror=False)
    except CameraError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    w, h = cam.resolution
    fps = cam._fps or 30.0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(a.out), cv2.VideoWriter.fourcc(*"mp4v"), fps, (w, h))
    win = "Record clip"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    start = time.perf_counter()
    written = 0
    try:
        while True:
            item = cam.read()
            if item is None:
                break
            frame, _ = item
            t = time.perf_counter() - start
            recording = t >= COUNTDOWN_S
            if recording:
                writer.write(frame)
                written += 1
            preview = cv2.flip(frame, 1)
            label = (
                f"REC {t - COUNTDOWN_S:4.1f}s / {a.seconds:.0f}s"
                if recording
                else f"starting in {COUNTDOWN_S - int(t)}"
            )
            cv2.putText(
                preview,
                label,
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (60, 60, 255) if recording else (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(win, preview)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27) or t >= COUNTDOWN_S + a.seconds:
                break
    finally:
        writer.release()
        cam.release()
        cv2.destroyAllWindows()
    print(f"saved {a.out} ({written} frames at {fps:.0f} FPS)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
