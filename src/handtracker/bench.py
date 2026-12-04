"""Headless benchmark (Section 9): FPS and per-stage timings, no window.

    .venv/bin/python -m handtracker.bench                  # live camera, 10 s
    .venv/bin/python -m handtracker.bench --no-thread      # compare without the capture thread
    .venv/bin/python -m handtracker.bench --video clip.mp4 # throughput on a file

Target from the plan: 30+ FPS at 720p. A webcam caps FPS at its own frame
rate (usually 30), so on a camera the question is whether we keep up with it.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence

from .camera import CameraError, find_camera, open_camera
from .config import Config
from .pipeline import Pipeline
from .renderer import HudStatus, Renderer


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Benchmark the hand pipeline without a window.")
    p.add_argument("--camera", type=int)
    p.add_argument("--video")
    p.add_argument("--seconds", type=float, default=10.0, help="camera run length")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--max-hands", type=int, default=2)
    p.add_argument("--no-thread", action="store_true")
    a = p.parse_args(argv)

    cfg = Config(width=a.width, height=a.height, max_hands=a.max_hands, classifier="rules")
    index = a.camera
    if a.video is None and index is None:
        index = find_camera()
        if index is None:
            print("no camera with a picture found", file=sys.stderr)
            return 1
    try:
        camera = open_camera(index or 0, a.width, a.height, True, a.video, threaded=not a.no_thread)
    except CameraError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    resolution = camera.resolution
    pipeline = Pipeline(cfg)
    renderer = Renderer(cfg)
    prof = pipeline.profiler
    frames = hand_frames = 0
    start = time.perf_counter()
    try:
        while a.video or time.perf_counter() - start < a.seconds:
            with prof.stage("camera"):
                item = camera.read()
            if item is None:
                break
            frame, ts = item
            r = pipeline.process(frame, ts)
            with prof.stage("render"):
                for h in r.hands:
                    renderer.draw_hand(frame, h, r.feats[h.id])
                renderer.draw_hud(frame, HudStatus())
            frames += 1
            hand_frames += bool(r.hands)
    finally:
        camera.release()
        pipeline.close()

    elapsed = time.perf_counter() - start
    source = a.video or f"camera {index} ({'threaded' if not a.no_thread else 'main thread'})"
    print(f"source: {source}, {resolution[0]}x{resolution[1]}")
    print(
        f"{frames} frames in {elapsed:.1f}s = {frames / elapsed:.1f} FPS, "
        f"hand in {hand_frames / max(frames, 1):.0%}"
    )
    if hasattr(camera, "dropped"):
        print(f"stale frames dropped by capture thread: {camera.dropped}")
    print(prof.report())
    return 0


if __name__ == "__main__":
    sys.exit(main())
