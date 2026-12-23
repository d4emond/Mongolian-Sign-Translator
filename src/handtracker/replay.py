"""Run the pipeline on a video file for repeatable checks (Section 9).

    python -m handtracker.replay clip.mp4                 # summary
    python -m handtracker.replay clip.mp4 --save          # write clip.json as the expected result
    python -m handtracker.replay clip.mp4 --expect        # compare against clip.json

Uses the rule classifier by default, so results don't change when you record more poses.
Timestamps come from the video's frame rate, so runs are deterministic.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .camera import Camera
from .config import Config
from .pipeline import Pipeline

TS_TOLERANCE_MS = 250
PRESENCE_TOLERANCE = 0.05


@dataclass
class ReplayResult:
    video: str
    frames: int = 0
    hand_frames: int = 0  # frames where at least one hand was measured (coasting doesn't count)
    events: list[dict] = field(default_factory=list)  # {"t": ms, "name": str, "hand": "Left"|"Right"}

    @property
    def presence(self) -> float:
        return self.hand_frames / self.frames if self.frames else 0.0


def replay(video: Path, cfg: Config | None = None, mirror: bool = True) -> ReplayResult:
    cfg = cfg or Config(classifier="rules")
    camera = Camera(video_path=str(video), mirror=mirror)
    pipeline = Pipeline(cfg, mirrored=mirror)
    result = ReplayResult(video=Path(video).name)
    try:
        while True:
            item = camera.read()
            if item is None:
                break
            frame, ts = item
            r = pipeline.process(frame, ts)
            result.frames += 1
            result.hand_frames += bool(r.seen)
            result.events += [{"t": e.timestamp_ms, "name": e.name, "hand": e.handedness} for e in r.events]
    finally:
        camera.release()
        pipeline.close()
    return result


def compare(
    actual: ReplayResult,
    expected: dict,
    ts_tol: int = TS_TOLERANCE_MS,
    presence_tol: float = PRESENCE_TOLERANCE,
) -> list[str]:
    """Differences between a run and the expected result; empty means pass."""
    problems = []
    if actual.frames != expected["frames"]:
        problems.append(f"frame count {actual.frames} != expected {expected['frames']}")
    exp_presence = expected["hand_frames"] / expected["frames"] if expected["frames"] else 0.0
    if abs(actual.presence - exp_presence) > presence_tol:
        problems.append(f"hand present in {actual.presence:.0%} of frames, expected {exp_presence:.0%}")

    exp_events = expected["events"]
    names_a = [e["name"] for e in actual.events]
    names_e = [e["name"] for e in exp_events]
    if names_a != names_e:
        problems.append(f"events {names_a} != expected {names_e}")
    else:
        for a, e in zip(actual.events, exp_events, strict=False):
            if abs(a["t"] - e["t"]) > ts_tol:
                problems.append(f"{a['name']} at {a['t']} ms, expected {e['t']} ms (±{ts_tol})")
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Replay a video through the hand pipeline.")
    p.add_argument("video", type=Path)
    p.add_argument(
        "--save", nargs="?", const=True, help="write the result as expected JSON (default: <video>.json)"
    )
    p.add_argument(
        "--expect", nargs="?", const=True, help="compare against expected JSON (default: <video>.json)"
    )
    p.add_argument("--classifier", choices=["rules", "templates"], default="rules")
    p.add_argument("--no-mirror", action="store_true")
    a = p.parse_args(argv)

    default_json = a.video.with_suffix(".json")
    result = replay(a.video, Config(classifier=a.classifier), mirror=not a.no_mirror)
    print(f"{result.video}: {result.frames} frames, hand in {result.presence:.0%}")
    for e in result.events:
        print(f"  {e['t']:>7} ms  {e['name']:<16} {e['hand']}")

    if a.save:
        path = default_json if a.save is True else Path(a.save)
        path.write_text(json.dumps(asdict(result), indent=2) + "\n", encoding="utf-8")
        print(f"saved {path}")
    if a.expect:
        path = default_json if a.expect is True else Path(a.expect)
        problems = compare(result, json.loads(path.read_text(encoding="utf-8")))
        if problems:
            print("FAIL\n  " + "\n  ".join(problems))
            return 1
        print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
