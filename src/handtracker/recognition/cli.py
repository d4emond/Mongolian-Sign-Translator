"""`handtracker templates`: look after your recorded examples from the terminal."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .dtw import dtw_costs
from .features import frame_vector, prepare
from .matcher import MARGIN, THRESHOLD, Match, Matcher
from .segmenter import Segmenter
from .templates import BACKGROUND, TEMPLATES, TemplateStore

MIN_QUERIES = 10  # with fewer examples to test, a rate would say nothing


@dataclass
class Report:
    queries: int = 0  # examples whose sign has at least one other example
    top1: int = 0
    top5: int = 0
    rejected: int = 0  # the nearest sign was further away than the threshold
    signs: int = 0

    def summary(self) -> str:
        head = f"Leave-one-out over {self.queries} examples of {self.signs} signs"
        if self.queries < MIN_QUERIES or self.signs < 2:
            return (
                f"{head}: too few to measure. Record at least 2 examples each of 2 or more signs "
                f"({MIN_QUERIES}+ examples in total)."
            )
        return (
            f"{head}: right sign first {self.top1}/{self.queries}, "
            f"in the top five {self.top5}/{self.queries}, rejected as too far "
            f"{self.rejected}/{self.queries}. This measures your own recordings only."
        )


def evaluate(store: TemplateStore, threshold: float = THRESHOLD) -> Report:
    """Match every example against all the others."""
    templates = store.templates
    report = Report()
    if len(templates) < 2:
        return report
    sequences = np.stack([prepare(t.frames) for t in templates])
    names = np.array([t.label for t in templates])
    tested = set()
    for index, template in enumerate(templates):
        if template.label == BACKGROUND or np.sum(names == template.label) < 2:
            continue
        costs = dtw_costs(sequences[index], sequences)
        costs[index] = np.inf
        nearest = {name: float(costs[names == name].min()) for name in set(names.tolist())}
        order = sorted((name for name in nearest if name != BACKGROUND), key=lambda name: nearest[name])
        report.queries += 1
        tested.add(template.label)
        report.top1 += order[0] == template.label
        report.top5 += template.label in order[:5]
        report.rejected += nearest[order[0]] > threshold
    report.signs = len(tested)
    return report


def match_video(video: Path, matcher: Matcher, top: int = 5) -> list[list[Match]]:
    """Run a local video through the same tracking and matching as the live camera."""
    from ..config import Config
    from ..pipeline import Pipeline

    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError(f"Could not open {video}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    pipeline = Pipeline(Config(classifier="rules"), mirrored=False, controller=False)
    segmenter = Segmenter()
    found = []
    index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            ts = int(index * 1000 / fps)
            index += 1
            result = pipeline.process(frame, ts)
            segment = segmenter.update(ts, frame_vector(result, frame.shape[1] / frame.shape[0]))
            if segment is not None:
                found.append(matcher.match(segment.frames, top))
        last = segmenter.flush()
        if last is not None:
            found.append(matcher.match(last.frames, top))
    finally:
        capture.release()
        pipeline.close()
    return found


def describe(matches: list[Match]) -> str:
    if not matches:
        return "no saved examples to compare with"
    return ", ".join(
        f"{m.label} (distance {m.distance:.2f}{'' if m.accepted else ', too far'})" for m in matches
    )


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="handtracker templates", description=__doc__)
    p.add_argument("--templates", type=Path, default=TEMPLATES, help="folder with your examples")
    p.add_argument("--threshold", type=float, default=THRESHOLD, help="largest distance that still matches")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="show every saved example")
    delete = sub.add_parser("delete", help="delete one example")
    delete.add_argument("id")
    compare = sub.add_parser("compare", help="match each movement in a local video with your examples")
    compare.add_argument("video", type=Path)
    sub.add_parser("eval", help="test every example against all your other examples")
    args = p.parse_args(argv)
    store = TemplateStore(args.templates)
    store.load()
    if args.command == "list":
        for row in store.summary():
            when = f"{row['session']:<12} {row['seconds']:>5.2f} s"
            print(f"{row['id']}  {row['label']:<24} {when}  {row['source']}")
        print(f"{len(store)} examples of {len(store.labels())} signs in {args.templates}")
        return 0
    if args.command == "delete":
        if not store.delete(args.id):
            p.exit(1, f"No example with id {args.id}\n")
        print(f"Deleted {args.id}")
        return 0
    if args.command == "eval":
        print(evaluate(store, args.threshold).summary())
        return 0
    try:
        found = match_video(args.video, Matcher(store, args.threshold, MARGIN))
    except (OSError, ValueError) as exc:
        p.exit(1, f"{exc}\n")
    for number, matches in enumerate(found, 1):
        print(f"movement {number}: {describe(matches)}")
    if not found:
        print("No complete movement found.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
