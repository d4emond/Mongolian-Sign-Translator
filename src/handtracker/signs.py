"""Local sequence templates for isolated Mongolian signs. All coordinates are camera-relative.

Any label can be trained: the starter numerals below, or any word from the mnsl.mn dictionary.
A model needs the `background` class so that ordinary movement is not read as a sign.
"""

from __future__ import annotations

import argparse
import re
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import numpy as np

from . import skeleton as sk

if TYPE_CHECKING:
    from .pipeline import FrameResult

BACKGROUND = "background"
LABELS = ("нэг", "хоёр", "тав", "арван тав", BACKGROUND)  # starter vocabulary
WINDOW_MS = 600
MAX_GAP_MS = 180
STEPS = 8
# Each hand slot contains presence, oriented shape, angles, normalized velocity and wrist offset.
WIDTH = 1 + 63 + 15 + 2 + 2
SHAPE = (STEPS, 2, WIDTH)
DATA = Path("data/signs")
MODEL = Path("models/msl-v1.npz")
VOCABULARY = DATA / "vocabulary.txt"
_LABEL = re.compile(r"[^\W_](?:[\w -]{0,46}[^\W_])?")


def valid_label(label: str) -> bool:
    """Letters, digits, spaces and hyphens: safe as a folder name on every platform."""
    return bool(_LABEL.fullmatch(label))


def load_vocabulary(path: Path = VOCABULARY) -> list[str]:
    """Starter labels, then words saved in the vocabulary file, background last."""
    words = list(LABELS[:-1])
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            word = line.strip()
            if valid_label(word) and word not in words and word != BACKGROUND:
                words.append(word)
    return [*words, BACKGROUND]


def add_to_vocabulary(word: str, path: Path = VOCABULARY) -> list[str]:
    word = " ".join(word.split())
    if not valid_label(word):
        raise ValueError("Use letters, digits, spaces or hyphens (up to 48 characters).")
    words = load_vocabulary(path)
    if word not in words:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as file:
            file.write(word + "\n")
        words.insert(-1, word)
    return words


def descriptor(result: FrameResult, aspect: float) -> np.ndarray | None:
    out = np.zeros((2, WIDTH))
    wrists = []
    scales = []
    for hand in result.hands:
        slot = int(hand.handedness == "Right")
        if out[slot, 0] or hand.palm_size < 1e-6:
            return None  # ambiguous handedness or degenerate landmarks
        feat = result.feats[hand.id]
        xy = hand.image_pts[:, :2] * [aspect, 1]
        scale = max(float(np.linalg.norm(xy[sk.MIDDLE_MCP] - xy[sk.WRIST])), 0.02)
        wrists.append(xy[sk.WRIST])
        scales.append(scale)
        shape = (hand.world_pts - hand.world_pts[sk.WRIST]) / hand.palm_size
        velocity = np.asarray(feat.velocity) * [aspect, 1] / scale
        out[slot, :-2] = np.r_[4, shape.ravel(), feat.angles / 90, velocity.clip(-8, 8) * 0.25]
    if not wrists:
        return None
    if len(wrists) == 2:
        for hand, wrist in zip(result.hands, wrists, strict=True):
            out[int(hand.handedness == "Right"), -2:] = (wrist - np.mean(wrists, axis=0)) / np.mean(scales)
    return out


class Window:
    """Sample a continuous fixed-duration observation at equal time intervals."""

    def __init__(self) -> None:
        self.frames: deque[tuple[int, np.ndarray]] = deque()

    def update(self, ts: int, frame: np.ndarray | None) -> np.ndarray | None:
        if frame is None:
            self.frames.clear()
            return None
        if self.frames and (
            ts - self.frames[-1][0] > MAX_GAP_MS or not np.array_equal(self.frames[-1][1][:, 0], frame[:, 0])
        ):
            self.frames.clear()
        self.frames.append((ts, frame))
        start = ts - WINDOW_MS
        while len(self.frames) > 1 and self.frames[1][0] <= start:
            self.frames.popleft()
        if self.frames[0][0] > start:
            return None
        times = np.array([t for t, _ in self.frames])
        indices = [int(np.argmin(np.abs(times - t))) for t in np.linspace(start, ts, STEPS)]
        return np.stack([self.frames[i][1] for i in indices])


@dataclass
class Transcript:
    words: list[str] = field(default_factory=list)
    candidate: str | None = None
    since: int = 0
    held: str | None = None
    release_since: int | None = None

    def update(self, ts: int, label: str | None, released: bool) -> None:
        if released:
            if self.release_since is None:
                self.release_since = ts
            if ts - self.release_since >= 300:
                self.held = None
        else:
            self.release_since = None
        if label != self.candidate:
            self.candidate, self.since = label, ts
        if label and label != self.held and ts - self.since >= 160:
            self.words.append(label)
            self.held = label


@dataclass
class Templates:
    samples: np.ndarray
    labels: np.ndarray

    def predict(self, sample: np.ndarray) -> tuple[str | None, float]:
        distances = np.sqrt(np.mean((self.samples - sample) ** 2, axis=(1, 2, 3)))
        ranking = sorted((float(distances[self.labels == name].min()), name) for name in set(self.labels))
        (best, label), (second, _) = ranking[:2]
        # Similarity score combines absolute fit and separation from the next class.
        score = min(max(0.0, 1 - best / 0.35), 1 - best / max(second, 1e-9))
        if second < 1e-9 or score < 0.45:
            return None, 0.0 if second < 1e-9 else score
        return str(label), score

    @property
    def vocabulary(self) -> list[str]:
        return sorted({str(label) for label in self.labels} - {BACKGROUND})

    @classmethod
    def load(cls, path: Path) -> Templates:
        with np.load(path, allow_pickle=False) as data:
            samples, labels = data["samples"], data["labels"]
        if (
            labels.ndim != 1
            or samples.shape != (len(labels), *SHAPE)
            or BACKGROUND not in set(labels)
            or len(set(labels)) < 2
            or not all(valid_label(str(label)) for label in set(labels))
            or not np.isfinite(samples).all()
        ):
            raise ValueError("Incompatible sign model. Train it again with handtracker.signs.")
        return cls(samples, labels)


def valid_session(session: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z0-9_-]{1,40}", session))


def sample_counts(root: Path = DATA) -> dict[str, dict[str, int]]:
    """{session: {label: number of saved samples}}"""
    counts: dict[str, dict[str, int]] = {}
    for path in root.glob("*/*/*.npy"):
        session, label = path.parents[1].name, path.parent.name
        counts.setdefault(session, {}).setdefault(label, 0)
        counts[session][label] += 1
    return counts


def save_sample(root: Path, session: str, label: str, sample: np.ndarray) -> Path:
    if not valid_session(session) or not valid_label(label):
        raise ValueError(
            "Use a session name with letters, numbers, hyphens or underscores and a valid label."
        )
    folder = root / session / label
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{uuid4().hex}.npy"
    tmp = path.with_suffix(".tmp")
    try:
        with tmp.open("xb") as file:
            np.save(file, sample, allow_pickle=False)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


@dataclass
class TrainReport:
    labels: list[str]
    templates: int
    correct: int = 0
    evaluated: int = 0
    holdout: str | None = None

    def summary(self) -> str:
        head = f"Trained {self.templates} templates for {len(self.labels)} labels."
        if self.holdout is None:
            return head + " No held-out session, so accuracy was not measured."
        return (
            f"{head} Held-out session {self.holdout}: {self.correct}/{self.evaluated} clips correct "
            "(rejects count as misses)"
        )


def train(root: Path, holdout: str | None, output: Path) -> TrainReport:
    groups: dict[bool, list[tuple[str, np.ndarray]]] = {True: [], False: []}
    for path in sorted(root.glob("*/*/*.npy")):
        label = path.parent.name
        sample = np.load(path, allow_pickle=False)
        if not valid_label(label) or sample.shape != SHAPE or not np.isfinite(sample).all():
            raise ValueError(f"Invalid sign sample: {path}")
        groups[path.parents[1].name == holdout].append((label, sample))
    labels = {label for rows in groups.values() for label, _ in rows} | {BACKGROUND}
    if len(labels) < 2:
        raise ValueError("Record at least one sign and the background class before training.")
    for held, rows in groups.items():
        if held and holdout is None:
            continue
        missing = labels - {label for label, _ in rows}
        if missing:
            partition = "held-out" if held else "training"
            raise ValueError(f"Missing {partition} samples for {', '.join(sorted(missing))}")
    model = Templates(np.stack([x for _, x in groups[False]]), np.array([y for y, _ in groups[False]]))
    report = TrainReport(sorted(labels), len(model.labels), holdout=holdout)
    if holdout is not None:
        report.evaluated = len(groups[True])
        report.correct = sum(model.predict(x)[0] == y for y, x in groups[True])
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(f".{uuid4().hex}.npz")
    np.savez_compressed(tmp, samples=model.samples, labels=model.labels)
    tmp.replace(output)
    return report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train local MSL sequence templates")
    parser.add_argument(
        "--holdout", help="session reserved for evaluation (omit to train on everything, unmeasured)"
    )
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=MODEL)
    args = parser.parse_args(argv)
    try:
        print(train(args.data, args.holdout, args.output).summary())
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
