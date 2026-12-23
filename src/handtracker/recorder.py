"""Labelled data recorder (Section 8).

Static mode: every frame while recording, each visible hand becomes one CSV row
in data/static/<label>.csv: timestamp, hand id, handedness, then the 78-number
feature vector (63 normalized coords + 15 flexion angles / 180). gestures/templates.py compares
live hands with these rows directly; there is no training step.

Sequence mode: one recording = one motion. The first hand's frames are saved to
data/sequences/<label>/<timestamp>.npz (vectors, wrist positions, timestamps).
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np

from . import features
from . import skeleton as sk
from .hand import Hand

STATIC, SEQUENCE = "static", "sequence"
META_COLUMNS = ["timestamp_ms", "hand_id", "handedness"]
FEATURE_COLUMNS = [f"f{i}" for i in range(features.FEATURE_VECTOR_SIZE)]


class Recorder:
    def __init__(self, data_dir: Path, static_labels: list[str], sequence_labels: list[str]) -> None:
        self.data_dir = Path(data_dir)
        self.labels = {STATIC: list(static_labels), SEQUENCE: list(sequence_labels)}
        self.mode = STATIC
        self.label_index = 0
        self.recording = False
        self.session_count = 0  # rows or frames captured in the current recording
        self._seq_frames: list[Hand] = []
        self._seq_hand_id: int | None = None

    # ---- controls -------------------------------------------------------

    @property
    def label(self) -> str:
        return self.labels[self.mode][self.label_index]

    def select(self, index: int) -> bool:
        if self.recording or not 0 <= index < len(self.labels[self.mode]):
            return False
        self.label_index = index
        return True

    def toggle_mode(self) -> None:
        if self.recording:
            return
        self.mode = SEQUENCE if self.mode == STATIC else STATIC
        self.label_index = 0

    def toggle_recording(self) -> Path | None:
        """Start or stop. Returns the saved file when a sequence recording stops."""
        if not self.recording:
            self.recording = True
            self.session_count = 0
            self._seq_frames, self._seq_hand_id = [], None
            return None
        self.recording = False
        if self.mode == SEQUENCE:
            return self._save_sequence()
        return None

    # ---- per frame ------------------------------------------------------

    def update(self, hands: list[Hand]) -> None:
        if not self.recording or not hands:
            return
        if self.mode == STATIC:
            # A coasting hand repeats the last pose seen, so it is not a new example.
            self._write_static([hand for hand in hands if not hand.coasting])
        else:
            if self._seq_hand_id is None:
                self._seq_hand_id = min(h.id for h in hands)
            hand = next((h for h in hands if h.id == self._seq_hand_id), None)
            if hand is not None:
                self._seq_frames.append(hand)
                self.session_count += 1

    def _write_static(self, hands: list[Hand]) -> None:
        path = self.data_dir / STATIC / f"{self.label}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        new = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if new:
                writer.writerow(META_COLUMNS + FEATURE_COLUMNS)
            for hand in hands:
                vec = features.vector(hand)
                writer.writerow([hand.timestamp_ms, hand.id, hand.handedness] + [f"{v:.6f}" for v in vec])
                self.session_count += 1

    def _save_sequence(self) -> Path | None:
        frames = self._seq_frames
        self._seq_frames = []
        if len(frames) < 2:
            return None
        path = self.data_dir / SEQUENCE / self.label / f"{int(time.time() * 1000)}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            vectors=np.stack([features.vector(h) for h in frames]),
            wrist=np.stack([h.image_pts[sk.WRIST, :2] for h in frames]),
            timestamps_ms=np.array([h.timestamp_ms for h in frames]),
            handedness=frames[0].handedness,
        )
        return path


# ---- loading / stats ----------------------------------------------------


def load_static(data_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (X, y, timestamps) from data/static/*.csv."""
    X, y, ts = [], [], []
    for path in sorted((Path(data_dir) / STATIC).glob("*.csv")):
        with path.open(newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if header is None:
                continue
            for row in reader:
                if len(row) != len(META_COLUMNS) + len(FEATURE_COLUMNS):
                    continue
                ts.append(int(row[0]))
                X.append([float(v) for v in row[len(META_COLUMNS) :]])
                y.append(path.stem)
    return np.array(X, dtype=np.float64).reshape(-1, features.FEATURE_VECTOR_SIZE), np.array(y), np.array(ts)


def dataset_stats(data_dir: Path) -> dict[str, dict[str, int]]:
    data_dir = Path(data_dir)
    stats: dict[str, dict[str, int]] = {STATIC: {}, SEQUENCE: {}}
    for path in sorted((data_dir / STATIC).glob("*.csv")):
        with path.open(encoding="utf-8") as f:
            stats[STATIC][path.stem] = max(sum(1 for _ in f) - 1, 0)
    for folder in sorted((data_dir / SEQUENCE).glob("*")):
        if folder.is_dir():
            stats[SEQUENCE][folder.name] = len(list(folder.glob("*.npz")))
    return stats
