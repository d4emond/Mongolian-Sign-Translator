"""Pose classifier that compares a hand with the poses you recorded yourself.

Nothing is fitted: the recorded rows are the reference. The closest one wins if it is close enough.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import features
from ..features import HandFeatures
from ..hand import Hand
from ..recorder import STATIC, load_static
from .base import PoseClassifier, Prediction

NONE_LABEL = "none"  # recorded examples of "no pose": matching one means no result


def has_recorded_poses(data_dir: Path) -> bool:
    """True if at least one real pose (not just "none") was recorded."""
    folder = Path(data_dir) / STATIC
    return any(p.stem != NONE_LABEL and p.stat().st_size > 0 for p in folder.glob("*.csv"))


class TemplateClassifier(PoseClassifier):
    name = "templates"

    def __init__(self, data_dir: Path, max_distance: float = 0.35) -> None:
        self.samples, self.labels, _ = load_static(data_dir)
        if not len(self.labels) or set(self.labels.tolist()) == {NONE_LABEL}:
            folder = Path(data_dir) / STATIC
            raise ValueError(f"No recorded poses in {folder}. Record some with the R key first.")
        self.max_distance = max_distance

    def distances(self, hand: Hand) -> np.ndarray:
        """Root-mean-square difference to every recorded example (palm lengths and half-turns)."""
        return np.asarray(np.sqrt(np.mean((self.samples - features.vector(hand)) ** 2, axis=1)))

    def classify(self, hand: Hand, feats: HandFeatures) -> Prediction:
        found = self.distances(hand)
        index = int(np.argmin(found))
        distance, label = float(found[index]), str(self.labels[index])
        if label == NONE_LABEL or distance > self.max_distance:
            return None
        return (label, 1.0 - distance / self.max_distance)
