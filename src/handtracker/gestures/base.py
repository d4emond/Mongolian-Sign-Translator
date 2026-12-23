from __future__ import annotations

from ..features import HandFeatures
from ..hand import Hand

Prediction = tuple[str, float] | None  # (label, match quality 0..1), or None for "no pose"


class PoseClassifier:
    name = "base"

    def classify(self, hand: Hand, feats: HandFeatures) -> Prediction:
        raise NotImplementedError
