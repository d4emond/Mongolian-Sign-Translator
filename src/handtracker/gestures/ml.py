"""Pose classifier backed by a model trained with `python -m handtracker.train`."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import features
from ..features import HandFeatures
from ..hand import Hand
from .base import PoseClassifier, Prediction

NONE_LABEL = "none"


class MLClassifier(PoseClassifier):
    name = "ml"

    def __init__(self, path: Path, min_confidence: float = 0.7) -> None:
        import joblib  # installed with scikit-learn; imported lazily so rules-only use doesn't need it

        bundle = joblib.load(path)
        if bundle.get("feature_size") != features.FEATURE_VECTOR_SIZE:
            raise ValueError(
                f"{path} was trained on {bundle.get('feature_size')} features, "
                f"expected {features.FEATURE_VECTOR_SIZE}. Retrain it."
            )
        self.model = bundle["model"]
        self.labels = list(self.model.classes_)
        self.min_confidence = min_confidence

    def classify(self, hand: Hand, feats: HandFeatures) -> Prediction:
        probs = self.model.predict_proba(features.vector(hand)[None, :])[0]
        i = int(np.argmax(probs))
        label, conf = self.labels[i], float(probs[i])
        if label == NONE_LABEL or conf < self.min_confidence:
            return None
        return (label, conf)
