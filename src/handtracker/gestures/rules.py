"""Hand-written pose rules over finger states. Order matters: first match wins."""

from __future__ import annotations

import numpy as np

from .. import skeleton as sk
from ..config import Config
from ..features import CURLED, EXTENDED, HandFeatures
from ..hand import Hand
from .base import PoseClassifier, Prediction


class RuleClassifier(PoseClassifier):
    name = "rules"

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg

    def classify(self, hand: Hand, feats: HandFeatures) -> Prediction:
        s = feats.finger_states
        ext = {f for f, v in s.items() if v == EXTENDED}
        curled = {f for f, v in s.items() if v == CURLED}
        others = {"middle", "ring", "pinky"}

        if feats.pinch["index"] < self.cfg.pinch_max:
            if others <= ext:
                return ("ok", 1.0)
            return ("pinch", 1.0)

        if {"index", "middle", "ring", "pinky"} <= curled:
            if s["thumb"] == EXTENDED and _thumb_points_up(hand):
                return ("thumbs_up", 1.0)
            if s["thumb"] != EXTENDED:
                return ("fist", 1.0)
            return None

        if "index" in ext and not (others & ext):
            return ("point", 1.0)

        if {"index", "middle"} <= ext and not ({"ring", "pinky"} & ext):
            return ("peace", 1.0)

        if {"index", "middle", "ring", "pinky"} <= ext and s["thumb"] != CURLED:
            return ("open_palm", 1.0)

        return None


def _thumb_points_up(hand: Hand) -> bool:
    """Thumb direction is mostly upward in camera space (y points down)."""
    d = hand.world_pts[sk.THUMB_TIP] - hand.world_pts[sk.THUMB_MCP]
    n = np.linalg.norm(d)
    return bool(n > 1e-9 and d[1] / n < -0.7)
