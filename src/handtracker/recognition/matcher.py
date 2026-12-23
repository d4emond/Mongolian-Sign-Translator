"""Which saved example is this movement closest to?

The answer is a ranked list of distances. `similarity` only rescales a distance to 0..1 for drawing a
bar. It is not a probability that the sign is correct.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .dtw import dtw_costs
from .features import STEPS, WIDTH, prepare
from .templates import BACKGROUND, TemplateStore

# Set from scripts/measure_recognition.py, which uses SYNTHETIC hands: at 0.25 it keeps 96% of repeated
# signs and rejects 92% of movements that were never saved. Real cameras, light and signers differ, so
# adjust it in the studio settings or with --threshold.
THRESHOLD = 0.25
MARGIN = 1.15  # the runner-up must be this many times further away before a word is added by itself
NOISE_FLOOR = 0.02  # two signs that are both closer than this cannot be told apart by their distance
SIMILARITY_SCALE = 0.25


def similarity(distance: float) -> float:
    return math.exp(-distance / SIMILARITY_SCALE)


@dataclass
class Match:
    label: str
    distance: float  # average weighted difference per frame: 0 is identical
    similarity: float  # the distance rescaled to 0..1, for display only
    quality: str  # "good" | "fair" | "weak"
    accepted: bool  # close enough, and closer than any "background" example
    template_id: str
    session: str
    entry_id: int | None
    examples: int  # how many examples this sign has

    def to_json(self) -> dict[str, Any]:
        return {**asdict(self), "distance": round(self.distance, 4), "similarity": round(self.similarity, 3)}


class Matcher:
    def __init__(self, store: TemplateStore, threshold: float = THRESHOLD, margin: float = MARGIN) -> None:
        self.store = store
        self.threshold = threshold
        self.margin = margin
        self._version: int | None = None
        self._sequences = np.zeros((0, STEPS, WIDTH))

    def distances(self, frames: np.ndarray) -> np.ndarray:
        """Distance to every saved example, in the store's order."""
        if self._version != self.store.version:
            rows = [prepare(t.frames) for t in self.store.templates]
            self._sequences = np.stack(rows) if rows else np.zeros((0, STEPS, WIDTH))
            self._version = self.store.version
        return dtw_costs(prepare(frames), self._sequences)

    def match(self, frames: np.ndarray, top: int = 5, allowed: set[str] | None = None) -> list[Match]:
        """The closest signs, one entry per sign. `allowed` limits the search to these labels."""
        costs = self.distances(frames)
        templates = self.store.templates
        examples: dict[str, int] = {}
        for template in templates:
            examples[template.label] = examples.get(template.label, 0) + 1
        resting = [float(c) for c, t in zip(costs, templates, strict=True) if t.label == BACKGROUND]
        background = min(resting, default=math.inf)
        out: list[Match] = []
        used = {BACKGROUND}
        for index in np.argsort(costs, kind="stable"):
            template, distance = templates[index], float(costs[index])
            if template.label in used or (allowed is not None and template.label not in allowed):
                continue
            used.add(template.label)
            close = distance <= self.threshold
            out.append(
                Match(
                    template.label,
                    distance,
                    similarity(distance),
                    "good" if distance <= self.threshold / 2 else "fair" if close else "weak",
                    close and distance < background,
                    template.id,
                    template.session,
                    template.entry_id,
                    examples[template.label],
                )
            )
            if len(out) >= top:
                break
        return out

    def decide(self, matches: list[Match]) -> Match | None:
        """The best match if it is accepted and clearly closer than the next sign, else None."""
        if not matches or not matches[0].accepted:
            return None
        if len(matches) > 1 and matches[1].distance < self.margin * max(matches[0].distance, NOISE_FLOOR):
            return None
        return matches[0]

    def rank_all(self, frames: np.ndarray) -> list[dict[str, Any]]:
        """Every saved example, closest first."""
        costs = self.distances(frames)
        return [
            {
                "id": template.id,
                "label": template.label,
                "session": template.session,
                "distance": round(float(costs[index]), 4),
                "similarity": round(similarity(float(costs[index])), 3),
                "accepted": bool(costs[index] <= self.threshold),
            }
            for index in np.argsort(costs, kind="stable")
            for template in (self.store.templates[index],)
        ]
