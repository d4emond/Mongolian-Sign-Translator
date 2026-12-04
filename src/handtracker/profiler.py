"""Per-stage timing (Section 9): where does each frame's time go?"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np


class Profiler:
    def __init__(self, window: int = 120) -> None:
        self.window = window
        self._samples: dict[str, deque[float]] = {}
        self._totals: dict[str, list] = {}  # everything, for end-of-run reports

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.add(name, (time.perf_counter() - t0) * 1000.0)

    def add(self, name: str, ms: float) -> None:
        self._samples.setdefault(name, deque(maxlen=self.window)).append(ms)
        self._totals.setdefault(name, []).append(ms)

    def recent(self) -> dict[str, float]:
        """Median ms per stage over the recent window, in first-seen order."""
        return {k: float(np.median(v)) for k, v in self._samples.items() if v}

    def summary(self, skip: int = 10) -> dict[str, dict[str, float]]:
        """Median and 90th percentile per stage over the whole run (first `skip` frames ignored)."""
        out = {}
        for k, v in self._totals.items():
            data = v[skip:] if len(v) > skip else v
            if data:
                out[k] = {
                    "median": float(np.median(data)),
                    "p90": float(np.percentile(data, 90)),
                    "n": len(data),
                }
        return out

    def report(self, skip: int = 10) -> str:
        lines = [f"{'stage':<12}{'median':>9}{'p90':>9}  (ms)"]
        for k, s in self.summary(skip).items():
            lines.append(f"{k:<12}{s['median']:>9.1f}{s['p90']:>9.1f}")
        return "\n".join(lines)
