"""Turns a noisy per-frame pose label into clean start/hold/end transitions."""

from __future__ import annotations


class PoseDebouncer:
    """
    - A label must be seen continuously for `hold_ms` before it becomes active (fires once).
    - After `long_hold_ms` active, a "<label>_hold" fires once.
    - The same label coming back within `refire_cooldown_ms` of ending doesn't fire again,
      so a flickery detection can't spam commands.
    """

    def __init__(self, hold_ms: int = 150, long_hold_ms: int = 800, refire_cooldown_ms: int = 400) -> None:
        self.hold_ms = hold_ms
        self.long_hold_ms = long_hold_ms
        self.refire_cooldown_ms = refire_cooldown_ms
        self.active: str | None = None
        self._active_since = 0
        self._long_fired = False
        self._candidate: str | None = None
        self._candidate_since = 0
        self._last_ended: tuple[str, int] | None = None

    def update(self, label: str | None, t_ms: int) -> list[tuple[str, str]]:
        """Returns a list of (kind, label) with kind in {"start", "hold", "end"}."""
        out: list[tuple[str, str]] = []

        if label != self._candidate:
            self._candidate, self._candidate_since = label, t_ms

        stable = t_ms - self._candidate_since >= self.hold_ms
        if stable and self._candidate != self.active:
            if self.active is not None:
                out.append(("end", self.active))
                self._last_ended = (self.active, t_ms)
            self.active = self._candidate
            self._active_since = t_ms
            self._long_fired = False
            if self.active is not None and not self._recently_ended(self.active, t_ms):
                out.append(("start", self.active))
            elif self.active is not None:
                self._long_fired = True  # a suppressed refire shouldn't sneak in a hold either

        if (
            self.active is not None
            and not self._long_fired
            and t_ms - self._active_since >= self.long_hold_ms
        ):
            self._long_fired = True
            out.append(("hold", self.active))
        return out

    def _recently_ended(self, label: str, t_ms: int) -> bool:
        return (
            self._last_ended is not None
            and self._last_ended[0] == label
            and t_ms - self._last_ended[1] < self.refire_cooldown_ms
        )
