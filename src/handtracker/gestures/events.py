from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger(__name__)

POSE, POSE_HOLD, SWIPE, PINCH = "pose", "pose_hold", "swipe", "pinch"


@dataclass(frozen=True)
class GestureEvent:
    name: str  # e.g. "fist", "fist_hold", "swipe_left", "pinch_down"
    kind: str  # pose | pose_hold | swipe | pinch
    hand_id: int
    handedness: str
    timestamp_ms: int
    quality: float = 1.0  # how well the pose matched, 0..1 (not a probability)
    data: dict[str, Any] = field(default_factory=dict)


Listener = Callable[[GestureEvent], object]  # return values are ignored


class EventBus:
    """Minimal publish/subscribe. A listener that raises doesn't stop the others."""

    def __init__(self) -> None:
        self._listeners: list[Listener] = []

    def subscribe(self, listener: Listener) -> Listener:
        self._listeners.append(listener)
        return listener

    def unsubscribe(self, listener: Listener) -> None:
        self._listeners.remove(listener)

    def publish(self, event: GestureEvent) -> None:
        for listener in list(self._listeners):
            try:
                listener(event)
            except Exception:
                log.exception("listener %r failed on %s", listener, event.name)
