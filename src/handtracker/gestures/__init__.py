"""Gesture recognition (Section 7).

Per frame: a pose classifier (rules, or poses you recorded) labels each hand, a
debouncer turns noisy labels into clean events, and a swipe detector watches
hand motion. Everything comes out as GestureEvents on an EventBus.
"""

from .engine import GestureEngine
from .events import EventBus, GestureEvent

__all__ = ["EventBus", "GestureEngine", "GestureEvent"]
