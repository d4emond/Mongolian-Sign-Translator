"""Maps gesture events to OS actions, configured in gestures.yaml (Section 7).

Disarmed by default: events are only logged. Arm with the C key or --commands.
On macOS, sending keys and clicks needs Accessibility permission for the app
you launch from (System Settings > Privacy & Security > Accessibility).
"""

from __future__ import annotations

import logging
import shlex
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .gestures.events import GestureEvent

logger = logging.getLogger(__name__)

ACTIONS = ("key", "click", "scroll", "shell", "log")


class BindingError(ValueError):
    pass


def load_bindings(path: Path) -> dict[str, dict[str, Any]]:
    import yaml

    path = Path(path)
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise BindingError(f"{path}: expected a mapping of gesture names to bindings")
    bindings = data.get("bindings", data) or {}
    if not isinstance(bindings, dict):
        raise BindingError(f"{path}: 'bindings' must be a mapping of gesture names to bindings")
    for name, b in bindings.items():
        validate_binding(str(name), b)
    return bindings


def validate_binding(name: str, b: Any) -> None:
    if not isinstance(b, dict) or b.get("action") not in ACTIONS:
        raise BindingError(f"{name}: 'action' must be one of {', '.join(ACTIONS)}")
    if b["action"] == "key" and not (isinstance(b.get("keys"), list) and b["keys"]):
        raise BindingError(f"{name}: key action needs a non-empty 'keys' list")
    if b["action"] == "shell" and not b.get("cmd"):
        raise BindingError(f"{name}: shell action needs 'cmd'")
    if "hand" in b and b["hand"] not in ("Left", "Right"):
        raise BindingError(f"{name}: 'hand' must be Left or Right")


class PynputExecutor:
    """Performs actions with pynput. Imported lazily so the app runs without it."""

    def __init__(self) -> None:
        from pynput import keyboard, mouse

        self._kb = keyboard.Controller()
        self._mouse = mouse.Controller()
        self._Key = keyboard.Key
        self._Button = mouse.Button

    def _key(self, name: str) -> Any:
        if len(name) == 1:
            return name
        try:
            return getattr(self._Key, name)
        except AttributeError:
            raise BindingError(f"unknown key '{name}'") from None

    def key(self, keys: list[str]) -> None:
        resolved = [self._key(k) for k in keys]
        for k in resolved:
            self._kb.press(k)
        for k in reversed(resolved):
            self._kb.release(k)

    def click(self, button: str = "left", count: int = 1) -> None:
        self._mouse.click(getattr(self._Button, button), count)

    def scroll(self, dy: int) -> None:
        self._mouse.scroll(0, dy)

    def shell(self, cmd: str) -> None:
        subprocess.Popen(shlex.split(cmd), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


class CommandDispatcher:
    def __init__(
        self,
        bindings: dict[str, dict[str, Any]],
        armed: bool = False,
        executor: Any | None = None,
        log: Callable[[str], None] = logger.info,
    ) -> None:
        for name, b in bindings.items():
            validate_binding(name, b)
        self.bindings = bindings
        self.armed = armed
        self._executor = executor
        self._log = log
        self._last_fired: dict[str, int] = {}

    @classmethod
    def from_file(cls, path: Path, armed: bool = False) -> CommandDispatcher:
        return cls(load_bindings(path), armed=armed)

    def _get_executor(self):
        if self._executor is None:
            self._executor = PynputExecutor()
        return self._executor

    def handle(self, event: GestureEvent) -> str | None:
        """Event bus listener. Returns a description of what ran (or would run)."""
        b = self.bindings.get(event.name)
        if b is None:
            return None
        if b.get("hand") and b["hand"] != event.handedness:
            return None
        cooldown = int(b.get("cooldown_ms", 0))
        last = self._last_fired.get(event.name)
        if last is not None and event.timestamp_ms - last < cooldown:
            return None
        self._last_fired[event.name] = event.timestamp_ms

        desc = describe(b)
        if not self.armed or b["action"] == "log":
            self._log(f"{event.name} -> {desc}" + ("" if self.armed else " (disarmed)"))
            return desc

        ex = self._get_executor()
        action = b["action"]
        if action == "key":
            ex.key(b["keys"])
        elif action == "click":
            ex.click(b.get("button", "left"), int(b.get("count", 1)))
        elif action == "scroll":
            ex.scroll(int(b.get("amount", -3)))
        elif action == "shell":
            ex.shell(b["cmd"])
        self._log(f"{event.name} -> {desc}")
        return desc


def describe(b: dict[str, Any]) -> str:
    a = b["action"]
    if a == "key":
        return "key " + "+".join(b["keys"])
    if a == "click":
        return f"click {b.get('button', 'left')}"
    if a == "scroll":
        return f"scroll {b.get('amount', -3)}"
    if a == "shell":
        return f"shell `{b['cmd']}`"
    return "log"
