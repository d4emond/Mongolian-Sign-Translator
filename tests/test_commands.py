import pytest

from handtracker.commands import BindingError, CommandDispatcher, load_bindings
from handtracker.config import PROJECT_ROOT
from handtracker.gestures.events import GestureEvent


class FakeExecutor:
    def __init__(self):
        self.calls = []

    def key(self, keys):
        self.calls.append(("key", tuple(keys)))

    def click(self, button, count):
        self.calls.append(("click", button, count))

    def scroll(self, dy):
        self.calls.append(("scroll", dy))

    def shell(self, cmd):
        self.calls.append(("shell", cmd))


def ev(name, t=0, hand="Right"):
    return GestureEvent(name=name, kind="pose", hand_id=1, handedness=hand, timestamp_ms=t)


BINDINGS = {
    "swipe_right": {"action": "key", "keys": ["cmd", "right"]},
    "pinch": {"action": "click", "hand": "Right"},
    "thumbs_up": {"action": "shell", "cmd": "say hi", "cooldown_ms": 1000},
}


def test_disarmed_only_logs():
    ex, logs = FakeExecutor(), []
    d = CommandDispatcher(BINDINGS, armed=False, executor=ex, log=logs.append)
    assert d.handle(ev("swipe_right")) == "key cmd+right"
    assert ex.calls == []
    assert "disarmed" in logs[0]


def test_armed_executes_with_filters_and_cooldown():
    ex = FakeExecutor()
    d = CommandDispatcher(BINDINGS, armed=True, executor=ex, log=lambda s: None)
    d.handle(ev("swipe_right"))
    d.handle(ev("pinch", hand="Left"))  # wrong hand
    d.handle(ev("pinch", hand="Right"))
    d.handle(ev("thumbs_up", t=0))
    d.handle(ev("thumbs_up", t=500))  # in cooldown
    d.handle(ev("thumbs_up", t=1500))
    d.handle(ev("unbound"))
    assert ex.calls == [
        ("key", ("cmd", "right")),
        ("click", "left", 1),
        ("shell", "say hi"),
        ("shell", "say hi"),
    ]


@pytest.mark.parametrize(
    "bad",
    [
        {"action": "launch"},
        {"action": "key"},
        {"action": "key", "keys": []},
        {"action": "shell"},
        {"action": "click", "hand": "Both"},
    ],
)
def test_invalid_bindings_rejected(bad):
    with pytest.raises(BindingError):
        CommandDispatcher({"x": bad})


def test_repo_gestures_yaml_is_valid():
    bindings = load_bindings(PROJECT_ROOT / "gestures.yaml")
    assert "swipe_right" in bindings


@pytest.mark.parametrize("text", ["- a\n- b\n", "bindings:\n  - fist\n", "42\n"])
def test_malformed_file_raises_binding_error(tmp_path, text):
    path = tmp_path / "g.yaml"
    path.write_text(text)
    with pytest.raises(BindingError, match="mapping"):
        load_bindings(path)


def test_empty_bindings_section_is_allowed(tmp_path):
    path = tmp_path / "g.yaml"
    path.write_text("bindings:\n")
    assert load_bindings(path) == {}
