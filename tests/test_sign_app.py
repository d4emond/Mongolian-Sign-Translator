"""The desktop sign window, driven with a fake camera and pipeline."""

import argparse
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import hand_obj, make_hand
from handtracker import features, sign_app
from handtracker import main as cli
from handtracker.config import Config
from handtracker.pipeline import FrameResult
from handtracker.recognition.matcher import Match
from handtracker.recognition.templates import TemplateStore
from handtracker.renderer import Renderer
from test_recognition import FIST, HEAD, hand_at


def test_preview_draws_and_mirrors_without_touching_the_frame():
    world = make_hand({"index": (0, 90, 30)})
    hand = hand_obj(world, image=world * 2 + 0.5)
    shown = FrameResult(0, [hand], {hand.id: features.compute(hand, Config())})
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    fonts = sign_app.load_font()
    rows = [
        Match(label, 0.1 * i, 0.9, "good", True, "0" * 12, "day1", None, 2)
        for i, label in enumerate(["хоёр", "нэг", "тав"], 1)
    ]
    hud = sign_app.Hud(rows, "хоёр", "нэг хоёр", notes=["тэмдэглэл", ""])
    before = hand.image_pts.copy()
    views = [sign_app.preview(frame, shown, m, True, Renderer(Config()), hud, fonts) for m in (False, True)]
    assert views[0].shape == frame.shape
    assert not np.array_equal(*views)
    assert not frame.any()
    np.testing.assert_array_equal(hand.image_pts, before)
    empty = sign_app.preview(frame, shown, False, False, Renderer(Config()), sign_app.Hud(), fonts)
    assert not np.array_equal(empty, views[0])


def test_parse_labels():
    assert sign_app.parse_labels("сайн  уу, баярлалаа") == ("сайн уу", "баярлалаа", "background")
    for text in (",".join(str(i) for i in range(9)), "", "a/b"):
        with pytest.raises(argparse.ArgumentTypeError):
            sign_app.parse_labels(text)


@pytest.mark.parametrize(
    "options", [["--commands"], ["--headless"], ["--session", "a b"], ["--video", "none.mp4"]]
)
def test_bad_options_are_refused(options):
    with pytest.raises(SystemExit) as exc:
        sign_app.main(options)
    assert exc.value.code == 2


def test_record_then_recognize_end_to_end(monkeypatch, tmp_path, capsys):
    """Record two signs with the keyboard, then recognize a new performance of each."""
    video = tmp_path / "clip.mp4"
    video.touch()
    root = tmp_path / "templates"
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    script, keys = [], []

    def signing(kind, shift=0.0):
        for t in np.linspace(0, 1, 20):
            if kind == "side":
                yield hand_at(0.4 + 0.3 * t + shift, 0.5)
            else:
                yield hand_at(0.62 + shift, 0.45, bends=FIST)

    def movement(kind, key_before=(), shift=0.0):
        """Frames for one movement followed by a pause, with keys pressed just before it."""
        script.extend([None] * max(len(key_before), 1))
        keys.extend(key_before or [-1])
        for hand in signing(kind, shift):
            script.append(hand)
            keys.append(-1)
        script.extend([None] * 12)
        keys.extend([-1] * 12)

    def camera(_index, _width, _height, mirror, path):
        assert not mirror
        assert path == str(video)
        frames = iter([(frame, 33 * i) for i in range(len(script))])
        return nullcontext(SimpleNamespace(read=lambda: next(frames, None)))

    def pipeline(_cfg, *, mirrored, controller):
        assert not mirrored
        assert not controller

        def process(_frame, ts):
            hand = script[ts // 33]
            hands = [hand] if hand else []
            feats = {h.id: features.compute(h, Config()) for h in hands}
            return FrameResult(ts, hands, feats, head=HEAD)

        return SimpleNamespace(process=process, close=lambda: None)

    pressed = iter(keys)
    monkeypatch.setattr(sign_app, "open_camera", camera)
    monkeypatch.setattr(sign_app, "Pipeline", pipeline)
    monkeypatch.setattr(sign_app, "preview", lambda *_: frame)
    monkeypatch.setattr(sign_app.cv2, "imshow", lambda *_: None)
    monkeypatch.setattr(sign_app.cv2, "getWindowProperty", lambda *_: 1)
    monkeypatch.setattr(sign_app.cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(sign_app.cv2, "waitKey", lambda _: next(pressed))
    options = ["--video", str(video), "--templates", str(root)]

    movement("side", [ord("1"), ord("r")])
    movement("fist", [ord("2"), ord("r")])
    movement("side")  # not armed any more: recognized instead of saved
    with pytest.raises(SystemExit) as exc:
        cli.main(["sign", "--session", "day1", "--labels", "нэг,хоёр", *options])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert sign_app.SETUP in out
    assert "Text: нэг" in out
    store = TemplateStore(root)
    assert store.load() == 2
    assert store.counts() == {"day1": {"нэг": 1, "хоёр": 1}}

    script.clear()
    movement("fist", shift=0.01)
    movement("side", shift=-0.01)
    del script[-12:]  # the clip ends during the last sign
    with pytest.raises(SystemExit) as exc:
        cli.main(["sign", "--headless", *options])
    assert exc.value.code == 0
    assert "Text: хоёр нэг" in capsys.readouterr().out
