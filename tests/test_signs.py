import numpy as np
import pytest

from conftest import hand_obj, make_hand
from handtracker import features, sign_app
from handtracker.config import Config
from handtracker.pipeline import FrameResult
from handtracker.renderer import Renderer
from handtracker.signs import LABELS, SHAPE, Templates, Transcript, Window, descriptor, save_sample, train


def result(world):
    hand = hand_obj(world, image=world * 2 + 0.5)
    return FrameResult(0, [hand], {hand.id: features.compute(hand, Config())})


def test_joint_degree_geometry_and_mirrored_preview():
    r = result(make_hand({"index": (0, 90, 30)}))
    assert r.feats[1].angles[4:6] == pytest.approx([90, 30])
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    original = descriptor(r, 4 / 3)
    renderer = Renderer(Config())
    font = sign_app.load_font()
    hud = sign_app.Hud("хоёр", 0.8, "нэг хоёр")
    previews = [sign_app.preview(frame, r, m, True, renderer, hud, font) for m in (False, True)]
    assert not np.array_equal(*previews)
    assert previews[0].shape == frame.shape
    assert not frame.any()
    np.testing.assert_array_equal(original, descriptor(r, 4 / 3))


def test_stability_uncertainty_and_release():
    t = Transcript()

    def step(ms, label, released=False):
        t.update(ms, label, released)

    step(0, "тав")
    step(150, None)
    step(200, "тав")
    step(350, "тав")
    assert t.words == []
    step(360, "тав")
    step(800, "тав")
    step(900, None, True)
    step(990, None)
    step(1200, "тав")
    step(1400, "тав")
    assert t.words == ["тав"]
    step(1500, None, True)
    step(1800, None, True)
    step(2000, "тав")
    step(2160, "тав")
    assert t.words == ["тав", "тав"]


def test_window_preserves_order_and_resets_on_tracking_loss():
    window = Window()
    for ms in range(0, 601, 100):
        frame = np.full(SHAPE[1:], float(ms))
        frame[:, 0] = 4
        sample = window.update(ms, frame)
    assert sample is not None
    assert sample[0, 0, 1] == 0
    assert sample[-1, 0, 1] == 600
    assert window.update(700, None) is None
    assert window.update(800, frame) is None
    assert window.update(1500, frame) is None


def test_two_hand_slots_are_order_independent_and_preserve_relative_position(open_hand):
    left = hand_obj(open_hand * [-1, 1, 1], hid=2, handedness="Left", image=open_hand * 2 + [0.2, 0.5, 0])
    right = hand_obj(open_hand, image=open_hand * 2 + [0.8, 0.5, 0])
    feats = {hand.id: features.compute(hand, Config()) for hand in (left, right)}
    sample = descriptor(FrameResult(0, [left, right], feats), 4 / 3)
    assert sample is not None
    assert list(sample[:, 0]) == [4, 4]
    assert sample[0, -2] < 0 < sample[1, -2]
    np.testing.assert_array_equal(sample, descriptor(FrameResult(0, [right, left], feats), 4 / 3))


def test_train_holdout_and_reject(tmp_path):
    model_path = tmp_path / "model.npz"
    for session in ("day1", "day2"):
        for i, label in enumerate(LABELS):
            sample = np.full(SHAPE, i + 0.01 * (session == "day2"))
            save_sample(tmp_path, session, label, sample)
    with pytest.raises(ValueError, match="held-out"):
        train(tmp_path, "absent", model_path)
    train(tmp_path, "day2", model_path)
    model = Templates.load(model_path)
    assert len(model.samples) == len(LABELS)
    assert np.all(model.samples % 1 == 0)
    assert model.predict(np.zeros(SHAPE)) == (LABELS[0], 1)
    assert model.predict(np.full(SHAPE, 20))[0] is None
    assert model.predict(np.full(SHAPE, 0.5))[0] is None


def test_templates_use_motion_order():
    motion = np.broadcast_to(np.linspace(0, 1, SHAPE[0])[:, None, None], SHAPE)
    background = np.full(SHAPE, 0.5)
    model = Templates(np.stack([motion, background]), np.array(["арван тав", "background"]))
    assert model.predict(motion)[0] == "арван тав"
    assert model.predict(motion[::-1])[0] is None


def test_sign_cli_rejects_command_flag():
    with pytest.raises(SystemExit) as exc:
        sign_app.main(["--commands"])
    assert exc.value.code == 2


def test_sign_cli_record_train_replay(monkeypatch, tmp_path, capsys):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from handtracker import main as cli
    from handtracker.signs import main as train_cli

    data = tmp_path / "samples"
    model = tmp_path / "model.npz"
    video = tmp_path / "test.mp4"
    video.touch()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    keys = []
    # Distinct synthetic classes exercise the runtime and UI wiring. They are not sign data.
    values = np.repeat(np.arange(len(LABELS)), 10)
    replay = False

    def camera(_index, _width, _height, mirror, path):
        assert not mirror
        assert path == str(video)
        count = 11 if replay else len(values)
        frames = iter((frame, number * 100) for number in range(count))
        return nullcontext(SimpleNamespace(read=lambda: next(frames, None)))

    def pipeline(_cfg, *, mirrored, controller):
        assert not mirrored
        assert not controller
        return SimpleNamespace(
            process=lambda _frame, ts: SimpleNamespace(hands=[True], timestamp_ms=ts),
            close=lambda: None,
        )

    monkeypatch.setattr(sign_app, "open_camera", camera)
    monkeypatch.setattr(sign_app, "Pipeline", pipeline)
    monkeypatch.setattr(
        sign_app,
        "descriptor",
        lambda result, _aspect: np.full((2, SHAPE[-1]), values[result.timestamp_ms // 100]),
    )
    monkeypatch.setattr(sign_app, "load_font", object)
    monkeypatch.setattr(sign_app, "preview", lambda *_: frame)
    monkeypatch.setattr(sign_app.cv2, "imshow", lambda *_: None)
    monkeypatch.setattr(sign_app.cv2, "getWindowProperty", lambda *_: 1)
    monkeypatch.setattr(sign_app.cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(sign_app.cv2, "waitKey", lambda _: keys.pop(0))
    options = ["--video", str(video), "--data", str(data), "--sign-model", str(model)]
    for session in ("first", "holdout"):
        for i in range(len(LABELS)):
            keys.extend([ord(str(i + 1)), *([-1] * 7), ord("r"), -1])
        with pytest.raises(SystemExit) as exc:
            cli.main(["sign", "--session", session, *options])
        assert exc.value.code == 0
    assert len(list(data.glob("*/*/*.npy"))) == 2 * len(LABELS)
    train_cli(["--data", str(data), "--output", str(model), "--holdout", "holdout"])
    assert f"{len(LABELS)}/{len(LABELS)}" in capsys.readouterr().out
    replay = True
    values = np.zeros(11)
    with pytest.raises(SystemExit) as exc:
        cli.main(["sign", "--headless", *options])
    assert exc.value.code == 0
    assert "11 frames, hands in 11. Text: нэг" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("label", "ok"),
    [
        ("нэг", True),
        ("сайн байна уу", True),
        ("ковид-19", True),
        ("background", True),
        ("", False),
        ("../evil", False),
        ("a/b", False),
        (" лидер", False),
        ("үг ", False),
        ("x" * 49, False),
        (".hidden", False),
    ],
)
def test_valid_label(label, ok):
    from handtracker.signs import valid_label

    assert valid_label(label) is ok


def test_vocabulary_file(tmp_path):
    from handtracker.signs import BACKGROUND, add_to_vocabulary, load_vocabulary

    path = tmp_path / "vocabulary.txt"
    assert load_vocabulary(path) == list(LABELS)
    words = add_to_vocabulary(" баярлалаа ", path)
    assert words[-2:] == ["баярлалаа", BACKGROUND]
    assert add_to_vocabulary("баярлалаа", path) == words
    path.write_text(path.read_text(encoding="utf-8") + "bad/one\nbackground\n", encoding="utf-8")
    assert load_vocabulary(path) == words
    with pytest.raises(ValueError, match="letters"):
        add_to_vocabulary("a/b", path)


def test_any_vocabulary_trains_without_holdout(tmp_path, capsys):
    from handtracker.signs import BACKGROUND, sample_counts
    from handtracker.signs import main as train_cli

    model_path = tmp_path / "custom.npz"
    for i, label in enumerate(["сайн байна уу", "баярлалаа", BACKGROUND]):
        save_sample(tmp_path / "data", "s1", label, np.full(SHAPE, float(i)))
    assert sample_counts(tmp_path / "data") == {"s1": {"сайн байна уу": 1, "баярлалаа": 1, BACKGROUND: 1}}
    train_cli(["--data", str(tmp_path / "data"), "--output", str(model_path)])
    assert "accuracy was not measured" in capsys.readouterr().out
    model = Templates.load(model_path)
    assert model.vocabulary == ["баярлалаа", "сайн байна уу"]
    assert model.predict(np.zeros(SHAPE))[0] == "сайн байна уу"

    np.savez(model_path, samples=np.zeros((1, *SHAPE)), labels=np.array(["нэг"]))
    with pytest.raises(ValueError, match="Incompatible"):
        Templates.load(model_path)
    only_background = tmp_path / "bg"
    save_sample(only_background, "s1", BACKGROUND, np.zeros(SHAPE))
    with pytest.raises(ValueError, match="at least one sign"):
        train(only_background, None, model_path)


def test_parse_labels():
    import argparse

    assert sign_app.parse_labels("сайн уу, баярлалаа") == ("сайн уу", "баярлалаа", "background")
    with pytest.raises(argparse.ArgumentTypeError):
        sign_app.parse_labels(",".join(str(i) for i in range(9)))
