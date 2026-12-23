"""The interactive app's controls and HUD state, driven without a camera or window."""

import numpy as np
import pytest

from conftest import pose
from handtracker.commands import CommandDispatcher
from handtracker.config import Config
from handtracker.gestures import GestureEngine
from handtracker.gestures.rules import RuleClassifier
from handtracker.main import KEY_ESC, App, FpsMeter, camera_warnings, parse_args, rec_line
from handtracker.pipeline import Pipeline
from handtracker.recorder import Recorder
from test_pipeline import FakeDetector

FRAME = np.zeros((120, 160, 3), dtype=np.uint8)


class FakeCamera:
    def __init__(self, index=0, is_file=False):
        self.index, self.is_file = index, is_file
        self.mirror = True
        self.black_frames = 0
        self.low_light = False
        self.released = False

    def release(self):
        self.released = True


@pytest.fixture
def app(tmp_path):
    cfg = Config(classifier="rules", data_dir=tmp_path)
    det = FakeDetector(pose("fist"))
    pipe = Pipeline(cfg, detector=det, engine=GestureEngine(cfg, classifier=RuleClassifier(cfg)))
    logged = []
    dispatcher = CommandDispatcher({"fist": {"action": "log"}}, log=logged.append)
    a = App(
        cfg,
        FakeCamera(),
        pipe,
        dispatcher,
        recorder=Recorder(tmp_path, cfg.static_labels, cfg.sequence_labels),
        camera_opener=lambda cam, cfg: FakeCamera(cam.index + 1),
    )
    a.logged = logged
    return a


@pytest.mark.parametrize("key", [ord("q"), KEY_ESC])
def test_quit_keys_stop_the_loop(app, key):
    assert app.handle_key(key)
    assert not app.running


def test_unbound_key_is_ignored(app):
    assert not app.handle_key(ord("z"))
    assert app.running


@pytest.mark.parametrize(
    ("key", "flag"),
    [
        ("l", "show_indices"),
        ("b", "show_bbox"),
        ("f", "show_features"),
        ("w", "show_world"),
        ("p", "show_profile"),
    ],
)
def test_debug_flag_keys_toggle(app, key, flag):
    before = getattr(app.renderer.flags, flag)
    app.handle_key(ord(key))
    assert getattr(app.renderer.flags, flag) is not before
    app.handle_key(ord(key))
    assert getattr(app.renderer.flags, flag) is before


def test_mirror_key_updates_camera_and_detector(app):
    app.handle_key(ord("m"))
    assert app.camera.mirror is False
    assert app.pipeline.detector.mirrored_input is False


def test_smoothing_and_commands_toggle(app):
    app.handle_key(ord("s"))
    assert app.pipeline.tracker.smoothing is False
    app.handle_key(ord("c"))
    assert app.dispatcher.armed is True


def test_next_camera_switches_live_cameras_only(app):
    app.handle_key(ord("n"))
    assert app.camera.index == 1
    app.camera.is_file = True
    app.handle_key(ord("n"))
    assert app.camera.index == 1


def test_number_keys_pick_label_and_r_records(app):
    app.handle_key(ord("2"))
    assert app.recorder.label == "fist"
    app.handle_key(ord("r"))
    assert app.recorder.recording
    app.process(FRAME, 0)
    app.handle_key(ord("r"))
    assert not app.recorder.recording
    assert list((app.cfg.data_dir / "static").glob("fist*.csv"))


def test_v_switches_recorder_mode(app):
    app.handle_key(ord("v"))
    assert app.recorder.mode == "sequence"


def test_gesture_reaches_banner_hud_and_dispatcher(app):
    result = None
    for i in range(10):
        result = app.process(FRAME.copy(), i * 33)
    status = app.build_status(result, fps=30.0)
    assert status.event == "fist  (Right)"
    assert status.hands == 1
    assert status.fps == 30.0
    assert status.classifier == "rules"
    assert app.logged == ["fist -> log (disarmed)"]


def test_banner_expires(app):
    for i in range(10):
        app.process(FRAME.copy(), i * 33)
    app.pipeline.detector.world = None  # hand leaves; no new events
    late = app.process(FRAME.copy(), 10_000)
    assert app.build_status(late, fps=0.0).event is None


def test_render_draws_without_errors(app):
    for flag in ("show_world", "show_profile", "show_bbox", "show_indices"):
        setattr(app.renderer.flags, flag, True)
    frame = FRAME.copy()
    result = app.process(frame, 0)
    app.render(frame, result, fps=30.0, elapsed_s=1.0)
    assert frame.any()


def test_close_releases_devices_and_stops_recording(app):
    app.handle_key(ord("r"))
    app.close()
    assert app.camera.released
    assert app.pipeline.detector.closed
    assert not app.recorder.recording


def test_templates_command_reaches_the_recognition_cli(monkeypatch):
    from handtracker import main as cli
    from handtracker.recognition import cli as templates_cli

    calls = []
    monkeypatch.setattr(templates_cli, "main", lambda argv: calls.append(argv) or 0)
    with pytest.raises(SystemExit) as exc:
        cli.main(["templates", "list"])
    assert exc.value.code == 0
    assert calls == [["list"]]


def test_removed_lexicon_command_points_to_templates(capsys):
    from handtracker import main as cli

    with pytest.raises(SystemExit) as exc:
        cli.main(["lexicon", "build"])
    assert exc.value.code == 2
    assert "handtracker templates" in capsys.readouterr().err


@pytest.mark.parametrize("flags", [["--model", "x.task"], ["--classifier", "ml"]])
def test_model_options_are_gone(flags):
    with pytest.raises(SystemExit) as exc:
        parse_args(flags)
    assert exc.value.code == 2


def test_fps_meter_smooths():
    m = FpsMeter(alpha=0.5)
    assert m.tick(0.0) == 0.0
    assert m.tick(0.1) == pytest.approx(10.0)
    assert m.tick(0.15) == pytest.approx(15.0)  # 0.5 * 10 + 0.5 * 20


def test_camera_warnings():
    cam = FakeCamera()
    assert camera_warnings(cam) == []
    cam.low_light = True
    assert "Low light" in camera_warnings(cam)[0]
    cam.black_frames = 100
    assert "black image" in camera_warnings(cam)[0]


def test_rec_line_shows_label_and_state(tmp_path):
    rec = Recorder(tmp_path, ["none", "fist"], ["none"])
    rec.select(1)
    assert rec_line(rec) == "static label [1] fist  (0-1, R to record)"
    rec.toggle_recording()
    assert rec_line(rec).startswith("REC static: [1] fist")


def test_parse_args_maps_flags_to_config(tmp_path):
    cfg = parse_args(
        [
            "--camera",
            "2",
            "--no-mirror",
            "--max-hands",
            "1",
            "--classifier",
            "rules",
            "--commands",
            "--gestures",
            str(tmp_path / "g.yaml"),
        ]
    )
    assert (cfg.camera_index, cfg.mirror, cfg.max_hands, cfg.classifier) == (2, False, 1, "rules")
    assert cfg.commands_armed
    assert cfg.commands_path == tmp_path / "g.yaml"
