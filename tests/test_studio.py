"""The studio without a camera: scripted hands go through the real segmenter, matcher and store."""

import http.client
import json
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import CURL, THUMB_CURL, hand_obj, make_hand
from handtracker import features
from handtracker.camera import CameraError
from handtracker.config import Config
from handtracker.hand import mirror_hand
from handtracker.pipeline import FrameResult
from handtracker.recognition.features import SLOT_WIDTH
from handtracker.recognition.templates import BACKGROUND, LABELS
from handtracker.renderer import Renderer
from handtracker.settings import StudioSettings
from handtracker.studio import app as studio_app
from handtracker.studio.server import Hub, content_policy, make_server, parse_range
from handtracker.vision.types import DetectedHead, HandGeometry
from test_mnsl import make_dictionary

HEAD = DetectedHead(np.array([0.5, 0.25]), 0.12)
ASPECT = 16 / 9
FIST = {"thumb": THUMB_CURL, "index": CURL, "middle": CURL, "ring": CURL, "pinky": CURL}
STEP = 33


def hand_at(x, y, side="Right", bends=None, ts=0, hid=1):
    world = make_hand(bends)
    image = np.column_stack([x + world[:, 0], y + world[:, 1], world[:, 2]])
    return hand_obj(world, hid=hid, handedness=side, image=image, ts=ts)


def frame_result(*hands, ts=0):
    feats = {h.id: features.compute(h, Config()) for h in hands}
    return FrameResult(ts, list(hands), feats, head=HEAD)


def movement(kind, side="Right", n=16):
    """Scripted signs that differ in path or hand shape."""
    for i in range(n):
        t = i / (n - 1)
        x, y, bends = {
            "up": (0.4, 0.75 - 0.35 * t, None),
            "side": (0.25 + 0.45 * t, 0.55, None),
            "fist": (0.4, 0.5, FIST),
        }[kind]
        yield hand_at(x, y, side, bends)


class Clock:
    def __init__(self):
        self.ts = 0


def perform(session, clock, kind, side="Right", n=16):
    """Sign once, then lower the hands long enough to end the movement."""
    for hand in movement(kind, side, n):
        clock.ts += STEP
        session.step(clock.ts, frame_result(hand, ts=clock.ts), ASPECT)
    assert session.segmenter.capturing
    clock.ts += 500
    session.step(clock.ts, frame_result(ts=clock.ts), ASPECT)


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def session(tmp_path):
    s = studio_app.Session(studio_app.Paths.under(tmp_path), Hub("t"), start=lambda task: task())
    s.hub.dictionary = make_dictionary()
    yield s
    studio_app.mnsl.set_offline(False)


def state(session):
    out = session.state(frame_result(), ASPECT)
    json.dumps(out)  # the page receives it as JSON
    return out


def record(session, clock, label, kind, **kwargs):
    session.apply({"action": "record", "label": label, "session": session.session_id})
    assert session.armed
    perform(session, clock, kind, **kwargs)
    assert not session.armed


@pytest.fixture
def taught(session, clock):
    """Three signs with one example each."""
    record(session, clock, "нэг", "up")
    record(session, clock, "хоёр", "side")
    record(session, clock, "тав", "fist")
    return session


# ---------------------------------------------------------------- recognition


def test_recording_then_recognizing(taught, clock, tmp_path):
    assert len(list((tmp_path / "templates").glob("day1/*/*.json"))) == 3
    assert "Хадгалсан" in taught.record_message
    for kind, label in (("side", "хоёр"), ("up", "нэг"), ("fist", "тав")):
        perform(taught, clock, kind, n=22)  # slower than recorded
        assert taught.accepted == label
        assert taught.transcript.words[-1] == label
    s = state(taught)["recognition"]
    assert s["segment"] == 6
    assert s["matches"][0]["label"] == "тав"
    assert s["matches"][0]["accepted"]
    assert (s["templates"], s["labels"]) == (3, 3)
    assert s["added"]
    assert taught.transcript.words == ["хоёр", "нэг", "тав"]


def test_unknown_movement_is_rejected(session, clock):
    perform(session, clock, "up")
    assert "жишээ алга" in session.message  # nothing to compare with yet
    record(session, clock, "нэг", "up")
    perform(session, clock, "fist")
    assert session.accepted is None
    assert session.transcript.words == []
    assert session.matches[0].label == "нэг"  # still shown, but not accepted
    assert "олдсонгүй" in session.message


def test_auto_add_can_be_turned_off(taught, clock):
    taught.apply({"action": "auto_add", "value": False})
    perform(taught, clock, "up")
    assert taught.accepted == "нэг"
    assert taught.transcript.words == []
    assert state(taught)["recognition"]["auto"] is False


def test_pick_and_correct_fix_text_and_teach(taught, clock):
    perform(taught, clock, "up")
    segment = taught.segment_id
    other = next(i for i, m in enumerate(taught.matches) if m.label == "хоёр")
    taught.apply({"action": "pick", "segment": segment, "index": other})
    assert taught.transcript.words == ["хоёр"]  # replaced, not added twice
    assert taught.store.counts()["day1"] == {"нэг": 1, "хоёр": 2, "тав": 1}

    # Correcting again moves the example instead of leaving a wrong one behind.
    taught.apply({"action": "correct", "segment": segment, "label": "  хоол ", "entry": 5})
    assert taught.transcript.words == ["хоол"]
    assert taught.store.counts()["day1"] == {"нэг": 1, "хоёр": 1, "тав": 1, "хоол": 1}
    saved = next(t for t in taught.store.templates if t.label == "хоол")
    assert (saved.entry_id, saved.source) == (5, "correction")

    before = len(taught.store)
    for stale in ({"segment": 99, "index": 0}, {"segment": segment, "index": 50}, {"segment": segment}):
        taught.apply({"action": "pick", **stale})
    taught.apply({"action": "correct", "segment": 99, "label": "би"})
    taught.apply({"action": "correct", "segment": segment, "label": "../evil"})
    assert len(taught.store) == before
    assert taught.transcript.words == ["хоол"]


def test_correct_without_entry_finds_the_dictionary_entry(taught, clock):
    perform(taught, clock, "side")
    taught.apply({"action": "correct", "segment": taught.segment_id, "label": "би"})
    assert next(t for t in taught.store.templates if t.label == "би").entry_id == 2


def test_marking_a_movement_as_not_a_sign(taught, clock):
    perform(taught, clock, "up")
    assert taught.transcript.words == ["нэг"]
    taught.apply({"action": "correct", "segment": taught.segment_id, "label": BACKGROUND})
    assert taught.transcript.words == []
    perform(taught, clock, "up")
    assert taught.accepted is None  # as close to the background example as to the sign


def test_compare_lists_every_other_example(taught, clock):
    assert taught.compare()["rows"][0]["label"] != "тав"  # the last recording is not compared with itself
    perform(taught, clock, "up")
    result = taught.compare()
    assert result["segment"] == taught.segment_id
    assert result["rows"][0]["label"] == "нэг"
    assert len(result["rows"]) == 3
    distances = [r["distance"] for r in result["rows"]]
    assert distances == sorted(distances)


def test_compare_before_any_movement(session):
    assert session.compare() == {"segment": 0, "rows": []}


def test_left_handed_examples_match_right_handed_signing(session, clock):
    record(session, clock, "нэг", "up")
    session.apply({"action": "left_handed", "value": True})
    perform(session, clock, "up", side="Left")
    assert session.take.frames[0, 0] == 0  # moved into the right-hand slot
    assert session.take.frames[0, SLOT_WIDTH] > 0
    hands = session.take.rig[0]["hands"]
    assert hands[0] is None
    assert len(hands[1]) == 21


def test_transcript_actions(taught, clock):
    perform(taught, clock, "up")
    perform(taught, clock, "side")
    taught.apply({"action": "undo"})
    assert taught.transcript.words == ["нэг"]
    taught.apply({"action": "clear"})
    assert taught.transcript.words == []
    assert taught.epoch == 1
    taught.apply({"action": "undo"})  # nothing left: ignored


# ---------------------------------------------------------------- examples


def test_record_arms_cancels_and_checks_names(session, clock):
    session.apply({"action": "record", "label": "нэг", "session": "bad name!"})
    assert not session.armed
    assert "латин" in session.record_message
    session.apply({"action": "record", "label": "байхгүй үг"})
    assert not session.armed
    assert "санд алга" in session.record_message
    session.apply({"action": "record", "label": "хоол", "session": "day2"})  # a dictionary word
    assert session.armed
    assert "хоол" in session.vocabulary
    session.apply({"action": "record"})
    assert not session.armed
    perform(session, clock, "up")
    assert len(session.store) == 0


@pytest.mark.parametrize("before", [3, 10])
def test_movement_in_progress_is_not_recorded(session, clock, before):
    """Pressing record with the hands already up must save the next whole movement, not the rest."""
    hands = list(movement("up"))

    def show(some):
        for hand in some:
            clock.ts += STEP
            session.step(clock.ts, frame_result(hand, ts=clock.ts), ASPECT)

    show(hands[:before])
    session.apply({"action": "record", "label": "нэг"})
    if before > 3:
        show(hands[before:])  # otherwise the leftover is too short to be a movement at all
    clock.ts += 500
    session.step(clock.ts, frame_result(ts=clock.ts), ASPECT)
    assert session.armed
    assert not session.store.templates
    perform(session, clock, "side")
    assert not session.armed
    assert len(session.store.templates[0].frames) == 16


def test_recording_warns_about_a_similar_sign(taught, clock):
    record(taught, clock, "арван тав", "up")
    assert "Анхаар: «нэг»" in taught.record_message


def test_templates_list_play_and_delete(taught, tmp_path):
    rows = taught.list_templates()["templates"]
    assert [r["label"] for r in rows] == ["тав", "хоёр", "нэг"]  # newest first
    one = taught.show_template(rows[0]["id"])
    assert one["label"] == "тав"
    assert one["aspect"] == pytest.approx(ASPECT, abs=1e-3)
    assert len(one["frames"]) == 16
    assert len(one["frames"][0]["hands"][1]) == 21
    assert one["frames"][0]["head"] == [0.5, 0.25, 0.12]

    version = state(taught)["templates"]["version"]
    taught.apply({"action": "delete_template", "id": rows[0]["id"]})
    assert "устгалаа" in taught.record_message
    after = state(taught)
    assert after["templates"]["version"] != version
    assert after["templates"]["total"] == 2
    assert "тав" not in after["recorder"]["counts"]["day1"]
    assert taught.show_template(rows[0]["id"]) is None
    taught.apply({"action": "delete_template", "id": rows[0]["id"]})
    assert "олдсонгүй" in taught.record_message
    # Saved examples come back in the next run.
    again = studio_app.Session(studio_app.Paths.under(tmp_path), Hub("t"))
    assert len(again.store) == 2


def test_vocabulary(session, tmp_path):
    assert state(session)["recorder"]["vocabulary"] == list(LABELS)
    session.apply({"action": "add_word", "word": "  сайн   байна уу "})
    assert session.label == "сайн байна уу"
    assert (tmp_path / "templates" / "vocabulary.txt").read_text(encoding="utf-8").strip() == "сайн байна уу"
    session.apply({"action": "add_word", "word": "../etc"})
    assert "letters" in session.record_message
    session.apply({"action": "select", "label": BACKGROUND, "session": "day2"})
    assert (session.label, session.session_id) == (BACKGROUND, "day2")


# ---------------------------------------------------------------- scope and guided recording


def test_scope_limits_the_search(taught, clock):
    assert state(taught)["recognition"]["scope_size"] is None
    taught.apply({"action": "scope", "value": "words"})
    assert "хоол" in taught.scope_labels()
    perform(taught, clock, "up")
    assert taught.matches == []  # нэг, хоёр, тав are number signs
    assert "хүрээнд" in taught.message
    taught.apply({"action": "scope", "value": "numbers"})
    perform(taught, clock, "up")
    assert taught.accepted == "нэг"
    taught.apply({"action": "scope", "value": "nonsense"})
    assert taught.scope == "numbers"
    taught.apply({"action": "scope", "value": "mine"})
    assert taught.scope_labels() == {"нэг", "хоёр", "тав"}
    topic = taught.hub.dictionary.entries[0].topics[0]
    taught.apply({"action": "scope", "value": f"topic:{topic}"})
    assert taught.scope_labels() == {"сайн байна уу"}


def test_guided_recording_walks_through_the_scope(session, clock):
    session.apply({"action": "scope", "value": "letters"})
    session.apply({"action": "guided_start"})
    guided = state(session)["recorder"]["guided"]
    letters = [e for e in session.hub.dictionary.entries if e.kind == "letter"]
    assert (guided["active"], guided["index"], guided["total"]) == (True, 0, len(letters))
    assert guided["id"] == letters[0].id
    assert guided["video"] == letters[0].video
    assert guided["local"] is False
    session.apply({"action": "guided_next"})
    session.apply({"action": "guided_prev"})
    assert state(session)["recorder"]["guided"]["index"] == 0
    for _ in letters:
        perform(session, clock, "up")
    assert not session.guided
    assert "Дасгал дууслаа: 8" in session.guided_message
    assert len(session.store) == len(letters)
    assert {t.source for t in session.store.templates} == {"guided"}
    assert session.matches == []  # recording, not guessing
    assert session.transcript.words == []

    session.apply({"action": "scope", "value": "mine"})
    session.apply({"action": "guided_start"})
    assert len(session.guided) == len(letters)
    session.apply({"action": "guided_stop"})
    assert not state(session)["recorder"]["guided"]["active"]


def test_guided_recording_explains_what_it_cannot_do(session):
    session.apply({"action": "scope", "value": "topic:none"})
    session.apply({"action": "guided_start"})
    assert "алга" in session.guided_message
    session.hub.dictionary.entries[0].words[0] = "a/b"
    session.apply({"action": "scope", "value": "words"})
    session.apply({"action": "guided_start"})
    assert "1 дохиог алгаслаа: a/b" in session.guided_message  # skipped, and said so
    assert session.guided
    session.hub.dictionary = None
    session.apply({"action": "guided_start"})
    assert "Толь бичиг алга" in session.guided_message


# ---------------------------------------------------------------- settings


class FakeDetector:
    def __init__(self, works=True):
        self.works = works
        self.settings = StudioSettings().segmentation()
        self.calls = []

    def configure(self, settings):
        self.settings = settings

    def calibrate(self, frame, target="skin", box=None):
        self.calls.append((target, box))
        if self.works:
            self.settings.hsv_low = (5, 50, 60)
        return self.works

    def reset_background(self):
        self.calls.append("reset")


def test_settings_reach_the_engine_and_the_file(session, tmp_path):
    session.detector = FakeDetector()
    for key, value in (("threshold", 0.9), ("margin", 1.5), ("sensitivity", 0.8), ("show_mask", True)):
        session.apply({"action": "setting", "key": key, "value": value})
    assert (session.matcher.threshold, session.matcher.margin) == (0.9, 1.5)
    assert session.detector.settings.sensitivity == 0.8
    s = state(session)
    assert s["settings"]["show_mask"] is True
    assert s["recognition"]["threshold"] == 0.9
    assert StudioSettings.load(tmp_path / "settings.json").threshold == 0.9
    session.apply({"action": "setting", "key": "threshold", "value": "x"})
    assert "буруу" in session.settings_message
    session.apply({"action": "mirror"})
    assert state(session)["mirror"] is False
    session.apply({"action": "setting", "key": "mode", "value": "glove"})
    assert "Бээлий" in session.settings_message
    session.apply({"action": "setting", "key": "camera", "value": 2})
    assert session.camera_request == 2
    session.apply({"action": "reset_settings"})
    assert session.matcher.threshold == StudioSettings().threshold
    assert session.detector.settings.mode == "skin"


def test_calibration_keeps_the_measured_colours(session, tmp_path):
    session.apply({"action": "calibrate", "target": "skin"})
    assert "дүрс алга" in session.settings_message
    session.detector, session.frame = FakeDetector(), np.zeros((9, 16, 3), np.uint8)
    session.apply({"action": "calibrate", "target": "skin"})
    assert session.detector.calls == [("skin", studio_app.CALIBRATION_BOX)]
    assert StudioSettings.load(tmp_path / "settings.json").hsv_low == (5, 50, 60)
    session.apply({"action": "setting", "key": "sensitivity", "value": 0.6})
    assert session.detector.settings.hsv_low == (5, 50, 60)  # not lost by a later change
    session.detector.works = False
    session.apply({"action": "calibrate", "target": "glove_left"})
    assert "тогтсонгүй" in session.settings_message
    session.apply({"action": "calibrate", "target": "face"})
    assert "буруу" in session.settings_message
    session.apply({"action": "reset_background"})
    assert session.detector.calls[-1] == "reset"


# ---------------------------------------------------------------- cameras


class FakeCamera:
    def __init__(self, frames=None):
        self.frames = iter(frames) if frames is not None else None
        self.released = False
        self.ts = 0

    def read(self):
        if self.frames is not None:
            return next(self.frames, None)
        self.ts += STEP
        return np.zeros((90, 160, 3), np.uint8), self.ts

    def release(self):
        self.released = True


def test_failed_camera_switch_keeps_the_old_one(session, monkeypatch, tmp_path):
    good, silent, second = FakeCamera(), FakeCamera([]), FakeCamera()

    def opener(index, *_args):
        if index == 1:
            raise CameraError("busy")
        return {0: good, 2: silent, 3: second}[index]

    monkeypatch.setattr(studio_app, "open_camera", opener)
    monkeypatch.setattr(studio_app, "_opens", lambda index: index == 3)
    feed = studio_app.CameraFeed(Config())
    assert feed.open(0) == ""
    for broken in (1, 2):
        session.apply({"action": "setting", "key": "camera", "value": broken})
        studio_app.switch_camera(session, feed)
        assert feed.camera is good
        assert not good.released
        assert session.settings.camera == 0
        assert "Өмнөх камераар" in session.settings_message
    assert silent.released
    assert StudioSettings.load(tmp_path / "settings.json").camera == 0
    session.apply({"action": "setting", "key": "camera", "value": 3})
    studio_app.switch_camera(session, feed)
    assert feed.camera is second
    assert good.released
    assert session.settings_message == ""
    assert feed.listing() == {"cameras": [{"index": 3, "label": "Камер 3"}], "current": 3}


# ---------------------------------------------------------------- drawing


def outlined_hand():
    hand = hand_at(0.25, 0.6)
    box = np.array([[0.15, 0.3], [0.35, 0.3], [0.35, 0.7], [0.15, 0.7]])
    hand.geometry = HandGeometry(
        contour=box,
        area=0.08,
        palm_center=np.array([0.25, 0.55]),
        palm_radius=0.08,
        wrist=np.array([0.25, 0.7]),
        axis=np.array([0.0, -1.0]),
        fingertips=np.array([[0.2, 0.3]]),
        finger_names=["index"],
        extension=np.array([0, 1, 0, 0, 0.0]),
        valleys=np.zeros((0, 2)),
        solidity=0.9,
        elongation=1.5,
    )
    return hand


def test_render_mirrors_rig_and_outline_together():
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    result = frame_result(outlined_hand())
    renderer = Renderer(Config())
    renderer.flags.show_features = False
    for mirror, (drawn, empty) in ((False, (0, 1)), (True, (1, 0))):
        out = studio_app.render(frame, result, mirror, renderer)
        assert out.shape == (540, 960, 3)
        halves = out[:, :480], out[:, 480:]
        assert halves[drawn].any()
        assert not halves[empty].any()  # neither the rig nor the measured outline stays behind
    assert not frame.any()
    assert mirror_hand(result.hands[0]).geometry.contour[0, 0] == pytest.approx(0.85)


def test_render_shows_the_segmentation_mask():
    frame = np.full((180, 320, 3), 100, dtype=np.uint8)
    result = frame_result()
    result.mask = np.zeros((90, 160), np.uint8)
    result.mask[:, :40] = 255
    out = studio_app.render(frame, result, False, Renderer(Config()), show_mask=True)
    assert out[90, 10, 1] > 100 > out[90, 300, 1]
    assert studio_app.render(frame, result, True, Renderer(Config()), show_mask=True)[90, 310, 1] > 100


# ---------------------------------------------------------------- server


@pytest.fixture
def server():
    hub = Hub("secret-token")
    srv = make_server(hub, port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield hub, srv.server_address[1]
    hub.close()
    srv.shutdown()
    srv.server_close()


def fetch(port, path, method="GET", body=None, headers=None, host=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.request(method, path, body=body, headers={"Host": host or f"127.0.0.1:{port}", **(headers or {})})
    response = conn.getresponse()
    data = response.read()
    conn.close()
    return response, data


def request(port, path, *args, **kwargs):
    response, data = fetch(port, path, *args, **kwargs)
    return response.status, data


def test_server_requires_host_and_token(server):
    hub, port = server
    status, page = request(port, "/")
    assert status == 200
    assert b'content="secret-token"' in page
    assert request(port, "/static/app.js")[0] == 200
    assert request(port, "/static/../server.py")[0] == 403  # no token, not a static file
    assert request(port, "/", host="attacker.example:80")[0] == 403
    for path in ("/api/state", "/api/templates", "/api/compare", "/api/cameras", "/media/1.mp4"):
        assert request(port, path)[0] == 403
        assert request(port, f"{path}?token=wrong")[0] == 403
    hub.publish(None, {"sign": "нэг"})
    status, data = request(port, "/api/state?token=secret-token")
    assert status == 200
    assert json.loads(data) == {"sign": "нэг"}
    assert request(port, "/nope?token=secret-token")[0] == 404
    assert request(port, "/api/pose?token=secret-token&id=1")[0] == 404


def test_content_policy_allows_only_this_server_and_dictionary_videos(server):
    hub, port = server
    policy = fetch(port, "/")[0].getheader("Content-Security-Policy")
    assert "script-src 'self';" in policy
    assert "media-src 'self' https://mnsl.mn;" in policy
    assert policy.count("https://") == 1
    hub.offline = True
    assert "https://" not in fetch(port, "/")[0].getheader("Content-Security-Policy")
    assert "https://" not in content_policy(True)


def test_server_dictionary_endpoints(server, tmp_path):
    hub, port = server
    for path in ("translate", "search", "topics"):
        assert request(port, f"/api/{path}?token=secret-token")[0] == 503
    hub.dictionary = make_dictionary()
    hub.videos = tmp_path
    (tmp_path / "2.mp4").write_bytes(b"video")
    query = "%D0%B1%D0%B8%20%D1%85%D0%BE%D0%BE%D0%BB"  # "би хоол"
    segments = json.loads(request(port, f"/api/translate?token=secret-token&text={query}")[1])["segments"]
    assert [s["items"][0]["local"] for s in segments] == [True, False]
    items = json.loads(request(port, "/api/search?token=secret-token&q=%D1%85%D0%BE%D0%BE")[1])["items"]
    assert (items[0]["label"], items[0]["local"]) == ("хоол", False)
    (tmp_path / f"{items[0]['id']}.mp4").write_bytes(b"video")
    items = json.loads(request(port, "/api/search?token=secret-token&q=%D1%85%D0%BE%D0%BE")[1])["items"]
    assert items[0]["local"] is True
    topics = json.loads(request(port, "/api/topics?token=secret-token")[1])["topics"]
    assert topics[0]["count"] == 1
    assert topics[0]["name"].startswith("1.1.")


def test_server_template_endpoints(server, taught, clock):
    hub, port = server
    hub.templates, hub.template, hub.compare = taught.list_templates, taught.show_template, taught.compare
    hub.cameras = lambda: {"cameras": [{"index": 0, "label": "Камер 0"}], "current": 0}
    rows = json.loads(request(port, "/api/templates?token=secret-token")[1])["templates"]
    assert len(rows) == 3
    status, data = request(port, f"/api/template?token=secret-token&id={rows[0]['id']}")
    assert status == 200
    assert json.loads(data)["frames"]
    assert request(port, "/api/template?token=secret-token&id=../x")[0] == 404
    assert json.loads(request(port, "/api/compare?token=secret-token")[1])["segment"] == 3
    assert json.loads(request(port, "/api/cameras?token=secret-token")[1])["current"] == 0


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        (None, None),
        ("bytes=0-3", (0, 3)),
        ("bytes=4-", (4, 9)),
        ("bytes=-3", (7, 9)),
        ("bytes=5-999", (5, 9)),
        ("bytes=0-1,4-5", None),
        ("items=0-1", None),
        ("bytes=-", None),
    ],
)
def test_parse_range(header, expected):
    assert parse_range(header, 10) == expected


@pytest.mark.parametrize("header", ["bytes=10-", "bytes=7-3", "bytes=-0"])
def test_parse_range_outside_file(header):
    with pytest.raises(ValueError, match="range"):
        parse_range(header, 10)


def test_local_videos_with_ranges(server, tmp_path):
    hub, port = server
    hub.videos = tmp_path / "videos"
    hub.videos.mkdir()
    (hub.videos / "12.mp4").write_bytes(b"0123456789")
    (tmp_path / "secret.mp4").write_bytes(b"no")
    url = "/media/12.mp4?token=secret-token"
    response, data = fetch(port, url)
    assert (response.status, data) == (200, b"0123456789")
    assert response.getheader("Content-Type") == "video/mp4"
    response, data = fetch(port, url, headers={"Range": "bytes=2-5"})
    assert (response.status, data) == (206, b"2345")
    assert response.getheader("Content-Range") == "bytes 2-5/10"
    response, _ = fetch(port, url, headers={"Range": "bytes=50-"})
    assert (response.status, response.getheader("Content-Range")) == (416, "bytes */10")
    for bad in ("13.mp4", "../secret.mp4", "..%2Fsecret.mp4", "abc.mp4", "12.txt"):
        assert request(port, f"/media/{bad}?token=secret-token")[0] == 404


def test_server_actions(server):
    hub, port = server
    token = {"X-Studio-Token": "secret-token"}
    as_json = {**token, "Content-Type": "application/json"}
    plain = {"Content-Type": "application/json"}
    assert request(port, "/api/action", "POST", b'{"action":"clear"}', plain)[0] == 403
    assert request(port, "/api/action", "POST", b"action=clear", token)[0] == 415
    assert request(port, "/api/action", "POST", b"{bad", as_json)[0] == 400
    for unknown in (b'{"action":"rm -rf"}', b'{"action":"train"}'):
        assert request(port, "/api/action", "POST", unknown, as_json)[0] == 400
    assert request(port, "/api/other", "POST", b"{}", as_json)[0] == 404
    body = json.dumps({"action": "setting", "key": "threshold", "value": 0.35, "nested": {"x": 1}}).encode()
    assert request(port, "/api/action", "POST", body, as_json)[0] == 202
    assert hub.actions.get_nowait() == {"action": "setting", "key": "threshold", "value": 0.35}


def test_server_streams(server):
    hub, port = server
    hub.publish(b"\xff\xd8jpeg\xff\xd9", {"n": 1})
    for path, kind, expected in (
        ("/stream.mjpg", "multipart/x-mixed-replace", b"image/jpeg"),
        ("/events", "text/event-stream", b'data: {"n": 1}'),
    ):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", f"{path}?token=secret-token", headers={"Host": f"127.0.0.1:{port}"})
        response = conn.getresponse()
        assert response.getheader("Content-Type").startswith(kind)
        assert expected in response.read1(200)
        conn.close()


def test_hub_waits_and_closes():
    hub = Hub("t")
    assert hub.next_frame(0, timeout=0.01) == (0, None)
    hub.publish(b"a", {"x": 1})
    assert hub.next_frame(0) == (1, b"a")
    assert hub.next_state(0) == (1, {"x": 1})
    hub.close()
    assert hub.next_state(1, timeout=5) == (1, {"x": 1})  # returns at once after close


# ---------------------------------------------------------------- dictionary and running


def test_dictionary_update(session, monkeypatch, tmp_path):
    entries = [vars(e) for e in make_dictionary().entries]
    index = {"version": 1, "fetched": "now", "entries": entries}
    monkeypatch.setattr(studio_app.mnsl, "fetch_index", lambda progress: index)
    session.hub.dictionary = None
    assert state(session)["dictionary"]["ready"] is False
    session.apply({"action": "dictionary_update"})
    assert state(session)["dictionary"]["entries"] == len(entries)
    assert not session.dictionary_busy
    assert (tmp_path / "mnsl" / "index.json").exists()

    def broken(progress):
        raise OSError("no network")

    monkeypatch.setattr(studio_app.mnsl, "fetch_index", broken)
    session.apply({"action": "dictionary_update"})
    assert "no network" in session.dictionary_message


def test_state_reports_hands_and_speed(session):
    for ts in range(0, 700, STEP):
        session.step(ts, frame_result(hand_at(0.4, 0.5, ts=ts), ts=ts), ASPECT)
    assert session.fps == pytest.approx(30.3, abs=0.5)
    s = session.state(frame_result(hand_at(0.4, 0.5)), ASPECT)
    assert len(s["hands"]) == 1
    assert {"count", "tips", "coasting", "quality", "fingers"} <= set(s["hands"][0])
    assert s["head"] == "blob"
    assert s["recognition"]["capturing"]


def run_studio(monkeypatch, tmp_path, frames, *extra):
    """The real command line and camera loop on scripted hands."""
    video = tmp_path / "clip.mp4"
    video.touch()
    results = iter(frames)
    blank = np.zeros((90, 160, 3), dtype=np.uint8)
    camera = FakeCamera([(blank, i * STEP) for i in range(len(frames))])
    monkeypatch.setattr(studio_app, "open_camera", lambda *_args: camera)
    pipeline = SimpleNamespace(
        process=lambda _f, _ts: next(results), close=lambda: None, detector=FakeDetector()
    )
    monkeypatch.setattr(studio_app, "Pipeline", lambda *_args, **_kwargs: pipeline)
    monkeypatch.setattr(studio_app.time, "sleep", lambda _s: None)
    opened = []
    monkeypatch.setattr(studio_app.webbrowser, "open", opened.append)
    code = studio_app.main(["--video", str(video), "--port", "0", "--data", str(tmp_path), *extra])
    assert camera.released
    return code, opened


def test_command_line_runs_a_video(taught, monkeypatch, tmp_path, capsys):
    frames = [frame_result(hand) for hand in movement("side")]  # ends mid-sign: the end of the file ends it
    code, opened = run_studio(monkeypatch, tmp_path, frames, "--offline")
    out = capsys.readouterr().out
    assert code == 0
    assert "Studio: http://127.0.0.1:" in out
    assert "16 frames. Text: хоёр" in out
    assert opened[0].startswith("http://127.0.0.1:")
    with pytest.raises(SystemExit):
        studio_app.main(["--video", str(tmp_path / "missing.mp4")])
    for removed in ("--model", "--face-model", "--sign-model", "--lexicon", "--tracks"):
        with pytest.raises(SystemExit):
            studio_app.main([removed, "x"])


# ---------------------------------------------------------------- the optional letter network


class FakeReader:
    """Answers with scripted rankings instead of running a network."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.model = SimpleNamespace(threshold=0.6)
        self.segmenter = SimpleNamespace(capturing=False, reset=lambda: None)

    def update(self, _frame, _ts):
        return self.answers.pop(0)


def test_letter_network_answers_only_in_the_letters_scope(taught):
    taught.reader = FakeReader()
    assert not taught.reading
    taught.apply({"action": "scope", "value": "letters"})
    assert taught.reading
    assert state(taught)["recognition"]["ai"]
    taught.apply({"action": "record", "label": "нэг"})
    assert not taught.reading  # recording an example still uses the outline


def test_letter_network_fixes_text_but_never_saves_examples(taught):
    sure = [("А", 0.8), ("Б", 0.1), ("no_event", 0.1)]
    unsure = [("Б", 0.4), ("А", 0.3), ("no_event", 0.3)]
    nothing = [("no_event", 0.9), ("А", 0.1)]
    taught.reader, taught.scope = FakeReader(None, sure, unsure, nothing), "letters"
    examples = len(taught.store)
    for ts in (0, 33):
        taught.read_letter(ts, None)
    assert taught.transcript.words == ["а"]
    assert [m["label"] for m in state(taught)["recognition"]["matches"]] == ["а", "б"]
    taught.apply({"action": "pick", "segment": taught.segment_id, "index": 1})
    assert taught.transcript.words == ["б"]  # replaced, not added

    taught.read_letter(66, None)
    assert taught.accepted is None
    assert taught.transcript.words == ["б"]
    taught.apply({"action": "correct", "segment": taught.segment_id, "label": "ө"})
    assert taught.transcript.words == ["б", "ө"]

    taught.read_letter(99, None)
    assert taught.accepted is None
    assert taught.transcript.words == ["б", "ө"]
    assert len(taught.store) == examples


@pytest.mark.parametrize(("read", "other"), [("О", "ө"), ("Ц", "ү"), ("Ъ", "ь"), ("Ь", "ъ")])
def test_letters_that_differ_in_mongolian_are_asked_about(session, read, other):
    session.reader, session.scope = (
        FakeReader([(read, 0.9), ("А", 0.06), ("Ь" if read == "Ъ" else "Ъ", 0.04)]),
        "letters",
    )
    session.read_letter(0, None)
    assert session.transcript.words == []
    assert session.accepted is None
    assert [m.label for m in session.matches][:2] == [read.lower(), other]
    session.apply({"action": "pick", "segment": session.segment_id, "index": 1})
    assert session.transcript.words == [other]
