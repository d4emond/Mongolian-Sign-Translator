import http.client
import json
import threading
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import hand_obj, make_hand
from handtracker import features
from handtracker.config import Config
from handtracker.layout import hand_layout, upright_points
from handtracker.pipeline import FrameResult
from handtracker.renderer import Renderer
from handtracker.signs import SHAPE, Templates, save_sample
from handtracker.studio import app as studio_app
from handtracker.studio.server import Hub, make_server
from test_mnsl import make_dictionary


def frame_result(ts=0, bends=None):
    world = make_hand(bends)
    image = np.empty_like(world)
    image[:, 0] = 0.5 + world[:, 0] * 2
    image[:, 1] = 0.6 + world[:, 1] * 2
    image[:, 2] = world[:, 2]
    hand = hand_obj(world, image=image, ts=ts)
    return FrameResult(ts, [hand], {hand.id: features.compute(hand, Config())})


# ---------------------------------------------------------------- finger layout


def test_hand_layout_is_upright_and_mirrors():
    r = frame_result(bends={"index": (70, 100, 60)})
    hand = r.hands[0]
    layout = hand_layout(hand, r.feats[hand.id], 16 / 9, mirror=False)
    points = np.asarray(layout["points"])
    assert points.shape == (21, 2)
    assert points.min() >= 0
    assert points.max() <= 1
    assert points[0, 1] > points[9, 1]  # wrist below the middle knuckle
    fingers = {f["name"]: f for f in layout["fingers"]}
    assert fingers["index"]["state"] == "curled"
    assert fingers["index"]["state_mn"] == "атгасан"
    assert fingers["middle"]["bend"] < 0.1 < fingers["index"]["bend"]
    assert layout["handedness_mn"] == "Баруун гар"
    mirrored = upright_points(hand, 16 / 9, mirror=True)
    # Thumb and pinky swap sides when mirrored.
    assert np.sign(points[4, 0] - points[20, 0]) == -np.sign(mirrored[4, 0] - mirrored[20, 0])


# ---------------------------------------------------------------- server


@pytest.fixture
def server():
    hub = Hub("secret-token")
    srv = make_server(hub, port=0)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield hub, srv.server_address[1]
    hub.close()
    srv.shutdown()
    srv.server_close()


def request(port, path, method="GET", body=None, headers=None, host=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    head = {"Host": host or f"127.0.0.1:{port}", **(headers or {})}
    conn.request(method, path, body=body, headers=head)
    response = conn.getresponse()
    data = response.read()
    conn.close()
    return response.status, data


def test_server_requires_host_and_token(server):
    hub, port = server
    status, page = request(port, "/")
    assert status == 200
    assert b'content="secret-token"' in page
    assert request(port, "/static/app.js")[0] == 200
    assert request(port, "/static/../server.py")[0] == 403  # no token, not a static file
    assert request(port, "/", host="attacker.example:80")[0] == 403
    assert request(port, "/api/state")[0] == 403
    assert request(port, "/api/state?token=wrong")[0] == 403
    hub.publish(None, {"sign": "нэг"})
    status, data = request(port, "/api/state?token=secret-token")
    assert status == 200
    assert json.loads(data) == {"sign": "нэг"}
    assert request(port, "/nope?token=secret-token")[0] == 404


def test_server_dictionary_endpoints(server):
    hub, port = server
    assert request(port, "/api/translate?token=secret-token&text=x")[0] == 503
    assert request(port, "/api/search?token=secret-token&q=x")[0] == 503
    hub.dictionary = make_dictionary()
    status, data = request(port, "/api/translate?token=secret-token&text=%D0%B1%D0%B8")  # "би"
    assert status == 200
    assert json.loads(data)["segments"][0]["kind"] == "word"
    status, data = request(port, "/api/search?token=secret-token&q=%D1%85%D0%BE%D0%BE")  # "хоо"
    assert next(i["label"] for i in json.loads(data)["items"]) == "хоол"


def test_server_actions(server):
    hub, port = server
    token = {"X-Studio-Token": "secret-token"}
    as_json = {**token, "Content-Type": "application/json"}
    assert (
        request(port, "/api/action", "POST", b'{"action":"clear"}', {"Content-Type": "application/json"})[0]
        == 403
    )
    assert request(port, "/api/action", "POST", b"action=clear", token)[0] == 415
    assert request(port, "/api/action", "POST", b"{bad", as_json)[0] == 400
    assert request(port, "/api/action", "POST", b'{"action":"rm -rf"}', as_json)[0] == 400
    assert request(port, "/api/other", "POST", b"{}", as_json)[0] == 404
    body = json.dumps({"action": "record", "label": "нэг", "nested": {"x": 1}}).encode()
    assert request(port, "/api/action", "POST", body, as_json)[0] == 202
    assert hub.actions.get_nowait() == {"action": "record", "label": "нэг"}


def test_server_streams(server):
    hub, port = server
    hub.publish(b"\xff\xd8jpeg\xff\xd9", {"n": 1})
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.request("GET", "/stream.mjpg?token=secret-token", headers={"Host": f"127.0.0.1:{port}"})
    response = conn.getresponse()
    assert response.getheader("Content-Type").startswith("multipart/x-mixed-replace")
    chunk = response.read1(200)
    assert b"image/jpeg" in chunk
    assert b"jpeg" in chunk
    conn.close()

    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.request("GET", "/events?token=secret-token", headers={"Host": f"127.0.0.1:{port}"})
    response = conn.getresponse()
    assert response.getheader("Content-Type").startswith("text/event-stream")
    assert response.read1(200).startswith(b'data: {"n": 1}')
    conn.close()


def test_hub_waits_and_closes():
    hub = Hub("t")
    assert hub.next_frame(0, timeout=0.01) == (0, None)
    hub.publish(b"a", {"x": 1})
    assert hub.next_frame(0) == (1, b"a")
    assert hub.next_state(0) == (1, {"x": 1})
    hub.close()
    assert hub.next_state(1, timeout=5) == (1, {"x": 1})  # returns at once after close


# ---------------------------------------------------------------- session


def paths(tmp_path):
    return studio_app.Paths(
        tmp_path / "data",
        tmp_path / "model.npz",
        tmp_path / "vocab.txt",
        tmp_path / "d.json",
        tmp_path / "lexicon.npz",
        tmp_path / "personal",
    )


def run_now(task):
    task()


def test_session_actions(tmp_path):
    hub = Hub("t")
    session = studio_app.Session(paths(tmp_path))
    assert session.model is None
    assert session.label == "нэг"
    session.transcript.words[:] = ["нэг", "хоёр"]
    session.apply({"action": "undo"}, hub, run_now)
    assert session.transcript.words == ["нэг"]
    session.apply({"action": "clear"}, hub, run_now)
    assert session.transcript.words == []
    assert session.epoch == 1
    session.apply({"action": "mirror"}, hub, run_now)
    assert session.mirror is False

    session.apply({"action": "add_word", "word": "  сайн   байна уу "}, hub, run_now)
    assert session.label == "сайн байна уу"
    assert "сайн байна уу" in session.vocabulary
    assert (tmp_path / "vocab.txt").read_text(encoding="utf-8").strip() == "сайн байна уу"
    session.apply({"action": "add_word", "word": "../etc"}, hub, run_now)
    assert "letters" in session.record_message

    session.apply({"action": "select", "session": "bad name!"}, hub, run_now)
    assert session.session_id == "day1"
    assert "латин" in session.record_message
    session.apply({"action": "record", "session": "day2", "label": "background"}, hub, run_now)
    assert session.session_id == "day2"
    assert session.label == "background"
    assert "Бэлэн биш" in session.record_message

    session.sample = np.zeros(SHAPE)
    session.apply({"action": "record"}, hub, run_now)
    assert session.counts == {"day2": {"background": 1}}
    assert "1 дахь" in session.record_message


def test_session_trains_and_reloads(tmp_path):
    hub = Hub("t")
    p = paths(tmp_path)
    for i, label in enumerate(["нэг", "background"]):
        save_sample(p.data, "day1", label, np.full(SHAPE, float(i)))
    session = studio_app.Session(p)
    session.apply({"action": "train", "holdout": None}, hub, run_now)
    assert "No held-out session" in session.train_message
    session.apply(hub.actions.get_nowait(), hub, run_now)
    assert isinstance(session.model, Templates)
    assert not session.training
    assert session.model.vocabulary == ["нэг"]

    session.apply({"action": "train", "holdout": "missing"}, hub, run_now)
    assert "held-out" in session.train_message
    session.apply(hub.actions.get_nowait(), hub, run_now)
    assert not session.training

    p.model.write_bytes(b"not a model")
    session.reload_model()
    assert session.model is None
    assert session.train_message


def test_session_step_and_state(tmp_path):
    hub = Hub("t")
    session = studio_app.Session(paths(tmp_path))
    for ts in range(0, 700, 33):
        session.step(ts, frame_result(ts), 16 / 9)
    assert session.sample is not None
    assert session.fps == pytest.approx(30.3, abs=0.5)
    state = session.state(frame_result(700), 16 / 9, hub)
    json.dumps(state)  # the page receives it as JSON
    assert state["ready"]
    assert len(state["hands"]) == 1
    assert state["model"] == {"loaded": False, "labels": []}
    assert state["dictionary"]["ready"] is False
    hub.dictionary = make_dictionary()
    assert session.state(frame_result(733), 16 / 9, hub)["dictionary"]["entries"] == len(hub.dictionary)


def test_session_dictionary_update(tmp_path, monkeypatch):
    hub = Hub("t")
    session = studio_app.Session(paths(tmp_path))
    entries = [vars(e) for e in make_dictionary().entries]
    monkeypatch.setattr(
        studio_app.mnsl,
        "fetch_index",
        lambda progress: {"version": 1, "fetched": "now", "entries": entries},
    )
    session.apply({"action": "dictionary_update"}, hub, run_now)
    assert hub.dictionary is not None
    assert not session.dictionary_busy
    assert (tmp_path / "d.json").exists()

    def offline(progress):
        raise OSError("no network")

    monkeypatch.setattr(studio_app.mnsl, "fetch_index", offline)
    session.apply({"action": "dictionary_update"}, hub, run_now)
    assert "no network" in session.dictionary_message


def test_render_downscales_and_draws():
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    out = studio_app.render(frame, frame_result(), True, Renderer(Config()))
    assert out.shape == (540, 960, 3)
    assert out.any()
    assert not frame.any()


def test_studio_cli_runs_without_camera(tmp_path, monkeypatch, capsys):
    video = tmp_path / "clip.mp4"
    video.touch()
    frames = iter((np.zeros((360, 640, 3), dtype=np.uint8), ts) for ts in range(0, 300, 33))
    opened = []

    def camera(index, width, height, mirror, path):
        assert path == str(video)
        assert not mirror
        return nullcontext(SimpleNamespace(read=lambda: next(frames, None)))

    def pipeline(cfg, *, mirrored, controller):
        assert cfg.model_path == tmp_path / "hand.task"
        return SimpleNamespace(process=lambda _f, ts: frame_result(ts), close=lambda: None)

    monkeypatch.setattr(studio_app, "open_camera", camera)
    monkeypatch.setattr(studio_app, "Pipeline", pipeline)
    monkeypatch.setattr(studio_app.webbrowser, "open", opened.append)
    monkeypatch.setattr(studio_app.time, "sleep", lambda _s: None)
    args = ["--video", str(video), "--port", "0", "--offline", "--data", str(tmp_path / "data")]
    args += ["--dictionary", str(tmp_path / "none.json"), "--model", str(tmp_path / "hand.task")]
    args += ["--lexicon", str(tmp_path / "none.npz"), "--face-model", str(tmp_path / "none.tflite")]
    assert studio_app.main(args) == 0
    out = capsys.readouterr().out
    assert "Studio: http://127.0.0.1:" in out
    assert "10 frames" in out
    assert opened
    assert opened[0].startswith("http://127.0.0.1:")

    with pytest.raises(SystemExit):
        studio_app.main(["--video", str(tmp_path / "missing.mp4")])


# ---------------------------------------------------------------- dictionary recognizer in the studio


def test_session_dictionary_guesses(tmp_path):
    from test_lexicon import FACE, hand_at, make_lexicon
    from test_lexicon import result as lex_result

    hub = Hub("t")
    p = paths(tmp_path)
    make_lexicon().save(p.lexicon)
    session = studio_app.Session(p)
    assert session.lexicon is not None
    assert session.state(frame_result(), 16 / 9, hub)["lexicon"]["signs"] == 3

    def perform(start, ys):
        for i, y in enumerate(ys):
            session.step(start + 33 * i, lex_result(hand_at(0.4, y)), 4 / 3, FACE)
        session.step(start + 33 * len(ys) + 400, lex_result(), 4 / 3, None)

    perform(0, np.linspace(0.5, 0.35, 12))
    state = session.state(frame_result(), 16 / 9, hub)["lexicon"]
    assert state["segment"] == 1
    assert len(state["candidates"]) == 3
    if state["added"]:
        assert session.transcript.words == [session.candidates[0].label]

    # Picking another guess replaces the added word and saves a personal example.
    session.apply({"action": "pick", "segment": 1, "index": 1}, hub, run_now)
    assert session.transcript.words == [session.candidates[1].label]
    assert session.lexicon.personal_count == 1
    assert list((tmp_path / "personal").glob("*/*.npy"))
    session.apply({"action": "pick", "segment": 1, "index": 0}, hub, run_now)
    assert session.lexicon.personal_count == 1  # one example per performance
    session.apply({"action": "pick", "segment": 99, "index": 0}, hub, run_now)  # stale: ignored

    session.apply({"action": "auto_add", "value": False}, hub, run_now)
    words = list(session.transcript.words)
    perform(5000, np.linspace(0.5, 0.35, 12))
    assert session.segment_id == 2
    assert session.transcript.words == words
    assert session.state(frame_result(), 16 / 9, hub)["lexicon"]["auto"] is False


def test_session_auto_adds_clear_winner(tmp_path, monkeypatch):
    from test_lexicon import FACE, hand_at, make_lexicon
    from test_lexicon import result as lex_result

    p = paths(tmp_path)
    make_lexicon().save(p.lexicon)
    session = studio_app.Session(p)
    clear_winner = [
        studio_app.lex.Candidate(1, "up", "1. up", "v", "p", "word", 0.1, 0.9, False),
        studio_app.lex.Candidate(2, "side", "2. side", "v", "p", "word", 0.9, 0.4, False),
    ]
    monkeypatch.setattr(session.lexicon, "match", lambda _segment, allowed=None: clear_winner)
    for i in range(10):
        session.step(33 * i, lex_result(hand_at(0.4, 0.45)), 4 / 3, FACE)
    session.step(800, lex_result(), 4 / 3, None)
    assert session.transcript.words == ["up"]
    assert session.added_at == 0


def test_session_reloads_rebuilt_lexicon(tmp_path):
    import os

    from test_lexicon import make_lexicon

    p = paths(tmp_path)
    session = studio_app.Session(p)
    assert session.lexicon is None
    assert not session.lexicon_changed()
    make_lexicon().save(p.lexicon)
    os.utime(p.lexicon, (1, 1))
    assert session.lexicon_changed()
    session.reload_lexicon()
    assert session.lexicon is not None
    p.lexicon.write_bytes(b"broken")
    session.reload_lexicon()
    assert session.lexicon is None
    assert session.lexicon_message


def test_session_left_handed_mirrors_before_matching(tmp_path, monkeypatch):
    from test_lexicon import FACE, hand_at, make_lexicon
    from test_lexicon import result as lex_result

    p = paths(tmp_path)
    make_lexicon().save(p.lexicon)
    session = studio_app.Session(p)
    seen = []
    monkeypatch.setattr(session.lexicon, "match", lambda segment, allowed=None: seen.append(segment) or [])
    session.apply({"action": "left_handed", "value": True}, Hub("t"), run_now)
    for i in range(10):
        session.step(33 * i, lex_result(hand_at(0.4, 0.45, "Left")), 4 / 3, FACE)
    session.step(800, lex_result(), 4 / 3, None)
    assert seen[0][0, 0] == 0  # the left hand now sits in the other slot
    assert seen[0][0, studio_app.lex.SLOT_WIDTH] == 1


def test_session_framing_scope_and_practice(tmp_path):
    from test_lexicon import FACE, hand_at, lexicon_with_raw
    from test_lexicon import result as lex_result

    hub = Hub("t")
    p = paths(tmp_path)
    lexicon_with_raw().save(p.lexicon)
    session = studio_app.Session(p)

    # A tight webcam: the face fills the frame, so little below it is visible.
    close = studio_app.DetectedFace(np.array([0.5, 0.45]), 0.3, np.zeros((6, 2)), 0.9)
    for i in range(60):
        session.step(33 * i, lex_result(), 16 / 9, close)
    state = session.state(frame_result(), 16 / 9, hub)["lexicon"]
    assert state["framing"] == pytest.approx((1 - 0.45) / (0.3 * 16 / 9), abs=0.05)
    assert state["framing"] < state["framing_good"]
    assert session.lexicon.framing == pytest.approx(1.0)

    session.apply({"action": "scope", "value": "numbers"}, hub, run_now)
    assert session.allowed.tolist() == []
    session.apply({"action": "scope", "value": "nonsense"}, hub, run_now)
    assert session.scope == "numbers"
    session.apply({"action": "scope", "value": "words"}, hub, run_now)
    assert sorted(session.allowed.tolist()) == [1, 2, 3]
    hub.dictionary = None
    session.apply({"action": "scope", "value": "topic:Food"}, hub, run_now)
    assert session.allowed is None

    session.apply({"action": "scope", "value": "words"}, hub, run_now)
    session.apply({"action": "practice_start"}, hub, run_now)
    practice = session.state(frame_result(), 16 / 9, hub)["lexicon"]["practice"]
    assert practice["active"]
    total = practice["total"]
    first = practice["label"]
    session.apply({"action": "practice_next"}, hub, run_now)
    session.apply({"action": "practice_prev"}, hub, run_now)
    assert session._practice_state()["label"] == first

    def perform(start):
        for i in range(10):
            session.step(start + 33 * i, lex_result(hand_at(0.4, 0.45)), 4 / 3, FACE)
        session.step(start + 800, lex_result(), 4 / 3, None)

    for n in range(total):
        perform(10_000 + n * 2000)
    assert session.lexicon.personal_count == total
    assert not session._practice_state()["active"]
    assert "Дасгал дууслаа" in session.practice_message
    assert session.candidates == []  # practice saves examples instead of guessing

    session.apply({"action": "scope", "value": "mine"}, hub, run_now)
    assert len(session.allowed) == total
    session.apply({"action": "practice_start"}, hub, run_now)
    session.apply({"action": "practice_stop"}, hub, run_now)
    assert not session._practice_state()["active"]
    session.apply({"action": "scope", "value": "letters"}, hub, run_now)
    session.apply({"action": "practice_start"}, hub, run_now)
    assert "алга" in session.practice_message


def test_topic_scope_and_topics_endpoint(tmp_path, server):
    from test_lexicon import make_lexicon

    hub, port = server
    assert request(port, "/api/topics?token=secret-token")[0] == 503
    hub.dictionary = make_dictionary()
    status, data = request(port, "/api/topics?token=secret-token")
    assert status == 200
    topics = json.loads(data)["topics"]
    assert topics[0]["count"] == 1
    assert topics[0]["name"].startswith("1.1.")

    p = paths(tmp_path)
    make_lexicon().save(p.lexicon)
    session = studio_app.Session(p)
    session.set_scope(f"topic:{topics[0]['name']}", hub.dictionary)
    assert session.allowed.tolist() == [1]


def test_pose_endpoint_serves_trimmed_skeleton(server, tmp_path):
    from handtracker import lexicon as lex
    from handtracker.studio.server import sign_pose
    from test_lexicon import track_of

    hub, port = server
    hub.tracks = tmp_path
    track = np.concatenate(
        [track_of([], extra_empty=8), track_of(np.linspace(0.6, 0.4, 10)), track_of([], extra_empty=5)]
    )
    track[:, lex.RAW_BODY] = 1  # a body was found in every frame
    np.savez(tmp_path / "7.npz", version=lex.TRACK_VERSION, track=track, aspect=4 / 3, fps=30.0)
    pose = sign_pose(tmp_path, 7)
    assert len(pose["frames"]) == 10 + 3  # three lead-in frames, ends on the last frame with a hand
    first = pose["frames"][-1]
    assert first["face"] is not None
    assert len(first["hands"][0]) == 21
    assert first["hands"][1] is None
    assert len(first["body"]) == 33
    np.savez(
        tmp_path / "8.npz", version=lex.TRACK_VERSION, track=track_of([], extra_empty=4), aspect=1.0, fps=30.0
    )
    assert sign_pose(tmp_path, 8) is None  # no hands at all

    status, data = request(port, "/api/pose?token=secret-token&id=7")
    assert status == 200
    assert json.loads(data)["fps"] == 30.0
    assert request(port, "/api/pose?token=secret-token&id=99")[0] == 404
    assert request(port, "/api/pose?token=secret-token&id=../7")[0] == 400
