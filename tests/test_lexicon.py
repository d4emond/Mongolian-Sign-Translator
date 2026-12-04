from types import SimpleNamespace

import numpy as np
import pytest

from conftest import hand_obj, make_hand
from handtracker import features
from handtracker import lexicon as lex
from handtracker.config import Config
from handtracker.detector import DetectedFace, to_detected_face
from handtracker.pipeline import FrameResult

FACE = DetectedFace(np.array([0.5, 0.3]), 0.15, np.zeros((6, 2)), 0.9)


def hand_at(x, y, label="Left", hid=1, bends=None):
    world = make_hand(bends)
    image = np.empty_like(world)
    image[:, 0] = x + world[:, 0]
    image[:, 1] = y + world[:, 1]
    image[:, 2] = world[:, 2]
    return hand_obj(world, hid=hid, handedness=label, image=image)


def result(*hands):
    return FrameResult(0, list(hands), {h.id: features.compute(h, Config()) for h in hands})


# ---------------------------------------------------------------- features


def test_frame_vector_slots_and_rest():
    assert lex.frame_vector(result(hand_at(0.4, 0.5)), None, 4 / 3) is None
    assert lex.frame_vector(result(), FACE, 4 / 3) is None

    one = lex.frame_vector(result(hand_at(0.4, 0.5, "Left")), FACE, 4 / 3)
    assert one is not None
    assert one.shape == (lex.WIDTH,)
    assert one[0] == 1
    assert one[lex.SLOT_WIDTH] == 0
    # Wrist position is measured from the face in face widths: below the face is positive.
    assert one[2] > 0
    assert one[1] < 0

    right = lex.frame_vector(result(hand_at(0.6, 0.5, "Right")), FACE, 4 / 3)
    assert right[0] == 0
    assert right[lex.SLOT_WIDTH] == 1

    resting = hand_at(0.4, 0.3 + 0.15 * (lex.REST_BELOW + 0.5), "Left")
    assert lex.frame_vector(result(resting), FACE, 1.0) is None
    # A resting second hand is left out; the signing hand still counts.
    mixed = lex.frame_vector(result(resting, hand_at(0.6, 0.45, "Right", hid=2)), FACE, 1.0)
    assert mixed[0] == 0
    assert mixed[lex.SLOT_WIDTH] == 1

    # Two hands with the same label: the hand further left in the image takes slot 0.
    both = lex.frame_vector(result(hand_at(0.7, 0.5, "Left"), hand_at(0.3, 0.5, "Left", hid=2)), FACE, 1.0)
    assert both[0] == 1
    assert both[lex.SLOT_WIDTH] == 1
    assert both[1] < 0 < both[lex.SLOT_WIDTH + 1]


def test_face_memory_holds_briefly():
    memory = lex.FaceMemory(hold_ms=500)
    assert memory.update(0, None) is None
    assert memory.update(10, FACE) is FACE
    assert memory.update(400, None) is FACE
    assert memory.update(600, None) is None


def test_to_detected_face_picks_largest():
    def det(x, w, score=0.9):
        box = SimpleNamespace(origin_x=x, origin_y=100, width=w, height=w)
        kps = [SimpleNamespace(x=0.1 * i, y=0.2) for i in range(6)]
        return SimpleNamespace(bounding_box=box, keypoints=kps, categories=[SimpleNamespace(score=score)])

    face = to_detected_face(SimpleNamespace(detections=[det(0, 50), det(400, 120)]), 800, 600)
    assert face.width == pytest.approx(0.15)
    assert face.center == pytest.approx([0.575, 0.2667], abs=1e-3)
    assert face.keypoints.shape == (6, 2)
    assert to_detected_face(SimpleNamespace(detections=[]), 800, 600) is None


# ---------------------------------------------------------------- segmenting and matching


def test_resample():
    frames = np.arange(10, dtype=float)[:, None] * np.ones((1, 3))
    out = lex.resample(frames, 4)
    assert out.shape == (4, 3)
    assert out[[0, -1], 0].tolist() == [0, 9]
    assert lex.resample(frames[:1], 5).shape == (5, 3)


def test_segmenter():
    seg = lex.Segmenter(gap_ms=100, min_frames=3, max_ms=1000)
    v = np.ones(lex.WIDTH)
    assert seg.update(0, None) is None
    for ts in (0, 33, 66, 99):
        assert seg.update(ts, v) is None
    assert seg.capturing
    assert seg.update(150, None) is None  # brief gap
    out = seg.update(200, None)
    assert out.shape == (4, lex.WIDTH)
    assert not seg.capturing
    seg.update(300, v)
    assert seg.update(500, None) is None  # too short: dropped
    for ts in range(1000, 2100, 100):
        out = seg.update(ts, v)
    assert out is not None  # long signs are cut at max_ms


def sign(kind, n=30):
    t = np.linspace(0, 1, n)[:, None]
    base = np.zeros((n, lex.WIDTH))
    base[:, 0] = 1
    if kind == "up":
        base[:, 2] = 2 - 2 * t[:, 0]
    elif kind == "side":
        base[:, 1] = -1 + 2 * t[:, 0]
    elif kind == "fist":
        base[:, 5:20] = 1.5
        base[:, 2] = 1
    return base


def make_lexicon():
    kinds = ["up", "side", "fist"]
    return lex.Lexicon(
        np.stack([lex.resample(sign(k)) for k in kinds]),
        np.array([1, 2, 3]),
        np.array(kinds),
        np.array([f"{i}. {k}" for i, k in enumerate(kinds, 1)]),
        np.array([f"https://mnsl.mn/v/{k}.mp4" for k in kinds]),
        np.array([f"https://mnsl.mn/ug/{k}/" for k in kinds]),
        np.array(["word"] * 3),
        np.zeros(3, dtype=bool),
    )


def test_dtw_tolerates_tempo():
    templates = np.stack([lex.resample(sign(k)) for k in ("up", "side")])
    fast = lex.resample(sign("up", 12))
    costs = lex.dtw_costs(fast, templates)
    assert costs[0] == pytest.approx(0, abs=1e-9)
    assert costs[1] > 0.2
    # A sign performed with a slow start still matches best.
    slow_start = np.concatenate([sign("up", 30)[:1].repeat(8, 0), sign("up", 30)])
    assert np.argmin(lex.dtw_costs(lex.resample(slow_start), templates)) == 0


def test_lexicon_match_personal_and_roundtrip(tmp_path):
    lexicon = make_lexicon()
    guesses = lexicon.match(sign("side", 18))
    assert [g.label for g in guesses] == ["side", "up", "fist"]
    assert guesses[0].score == pytest.approx(1.0)
    assert guesses[0].to_json()["video"].endswith("side.mp4")
    assert lexicon.signs == 3

    # Your own example for "fist" that looks like "up" now wins for that movement.
    path, template = lex.save_personal(tmp_path / "mine", 3, sign("up") + 0.01)
    assert path.parent.name == "3"
    lexicon.add(template.astype(float), lexicon.row_of(3))
    guesses = lexicon.match(sign("up") + 0.01)
    assert guesses[0].label == "fist"
    assert guesses[0].personal
    assert len({g.id for g in guesses}) == len(guesses)  # one guess per sign
    assert lexicon.personal_count == 1
    assert lexicon.row_of(99) is None

    out = lexicon.save(tmp_path / "lex.npz")
    loaded = lex.Lexicon.load(out, tmp_path / "mine")
    assert (len(loaded), loaded.signs, loaded.personal_count) == (4, 3, 1)
    assert lex.Lexicon.load(out, None).personal_count == 0
    np.savez(out, version=0, templates=np.zeros((1, lex.STEPS, lex.WIDTH)))
    with pytest.raises(ValueError, match="Outdated"):
        lex.Lexicon.load(out)


# ---------------------------------------------------------------- build and checks


def test_build_inline(tmp_path, monkeypatch):
    from handtracker import mnsl
    from test_mnsl import make_dictionary

    index = {"version": 1, "fetched": "now", "entries": [vars(e) for e in make_dictionary().entries]}
    dictionary = mnsl.save_index(index, tmp_path / "index.json")
    models = tmp_path / "models"
    models.mkdir()
    for name in ("hand.task", "face.tflite", "pose.task"):
        (models / name).write_bytes(b"x")
    downloads = []

    def fake_download(entry, folder):
        downloads.append(entry["id"])
        if entry["title"] == "987. би":
            raise OSError("offline")
        path = folder / f"{entry['id']}.mp4"
        path.write_bytes(b"video")
        return path

    def fake_job(args):
        video, out, *_models = args
        ys = [] if "20" in video.split("/")[-1] else np.linspace(0.6, 0.4, 12)
        track = track_of(ys, extra_empty=3)
        np.savez(out, version=lex.TRACK_VERSION, track=track, aspect=4 / 3, fps=30.0)
        return out, len(track)

    monkeypatch.setattr(lex, "download", fake_download)
    monkeypatch.setattr(lex, "_extract_job", fake_job)
    messages = []
    kwargs = {
        "dictionary": dictionary,
        "output": tmp_path / "lex.npz",
        "videos": tmp_path / "videos",
        "tracks": tmp_path / "tracks",
        "hand_model": models / "hand.task",
        "face_model": models / "face.tflite",
        "pose_model": models / "pose.task",
        "workers": 0,
        "progress": messages.append,
    }
    built = lex.build(**kwargs, keep_videos=False)
    total = len(make_dictionary())
    assert len(built) == total - 2  # one failed download, one video without hands
    assert "1 failed" in messages[-2] or "failed" in " ".join(messages)
    assert not list((tmp_path / "videos").glob("*.mp4"))
    # A second build only processes what's missing.
    downloads.clear()
    lex.build(**kwargs)
    assert len(downloads) == 1
    report = lex.evaluate(lex.Lexicon.load(tmp_path / "lex.npz", None), tmp_path / "tracks", samples=5)
    assert report.startswith("Self-consistency on 5 signs")

    with pytest.raises(FileNotFoundError):
        lex.build(**{**kwargs, "face_model": models / "missing.tflite"})


def test_cli(tmp_path, monkeypatch, capsys):
    path = make_lexicon().save(tmp_path / "lex.npz")
    monkeypatch.setattr(lex, "match_video", lambda *_a: [make_lexicon().match(sign("fist"))])
    assert lex.main(["--lexicon", str(path), "match", "clip.mp4"]) == 0
    assert "sign 1: fist (100%)" in capsys.readouterr().out
    monkeypatch.setattr(lex, "evaluate", lambda lexicon, samples: f"checked {samples}")
    monkeypatch.setattr(lex.mnsl.Dictionary, "load", classmethod(lambda cls: None))
    monkeypatch.setattr(lex, "same_sign_pairs", lambda dictionary: [(1, 2)])
    monkeypatch.setattr(lex, "cross_signer", lambda lexicon, pairs: (0.5, 1.0, 2))
    assert lex.main(["--lexicon", str(path), "eval", "--samples", "7"]) == 0
    out = capsys.readouterr().out
    assert "checked 7" in out
    assert "Cross-signer: 2 queries" in out
    with pytest.raises(SystemExit):
        lex.main(["--lexicon", str(tmp_path / "missing.npz"), "eval"])
    called = {}
    monkeypatch.setattr(lex, "build", lambda **kw: called.update(kw))
    assert lex.main(["--lexicon", str(path), "build", "--limit", "3", "--workers", "2"]) == 0
    assert (called["limit"], called["workers"], called["output"]) == (3, 2, path)


def test_mirror_swaps_hands_and_flips_horizontal():
    left = lex.frame_vector(result(hand_at(0.35, 0.5, "Left")), FACE, 4 / 3)
    mirrored = lex.mirror(left[None])[0]
    s = lex.SLOT_WIDTH
    assert mirrored[0] == 0
    assert mirrored[s] == 1
    assert mirrored[s + 1] == pytest.approx(-left[1])  # wrist x flips
    assert mirrored[s + 2] == pytest.approx(left[2])  # height stays
    assert np.allclose(mirrored[s + 5 : s + 20], left[5:20])  # joint angles stay
    assert np.allclose(lex.mirror(mirrored[None])[0], left)


def lexicon_with_raw():
    kinds = ["up", "side", "fist"]
    raw = [sign(k) for k in kinds]
    base = make_lexicon()
    base.raw_frames = np.concatenate(raw)
    base.raw_offsets = np.cumsum([0, *(len(r) for r in raw)])
    return base


def test_crop_and_fit_framing(tmp_path):
    frames = sign("up")  # wrist rises from 2 to 0 face widths below the face
    cropped = lex.crop_frames(frames, 1.0)
    assert 0 < len(cropped) < len(frames)
    assert cropped[:, 2].max() <= 1.0

    lexicon = lexicon_with_raw()
    assert lexicon.can_crop
    assert lexicon.fit_framing(1.2) == 3
    assert lexicon.framing == 1.2
    assert lexicon.templates[0, :, 2].max() <= 1.2  # "up" template now starts where the camera sees it
    # A sign held entirely below the visible area drops out of the candidates.
    assert lexicon.fit_framing(0.5) == 2
    assert all(c.label != "fist" for c in lexicon.match(sign("fist")))
    assert lexicon.fit_framing(3.0) == 3

    out = lexicon.save(tmp_path / "raw.npz")
    loaded = lex.Lexicon.load(out, None)
    assert loaded.can_crop
    assert loaded.raw_offsets.tolist() == lexicon.raw_offsets.tolist()
    assert not make_lexicon().can_crop
    assert make_lexicon().fit_framing(1.0) == 3  # nothing to crop: unchanged


def test_match_allowed_and_similarity():
    lexicon = make_lexicon()
    assert [c.label for c in lexicon.match(sign("up"), allowed=np.array([2, 3]))] == ["side", "fist"]
    assert lexicon.match(sign("up"), allowed=np.array([], dtype=int)) == []
    assert lexicon.similarity(sign("up"), 1) == pytest.approx(1.0)
    assert lexicon.similarity(sign("up"), 2) < 0.9
    assert lexicon.similarity(sign("up"), 99) == 0.0


def track_of(ys, x=0.4, label="Left", extra_empty=0):
    """Raw tracking of a hand moving through heights `ys`, with the face visible throughout."""
    rows = [lex.raw_frame(result(hand_at(x, y, label)), FACE) for y in ys]
    rows += [lex.raw_frame(result(), FACE) for _ in range(extra_empty)]
    return np.stack(rows) if rows else np.zeros((0, lex.RAW_WIDTH))


def test_raw_frames_and_track_features():
    raw = lex.raw_frame(result(hand_at(0.4, 0.5, "Right")), FACE)
    assert raw.shape == (lex.RAW_WIDTH,)
    assert raw[0] == 1
    assert raw[4] == 0
    assert raw[4 + lex.RAW_SLOT] == 1
    # The live path (raw_frame, then features) and the build path give identical features.
    live = lex.frame_vector(result(hand_at(0.4, 0.5, "Right")), FACE, 4 / 3)
    assert np.allclose(live, lex.vector_from_raw(raw, 4 / 3))
    contact = live[lex.SLOT_WIDTH + lex._CONTACT : lex.SLOT_WIDTH + lex._CONTACT + 7]
    assert (contact > 0).all()

    # Faces missing for a moment are held; a long gap drops the frames.
    track = track_of(np.linspace(0.6, 0.4, 10))
    track[3:5, 0] = 0  # face missed for two frames
    assert len(lex.vectors_from_track(track, 4 / 3, 30.0)) == 10
    long_gap = track.copy()
    long_gap[:, 0] = 0
    long_gap[0, 0] = 1
    assert len(lex.vectors_from_track(long_gap, 4 / 3, 2.0)) < 10
    assert lex.vector_from_raw(lex.raw_frame(result(), None), 4 / 3) is None


def test_cross_signer_benchmark(tmp_path):
    from handtracker import mnsl

    def entry(eid, label, shapes, hands=1):
        return mnsl.Entry(
            eid,
            "word",
            f"{eid}. {label}",
            [label],
            f"https://mnsl.mn/{eid}.mp4",
            "p",
            None,
            None,
            hands,
            shapes,
        )

    dictionary = mnsl.Dictionary(
        [entry(1, "up", ["G1"]), entry(2, "up", ["G1"]), entry(3, "up", ["G2"]), entry(4, "side", ["G1"])]
    )
    assert lex.same_sign_pairs(dictionary) == [(1, 2)]
    tracks = tmp_path / "tracks"
    tracks.mkdir()
    paths = {
        1: np.linspace(0.6, 0.35, 14),
        2: np.linspace(0.62, 0.36, 18),
        3: np.full(12, 0.5),
        4: np.full(12, 0.42),
    }
    for eid, ys in paths.items():
        x = 0.25 if eid == 4 else 0.4
        np.savez(
            tracks / f"{eid}.npz", version=lex.TRACK_VERSION, track=track_of(ys, x), aspect=4 / 3, fps=30.0
        )
    lexicon, empty = lex.assemble(dictionary.entries, tracks)
    assert empty == 0
    top1, top5, n = lex.cross_signer(lexicon, [(1, 2)], tracks)
    assert n == 2
    assert top1 == 1.0
    assert top5 == 1.0
    assert lex.cross_signer(lexicon, [(1, 99)], tracks)[2] == 0  # partner missing: skipped


def test_to_detected_pose_and_raw_body():
    from handtracker.detector import DetectedPose, to_detected_pose

    landmarks = [SimpleNamespace(x=0.1 * (i % 10), y=0.5, visibility=0.9) for i in range(33)]
    pose = to_detected_pose(SimpleNamespace(pose_landmarks=[landmarks]))
    assert pose.landmarks.shape == (33, 3)
    assert to_detected_pose(SimpleNamespace(pose_landmarks=[])) is None
    raw = lex.raw_frame(result(hand_at(0.4, 0.5)), FACE, DetectedPose(np.ones((33, 3))))
    assert raw[lex.RAW_BODY] == 1
    assert raw[lex.RAW_BODY + 1 :].sum() == 99
