"""Frame features, cutting a stream into movements, and matching them with saved examples."""

import json

import numpy as np
import pytest

from conftest import hand_obj, make_hand
from handtracker import features as hand_features
from handtracker.config import Config
from handtracker.pipeline import FrameResult
from handtracker.recognition import features as ft
from handtracker.recognition.matcher import Matcher, similarity
from handtracker.recognition.segmenter import Segmenter
from handtracker.recognition.templates import BACKGROUND, TemplateStore
from handtracker.recognition.transcript import Transcript
from handtracker.vision.types import DetectedHead, HandGeometry

HEAD = DetectedHead(np.array([0.5, 0.3]), 0.15)
ASPECT = 4 / 3
CURL = (70.0, 100.0, 60.0)
FIST = {"thumb": (0, 50, 50), "index": CURL, "middle": CURL, "ring": CURL, "pinky": CURL}
POINT = {**FIST, "index": (0, 0, 0)}


def hand_at(x, y, label="Right", hid=1, bends=None, mirrored=False):
    """A synthetic hand whose palm is near (x, y) in image coords."""
    world = make_hand(bends) * ([1, 1, 1] if label == "Right" else [-1, 1, 1])
    image = world.copy()
    image[:, 0] = x + world[:, 0] / ASPECT
    image[:, 1] = y + 0.055 + world[:, 1]
    return hand_obj(world, hid=hid, handedness=label, image=image, mirrored=mirrored)


def result(*hands, head=HEAD):
    feats = {h.id: hand_features.compute(h, Config()) for h in hands}
    return FrameResult(0, list(hands), feats, head=head)


def vector(*hands, head=HEAD):
    return ft.frame_vector(result(*hands, head=head), ASPECT)


# ---------------------------------------------------------------- frame features


def test_slots_position_and_rest():
    assert vector() is None
    right = vector(hand_at(0.6, 0.5))
    assert right.shape == (ft.WIDTH,)
    assert (right[0], right[ft.SLOT_WIDTH]) == (0, 1)
    x, y = right[ft.column(ft.POSITION, 1)]
    assert x == pytest.approx((0.6 - 0.5) * ASPECT / (0.15 * ASPECT), abs=0.05)
    assert y == pytest.approx((0.5 - 0.3) / (0.15 * ASPECT), abs=0.1)
    assert vector(hand_at(0.6, 0.3 + 0.15 * ASPECT * (ft.REST_BELOW + 0.5))) is None
    # A resting second hand is left out; the signing hand still counts.
    low = hand_at(0.4, 0.3 + 0.15 * ASPECT * (ft.REST_BELOW + 0.5), "Left", 2)
    mixed = vector(hand_at(0.6, 0.5), low)
    assert (mixed[0], mixed[ft.SLOT_WIDTH]) == (0, 1)
    assert not mixed[ft.PAIR :].any()
    # Without a located head the usual place in the frame is assumed.
    assert vector(hand_at(0.6, 0.5), head=None) is not None


def test_two_hands_and_unclear_labels():
    both = vector(hand_at(0.7, 0.5, "Right"), hand_at(0.3, 0.5, "Left", 2))
    assert both[0] == both[ft.SLOT_WIDTH] == 1
    dx, dy, distance = both[ft.PAIR :]
    assert dx > 1.5
    assert distance == pytest.approx(np.hypot(dx, dy))
    # Same label twice: which side a hand is on depends on whether the picture is mirrored.
    pair = [hand_at(0.7, 0.5, "Left"), hand_at(0.3, 0.5, "Left", 2)]
    assert vector(*pair)[ft.column(ft.POSITION, 0)][0] > 0  # camera view: own left is on the right
    for hand in pair:
        hand.mirrored = True
    assert vector(*pair)[ft.column(ft.POSITION, 0)][0] < 0


def test_shape_changes_the_features_but_distance_to_camera_does_not():
    open_hand, fist = vector(hand_at(0.6, 0.5)), vector(hand_at(0.6, 0.5, bends=FIST))
    assert open_hand[ft.column(ft.EXTENSION, 1)].min() > 0.8
    assert fist[ft.column(ft.EXTENSION, 1)].max() < 0.2
    near = hand_at(0.6, 0.5)
    near.image_pts[:, :2] = HEAD.center + (near.image_pts[:, :2] - HEAD.center) * 1.5
    closer = vector(near, head=DetectedHead(HEAD.center, HEAD.width * 1.5))
    np.testing.assert_allclose(closer, open_hand, atol=1e-6)


def test_measured_outline_is_used_when_present():
    hand = hand_at(0.6, 0.5)
    hand.geometry = HandGeometry(
        contour=np.zeros((4, 2)),
        area=0.02,
        palm_center=np.array([0.65, 0.5]),
        palm_radius=0.04,
        wrist=np.array([0.65, 0.6]),
        axis=np.array([0.0, -1.0]),
        fingertips=np.zeros((2, 2)),
        finger_names=["index", "middle"],
        extension=np.array([0, 1, 0.9, 0, 0]),
        valleys=np.zeros((1, 2)),
        solidity=0.7,
        elongation=1.8,
        signature=np.linspace(1, 2.5, ft.SIGNATURE_BINS),
    )
    row = vector(hand)
    assert row[ft.column(ft.COUNT, 1)][0] == pytest.approx(0.4)
    assert row[ft.column(ft.EXTENSION, 1)].tolist() == [0, 1, 0.9, 0, 0]
    assert row[ft.column(ft.SHAPE, 1)].tolist() == pytest.approx([0.7, 0.6])
    np.testing.assert_allclose(row[ft.column(ft.SIGNATURE, 1)], np.linspace(1, 2.5, 16) / 3)
    assert row[ft.column(ft.POSITION, 1)][0] == pytest.approx(1.0)


def test_mirror_equals_filming_the_mirrored_hand():
    two = [hand_at(0.62, 0.45, "Right", 1, POINT), hand_at(0.3, 0.55, "Left", 2, FIST)]
    original = vector(*two)
    turned = []
    for hand in two:
        image = hand.image_pts * [-1, 1, 1] + [1, 0, 0]
        other = "Left" if hand.handedness == "Right" else "Right"
        turned.append(hand_obj(hand.world_pts * [-1, 1, 1], hand.id, other, image=image))
    np.testing.assert_allclose(ft.mirror(original[None])[0], vector(*turned), atol=1e-6)
    np.testing.assert_allclose(ft.mirror(ft.mirror(original[None]))[0], original)


def test_resample_and_smooth():
    ramp = np.arange(10, dtype=float)[:, None] * np.ones((1, 3))
    out = ft.resample(ramp, 4)
    assert out[[0, -1], 0].tolist() == [0, 9]
    assert ft.resample(ramp[:1], 5).shape == (5, 3)
    rows = np.zeros((9, ft.WIDTH))
    rows[:, 0] = 1
    rows[4, 1] = 1.0  # one noisy frame
    assert ft.smooth(rows)[4, 1] == pytest.approx(0.5)
    rows[5:, 0] = 0  # the hand leaves: values are not blended across the change
    assert ft.smooth(rows)[4, 0] == 1


# ---------------------------------------------------------------- cutting the stream


def row(value=0.0, present=1.0):
    out = np.full(ft.WIDTH, value)
    out[0], out[ft.SLOT_WIDTH] = 0, present
    return out


def test_segmenter_cuts_on_a_pause():
    seg = Segmenter(gap_ms=100, min_frames=3, max_ms=1000)
    assert seg.update(0, None) is None
    for i, ts in enumerate((0, 40, 80, 120)):
        assert seg.update(ts, row(), f"extra {i}") is None
    assert seg.capturing
    assert seg.update(180, None) is None  # a short gap does not end it
    done = seg.update(230, None)
    assert done.frames.shape == (4, ft.WIDTH)
    assert done.extras == [f"extra {i}" for i in range(4)]
    assert (done.start_ms, done.end_ms, done.fps) == (0, 120, 25.0)
    assert not seg.capturing
    seg.update(300, row())
    assert seg.update(500, None) is None  # too short
    out = [seg.update(ts, row()) for ts in range(1000, 2100, 100)]
    assert out[-1] is not None  # very long movements are cut
    seg.update(3000, row())
    seg.reset()
    assert seg.flush() is None


def test_predicted_frames_do_not_start_or_extend_a_movement():
    seg = Segmenter(gap_ms=100, min_frames=3)
    assert seg.update(0, row(present=0.5)) is None
    assert not seg.capturing
    for ts in (100, 133, 166):
        seg.update(ts, row())
    seg.update(199, row(present=0.5))  # lost for one frame in the middle
    seg.update(232, row())
    done = None
    for ts in (265, 298, 331, 364):
        done = done or seg.update(ts, row(present=0.5))
    assert len(done.frames) == 5  # the predicted tail is dropped, the middle one is kept
    assert set(done.frames[:, ft.SLOT_WIDTH]) == {1.0}


# ---------------------------------------------------------------- matching


def perform(kind, seed=0, frames=24, label="Right", noise=1.0):
    """A synthetic performance with its own speed, position and jitter."""
    rng = np.random.default_rng(seed)
    offset = rng.normal(0, 0.012, 2) * noise
    bends = {"fist": FIST, "point": POINT}.get(kind.split("-")[0])
    rows = []
    for t in np.linspace(0, 1, frames):
        x, y = {
            "hold": (0.62, 0.45),
            "side": (0.42 + 0.3 * t, 0.5),
            "back": (0.72 - 0.3 * t, 0.5),
            "down": (0.62, 0.3 + 0.35 * t),
            "low": (0.45, 0.8),
        }[kind.split("-")[1]]
        x, y = np.array([x, y]) + offset + rng.normal(0, 0.003, 2) * noise
        rows.append(vector(hand_at(x if label == "Right" else 1 - x, y, label, bends=bends)))
    return np.stack(rows)


SIGNS = ["open-hold", "fist-hold", "point-hold", "open-side", "open-back", "point-down", "fist-side"]


@pytest.fixture
def store(tmp_path):
    store = TemplateStore(tmp_path)
    for i, kind in enumerate(SIGNS):
        for take in range(2):
            store.add(kind.replace("-", " "), "day1", perform(kind, seed=10 * i + take), 30.0, entry_id=i)
    return store


@pytest.mark.parametrize("kind", SIGNS)
@pytest.mark.parametrize("frames", [14, 24, 40])
def test_static_and_dynamic_signs_at_different_speeds(store, kind, frames):
    matches = Matcher(store).match(perform(kind, seed=999, frames=frames))
    assert matches[0].label == kind.replace("-", " ")
    assert matches[0].accepted
    assert matches[0].examples == 2


def test_direction_of_movement_matters(store):
    matcher = Matcher(store)
    side = perform("open-side", seed=5)
    assert matcher.match(side)[0].label == "open side"
    assert matcher.match(side[::-1])[0].label != "open side"


def test_top_five_order_limit_and_json(store):
    matcher = Matcher(store)
    matches = matcher.match(perform("open-side", seed=5))
    assert len(matches) == 5
    assert [m.distance for m in matches] == sorted(m.distance for m in matches)
    assert len({m.label for m in matches}) == 5
    assert all(m.similarity == pytest.approx(similarity(m.distance)) for m in matches)
    json.dumps([m.to_json() for m in matches])
    only = matcher.match(perform("open-side", seed=5), allowed={"fist hold", "point hold"})
    assert {m.label for m in only} == {"fist hold", "point hold"}
    assert matcher.match(perform("open-side"), allowed=set()) == []
    assert Matcher(TemplateStore(store.root / "empty")).match(perform("open-side")) == []


def test_threshold_rejects_unknown_movements(store):
    unknown = perform("point-low", seed=3)
    matcher = Matcher(store)
    assert not matcher.match(unknown)[0].accepted
    assert matcher.decide(matcher.match(unknown)) is None
    loose = Matcher(store, threshold=100.0, margin=1.0)
    assert loose.match(unknown)[0].accepted
    assert loose.decide(loose.match(unknown)) is not None
    strict = Matcher(store, threshold=1e-6)
    assert not strict.match(perform("open-side", seed=5))[0].accepted


def test_decide_needs_a_clear_lead(store):
    matcher = Matcher(store)
    known = perform("open-side", seed=5)
    assert matcher.decide(matcher.match(known)).label == "open side"
    same = store.get(matcher.match(known)[0].template_id)
    store.add("twin", "day1", same.frames, 30.0)  # two signs that look alike
    assert matcher.decide(matcher.match(known)) is None
    assert matcher.decide([]) is None


def test_background_examples_reject(store):
    matcher = Matcher(store)
    resting = perform("fist-hold", seed=71)
    assert matcher.decide(matcher.match(resting)) is not None
    store.add(BACKGROUND, "day1", resting, 30.0)
    matches = matcher.match(resting)
    assert BACKGROUND not in {m.label for m in matches}
    assert not matches[0].accepted
    assert matcher.decide(matches) is None


def test_manual_correction_wins_next_time(store):
    matcher = Matcher(store)
    mine = perform("fist-down", seed=3)
    assert matcher.match(mine)[0].label != "ээж"
    saved = store.add("ээж", "day1", mine, 30.0, source="correction")
    again = perform("fist-down", seed=4, frames=30)
    assert matcher.match(again)[0].label == "ээж"
    assert matcher.match(again)[0].accepted
    store.delete(saved.id)
    assert matcher.match(again)[0].label != "ээж"


def test_rank_all_lists_every_example(store):
    rows = Matcher(store).rank_all(perform("open-side", seed=5))
    assert len(rows) == len(store)
    assert rows[0]["label"] == "open side"
    assert [r["distance"] for r in rows] == sorted(r["distance"] for r in rows)
    json.dumps(rows)


def test_hand_label_does_not_matter_for_one_handed_signs(store):
    frames = perform("point-down", seed=8)
    flipped = frames.copy()  # the tracker called the same hand "Left" halfway through
    half = len(frames) // 2
    flipped[half:, : ft.SLOT_WIDTH] = frames[half:, ft.SLOT_WIDTH : ft.PAIR]
    flipped[half:, ft.SLOT_WIDTH : ft.PAIR] = 0
    matcher = Matcher(store)
    assert matcher.match(flipped)[0].distance == pytest.approx(matcher.match(frames)[0].distance)


def test_left_handed_signer_matches_after_mirroring(store):
    left = perform("open-side", seed=5, label="Left")
    matcher = Matcher(store)
    assert matcher.match(ft.mirror(left))[0].label == "open side"
    assert matcher.match(left)[0].label != "open side"


def test_transcript():
    text = Transcript()
    assert text.undo() is None
    assert text.add("нэг") == 0
    assert text.replace(0, "хоёр") == 0
    assert text.replace(None, "тав") == 1
    assert text.replace(9, "ээж") == 2
    assert text.text == "хоёр тав ээж"
    assert text.undo() == "ээж"
    text.clear()
    assert text.words == []


# ---------------------------------------------------------------- from pixels to a sign


def film(kind, seed, frames=18):
    """Rendered video of one sign, run through the real detector and tracker, as a movement."""
    import synthetic
    from handtracker.pipeline import Pipeline

    rng = np.random.default_rng(seed)
    shape, path = kind.split()
    fingers = {"open": synthetic.ALL, "two": ("index", "middle"), "point": ("index",)}[shape]
    shift = rng.normal(0, 5, 2)
    pipeline = Pipeline(Config(classifier="rules"), mirrored=False, controller=False)
    segmenter = Segmenter()
    done = None
    for i in range(frames + 17):
        frame = synthetic.blank(640, 360)
        synthetic.draw_head(frame, (320, 75), 84)
        t = (i - 6) / (frames - 1)
        if 0 <= t <= 1:
            x, y = {"side": (150 + 330 * t, 230), "down": (180, 140 + 110 * t)}[path]
            center = (x + shift[0], y + shift[1])
            synthetic.draw_hand(frame, center, 24, fingers, angle=float(rng.normal(0, 3)))
        result = pipeline.process(synthetic.noisy(frame, 4.0, seed=100 * seed + i), 33 * i)
        done = done or segmenter.update(33 * i, ft.frame_vector(result, 640 / 360))
    pipeline.close()
    return done


def test_rendered_video_is_recognized(tmp_path):
    kinds = ["open side", "point side", "two down"]
    store = TemplateStore(tmp_path)
    for n, kind in enumerate(kinds):
        take = film(kind, seed=n)
        assert take is not None, f"no movement found in {kind}"
        store.add(kind, "day1", take.frames, take.fps)
    matcher = Matcher(store)
    results = {kind: matcher.match(film(kind, seed=50 + n, frames=24).frames) for n, kind in enumerate(kinds)}
    ranking = {kind: [(m.label, round(m.distance, 3)) for m in found] for kind, found in results.items()}
    assert {kind: found[0].label for kind, found in results.items()} == {k: k for k in kinds}, ranking
    assert all(found[0].accepted and not found[1].accepted for found in results.values()), ranking
