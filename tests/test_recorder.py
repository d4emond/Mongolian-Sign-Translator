import numpy as np

from conftest import hand_obj, pose
from handtracker import features
from handtracker.recorder import Recorder, dataset_stats, load_static


def test_static_round_trip(tmp_path):
    rec = Recorder(tmp_path, ["none", "fist"], ["none", "swipe_left"])
    assert rec.select(1)
    assert rec.label == "fist"
    rec.toggle_recording()
    assert not rec.select(0)  # can't switch label mid-recording
    for i in range(5):
        rec.update([hand_obj(pose("fist"), ts=i * 33), hand_obj(pose("fist"), hid=2, ts=i * 33)])
    rec.toggle_recording()
    rec.update([hand_obj(pose("fist"), ts=999)])  # not recording: ignored

    X, y, _ts = load_static(tmp_path)
    assert X.shape == (10, features.FEATURE_VECTOR_SIZE)
    assert set(y) == {"fist"}
    np.testing.assert_allclose(X[0], features.vector(hand_obj(pose("fist"))), atol=1e-5)
    assert dataset_stats(tmp_path)["static"] == {"fist": 10}


def test_sequence_saves_first_hand_only(tmp_path):
    rec = Recorder(tmp_path, ["none"], ["none", "swipe_left"])
    rec.toggle_mode()
    rec.select(1)
    rec.toggle_recording()
    for i in range(8):
        rec.update([hand_obj(pose("open_palm"), hid=3, ts=i * 33), hand_obj(pose("fist"), hid=4, ts=i * 33)])
    path = rec.toggle_recording()
    data = np.load(path)
    assert data["vectors"].shape == (8, features.FEATURE_VECTOR_SIZE)
    assert list(data["timestamps_ms"]) == [i * 33 for i in range(8)]
    assert dataset_stats(tmp_path)["sequence"] == {"swipe_left": 1}


def test_coasting_hands_are_not_recorded_as_examples(tmp_path):
    rec = Recorder(tmp_path, ["fist"], ["none"])
    rec.toggle_recording()
    seen, carried = hand_obj(pose("fist")), hand_obj(pose("fist"), hid=2)
    carried.coasting = True
    rec.update([seen, carried])
    rec.toggle_recording()
    assert dataset_stats(tmp_path)["static"] == {"fist": 1}
