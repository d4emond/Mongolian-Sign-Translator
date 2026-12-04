import numpy as np
import pytest

from conftest import POSES, hand_obj, make_hand, random_rotation
from handtracker.gestures.ml import MLClassifier
from handtracker.recorder import Recorder
from handtracker.train import sessions, train

LABELS = ["open_palm", "fist", "point", "peace"]


def noisy(name, rng):
    bends = {f: tuple(np.array(b) + rng.normal(scale=6, size=3)) for f, b in POSES[name].items()}
    for f in ("thumb", "index", "middle", "ring", "pinky"):
        bends.setdefault(f, tuple(np.abs(rng.normal(scale=5, size=3))))
    pts = make_hand(bends) + rng.normal(scale=0.0015, size=(21, 3))
    return rng.uniform(0.8, 1.2) * pts @ random_rotation(rng).T


def test_sessions_split_on_gap_and_label():
    y = np.array(["a", "a", "a", "b", "b"])
    ts = np.array([0, 33, 5000, 5033, 5066])
    assert list(sessions(y, ts)) == [0, 0, 1, 2, 2]


def test_train_and_classify(tmp_path):
    rng = np.random.default_rng(3)
    rec = Recorder(tmp_path / "data", LABELS, ["none"])
    t = 0
    for _session in range(3):
        for i, name in enumerate(LABELS):
            rec.select(i)
            rec.toggle_recording()
            for _ in range(20):
                rec.update([hand_obj(noisy(name, rng), ts=t)])
                t += 33
            rec.toggle_recording()
            t += 3000

    out = tmp_path / "clf.joblib"
    result = train(tmp_path / "data", out, "mlp", verbose=False)
    assert result["accuracy"] > 0.9

    clf = MLClassifier(out, min_confidence=0.5)
    for name in LABELS:
        h = hand_obj(noisy(name, rng))
        pred = clf.classify(h, None)
        assert pred is not None
        assert pred[0] == name


def test_train_refuses_tiny_dataset(tmp_path):
    rec = Recorder(tmp_path, ["fist", "point"], ["none"])
    for i in range(2):
        rec.select(i)
        rec.toggle_recording()
        rec.update([hand_obj(make_hand())])
        rec.toggle_recording()
    with pytest.raises(SystemExit, match="at least"):
        train(tmp_path, tmp_path / "m.joblib", verbose=False)


def test_ml_classifier_rejects_model_with_wrong_feature_size(tmp_path):
    import joblib

    from handtracker.gestures.ml import MLClassifier

    path = tmp_path / "old.joblib"
    joblib.dump({"model": None, "feature_size": 3}, path)
    with pytest.raises(ValueError, match="Retrain"):
        MLClassifier(path)
