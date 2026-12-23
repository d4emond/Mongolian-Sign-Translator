"""Your own recorded poses, matched by plain distance: nothing is trained."""

import numpy as np
import pytest

from conftest import POSES, hand_obj, make_hand, pose, random_rotation
from handtracker.config import Config
from handtracker.gestures.engine import make_classifier
from handtracker.gestures.templates import TemplateClassifier, has_recorded_poses
from handtracker.recorder import Recorder

LABELS = ["none", "open_palm", "fist", "point", "peace"]


def varied(name, rng):
    bends = {f: tuple(np.array(b) + rng.normal(scale=5, size=3)) for f, b in POSES[name].items()}
    return rng.uniform(0.8, 1.2) * make_hand(bends) @ random_rotation(rng).T


def record(root, names, rng, takes=3):
    rec = Recorder(root, LABELS, ["none"])
    for name in names:
        rec.select(LABELS.index(name))
        rec.toggle_recording()
        for i in range(takes):
            world = pose("thumbs_up") if name == "none" else varied(name, rng)
            rec.update([hand_obj(world, ts=i * 33)])
        rec.toggle_recording()


def test_nearest_recorded_pose_wins(tmp_path):
    rng = np.random.default_rng(3)
    record(tmp_path, LABELS[1:], rng)
    classifier = TemplateClassifier(tmp_path)
    for name in LABELS[1:]:
        label, quality = classifier.classify(hand_obj(varied(name, rng)), None)
        assert label == name
        assert 0 < quality <= 1


def test_rejects_far_poses_and_recorded_none(tmp_path):
    rng = np.random.default_rng(4)
    record(tmp_path, ["none", "open_palm"], rng)
    assert TemplateClassifier(tmp_path).classify(hand_obj(pose("thumbs_up")), None) is None  # like "none"
    strict = TemplateClassifier(tmp_path, max_distance=0.01)
    assert strict.classify(hand_obj(pose("fist")), None) is None


def test_adding_an_example_changes_the_answer_without_training(tmp_path):
    rng = np.random.default_rng(5)
    fist = hand_obj(pose("fist"))
    record(tmp_path, ["open_palm"], rng)
    assert TemplateClassifier(tmp_path, max_distance=2.0).classify(fist, None)[0] == "open_palm"
    record(tmp_path, ["fist"], rng)
    assert TemplateClassifier(tmp_path, max_distance=2.0).classify(fist, None)[0] == "fist"
    assert not [p for p in tmp_path.rglob("*") if p.is_file() and p.suffix != ".csv"]  # only the examples


def test_classifier_choice(tmp_path):
    assert not has_recorded_poses(tmp_path)
    assert make_classifier(Config(data_dir=tmp_path)).name == "rules"
    with pytest.raises(ValueError, match="No recorded poses"):
        make_classifier(Config(data_dir=tmp_path, classifier="templates"))
    record(tmp_path, ["none"], np.random.default_rng(6))
    assert not has_recorded_poses(tmp_path)  # "none" alone is not a pose
    record(tmp_path, ["fist"], np.random.default_rng(6))
    assert make_classifier(Config(data_dir=tmp_path)).name == "templates"
    assert make_classifier(Config(data_dir=tmp_path, classifier="rules")).name == "rules"
