import numpy as np
import pytest

from conftest import hand_obj, pose, random_rotation
from handtracker import features as ft
from handtracker.config import Config
from handtracker.gestures.rules import RuleClassifier

CFG = Config()
ALL = ["open_palm", "fist", "point", "peace", "thumbs_up", "pinch", "ok"]


def classify(world, **kw):
    h = hand_obj(world, **kw)
    pred = RuleClassifier(CFG).classify(h, ft.compute(h, CFG))
    return pred[0] if pred else None


@pytest.mark.parametrize("name", ALL)
def test_each_pose(name):
    assert classify(pose(name)) == name


@pytest.mark.parametrize("name", ["open_palm", "fist", "point", "peace", "pinch", "ok"])
def test_poses_survive_rotation(name):
    rng = np.random.default_rng(7)
    for _ in range(5):
        assert classify(pose(name) @ random_rotation(rng).T) == name


def test_thumbs_down_is_not_thumbs_up():
    flipped = pose("thumbs_up") @ np.diag([-1.0, -1.0, 1.0]).T  # 180 deg around the camera axis
    assert classify(flipped) != "thumbs_up"


def test_left_hand_in_mirrored_frame():
    # Real left hand in a mirrored frame has right-hand geometry.
    assert classify(pose("peace"), handedness="Left", mirrored=True) == "peace"
