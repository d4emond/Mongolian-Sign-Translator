import json

import pytest

from handtracker.recognition.matcher import MARGIN, THRESHOLD
from handtracker.settings import PAGE_KEYS, StudioSettings
from handtracker.vision.types import SegmentationSettings


def test_defaults_match_the_engine():
    s = StudioSettings()
    assert (s.threshold, s.margin) == (THRESHOLD, MARGIN)
    assert s.segmentation() == SegmentationSettings()
    assert set(s.page()) == set(PAGE_KEYS)
    assert "hsv_low" not in s.page()


@pytest.mark.parametrize(
    ("key", "value", "kept"),
    [
        ("sensitivity", 0.8, 0.8),
        ("sensitivity", 7, 1.0),
        ("min_area", "0.01", 0.01),
        ("min_area", 0, 0.001),
        ("threshold", 99, 2.0),
        ("margin", 0.2, 1.0),
        ("camera", 2.0, 2),
        ("camera", -4, 0),
        ("mode", "glove", "glove"),
        ("offline", True, True),
    ],
)
def test_set_clamps(key, value, kept):
    s = StudioSettings()
    assert s.set(key, value)
    assert getattr(s, key) == kept
    assert type(getattr(s, key)) is type(kept)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("mode", "neural"),
        ("mirror", "yes"),
        ("mirror", 1),
        ("threshold", True),
        ("threshold", "abc"),
        ("threshold", float("nan")),
        ("threshold", None),
        ("hsv_low", [0, 0, 0]),  # colours only change through calibration
        ("nonsense", 1),
        ("set", 1),
    ],
)
def test_set_rejects(key, value):
    s = StudioSettings()
    assert not s.set(key, value)
    assert s == StudioSettings()


def test_save_load_roundtrip_with_calibration(tmp_path):
    path = tmp_path / "deep" / "settings.json"
    s = StudioSettings()
    s.set("mode", "glove")
    s.set("threshold", 0.7)
    s.absorb(SegmentationSettings(hsv_low=(3, 40, 60), glove_left=(110, 200, 180)))
    assert s.save(path) == path
    assert not list(path.parent.glob(".*"))
    loaded = StudioSettings.load(path)
    assert loaded == s
    assert loaded.segmentation().glove_left == (110, 200, 180)
    assert loaded.segmentation().mode == "glove"

    loaded.camera = 3
    loaded.reset()
    assert loaded.camera == 3
    assert loaded.hsv_low == SegmentationSettings().hsv_low
    assert loaded.threshold == THRESHOLD


@pytest.mark.parametrize("text", ["", "{", "[]", "42", '"x"', "\x00"])
def test_broken_file_gives_defaults(tmp_path, text):
    path = tmp_path / "settings.json"
    path.write_text(text, encoding="utf-8")
    assert StudioSettings.load(path) == StudioSettings()
    assert StudioSettings.load(tmp_path / "missing.json") == StudioSettings()


def test_bad_values_in_file_keep_defaults(tmp_path):
    path = tmp_path / "settings.json"
    data = {"threshold": "x", "mirror": False, "mode": 5, "hsv_low": [1, 2], "hsv_high": [300, -1, 9], "z": 1}
    path.write_text(json.dumps(data), encoding="utf-8")
    s = StudioSettings.load(path)
    assert (s.threshold, s.mirror, s.mode) == (THRESHOLD, False, "skin")
    assert s.hsv_low == SegmentationSettings().hsv_low
    assert s.hsv_high == (255, 0, 9)
