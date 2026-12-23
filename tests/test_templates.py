"""The local example store: JSON files, sessions, vocabulary and file safety."""

import json

import numpy as np
import pytest

from handtracker.recognition import cli
from handtracker.recognition.features import FEATURE_VERSION, WIDTH
from handtracker.recognition.templates import (
    BACKGROUND,
    LABELS,
    TemplateStore,
    add_to_vocabulary,
    load_vocabulary,
    valid_label,
    valid_session,
)


def movement(value=0.5, count=12):
    frames = np.full((count, WIDTH), value)
    frames[:, 0] = 1
    return frames


def test_record_save_and_load(tmp_path):
    store = TemplateStore(tmp_path)
    assert store.load() == 0
    before = store.version
    rig = [{"hands": [None, None], "head": None}] * 12
    saved = store.add("сайн байна уу", "day1", movement(0.123456), 25.0, entry_id=7, rig=rig, aspect=4 / 3)
    assert store.version > before
    path = tmp_path / "day1" / "сайн байна уу" / f"{saved.id}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert (data["format"], data["feature_version"]) == ("msl-template", FEATURE_VERSION)
    assert not list(tmp_path.rglob("*.tmp"))

    again = TemplateStore(tmp_path)
    assert again.load() == 1
    loaded = again.get(saved.id)
    np.testing.assert_array_equal(loaded.frames, saved.frames)
    assert (loaded.label, loaded.session, loaded.fps, loaded.entry_id) == ("сайн байна уу", "day1", 25.0, 7)
    assert loaded.rig == rig
    assert loaded.aspect == pytest.approx(4 / 3, abs=1e-5)


def test_sessions_counts_and_summary(tmp_path):
    store = TemplateStore(tmp_path)
    for session, label, n in (("day1", "нэг", 2), ("day2", "нэг", 1), ("day2", BACKGROUND, 1)):
        for _ in range(n):
            store.add(label, session, movement(), 30.0)
    assert store.counts() == {"day1": {"нэг": 2}, "day2": {"нэг": 1, BACKGROUND: 1}}
    assert store.labels() == ["нэг"]
    newest = store.summary()[0]
    assert newest["label"] == BACKGROUND
    assert newest["frames"] == 12
    assert newest["seconds"] == pytest.approx(0.4)
    json.dumps(store.summary())


def test_delete_removes_only_that_example(tmp_path):
    store = TemplateStore(tmp_path / "store")
    first = store.add("нэг", "day1", movement(), 30.0)
    second = store.add("нэг", "day1", movement(), 30.0)
    outside = tmp_path / "keep.json"
    outside.write_text("{}")
    assert not store.delete("../../keep")
    assert not store.delete("000000000000")
    assert store.delete(first.id)
    assert not store.delete(first.id)
    assert [t.id for t in store.templates] == [second.id]
    assert store.delete(second.id)
    assert not (tmp_path / "store" / "day1").exists()  # empty folders go too
    assert outside.exists()
    store._paths["feedfeedfeed"] = outside  # even a wrong path in memory cannot escape the store
    assert not store.delete("feedfeedfeed")
    assert outside.exists()


def test_unsafe_names_and_bad_frames_are_refused(tmp_path):
    store = TemplateStore(tmp_path / "store")
    for label in ("../evil", "a/b", "a\\b", "", " x", "nul", "COM1", ".hidden"):
        with pytest.raises(ValueError, match="Invalid sign name"):
            store.add(label, "day1", movement(), 30.0)
    for session in ("../x", "a b", "", "con", "өдөр"):
        with pytest.raises(ValueError, match="session"):
            store.add("нэг", session, movement(), 30.0)
    for frames in (np.zeros((0, WIDTH)), np.zeros((5, 3)), np.full((5, WIDTH), np.nan)):
        with pytest.raises(ValueError, match="no usable frames"):
            store.add("нэг", "day1", frames, 30.0)
    assert not (tmp_path / "store").exists()


def test_damaged_files_are_skipped_not_deleted(tmp_path, caplog):
    store = TemplateStore(tmp_path)
    good = store.add("нэг", "day1", movement(), 30.0)
    folder = tmp_path / "day1" / "нэг"
    base = good.to_json()
    broken = {
        "text": "{not json",
        "other": json.dumps({"hello": 1}),
        "list": "[1, 2]",
        "old": json.dumps({**base, "id": "aaaaaaaaaaa1", "feature_version": 2}),
        "label": json.dumps({**base, "id": "aaaaaaaaaaa2", "label": "../x"}),
        "session": json.dumps({**base, "id": "aaaaaaaaaaa3", "session": "a/b"}),
        "id": json.dumps({**base, "id": "../../x"}),
        "short": json.dumps({**base, "id": "aaaaaaaaaaa4", "frames": [[1, 2]]}),
        "nan": json.dumps({**base, "id": "aaaaaaaaaaa5", "frames": [[float("nan")] * WIDTH]}),
        "same": json.dumps(base),
    }
    for name, text in broken.items():
        (folder / f"z-{name}.json").write_text(text, encoding="utf-8")
    again = TemplateStore(tmp_path)
    assert again.load() == 1
    assert len([r for r in caplog.records if "skipped" in r.getMessage()]) == len(broken)
    assert len(list(folder.glob("z-*.json"))) == len(broken)


@pytest.mark.parametrize(
    ("label", "ok"),
    [
        ("нэг", True),
        ("сайн байна уу", True),
        ("ковид-19", True),
        ("background", True),
        ("", False),
        ("../evil", False),
        ("a/b", False),
        (" лидер", False),
        ("үг ", False),
        ("x" * 64, True),
        ("x" * 65, False),
        (".hidden", False),
        ("aux", False),
    ],
)
def test_valid_label(label, ok):
    assert valid_label(label) is ok


def test_valid_session():
    assert valid_session("day-1_a")
    assert not valid_session("day 1")
    assert not valid_session("x" * 41)


def test_vocabulary_file(tmp_path, monkeypatch):
    path = tmp_path / "vocabulary.txt"
    assert load_vocabulary(path) == list(LABELS)
    words = add_to_vocabulary(" баярлалаа ", path)
    assert words[-2:] == ["баярлалаа", BACKGROUND]
    assert add_to_vocabulary("баярлалаа", path) == words
    path.write_text(path.read_text(encoding="utf-8") + "bad/one\nbackground\n", encoding="utf-8")
    assert load_vocabulary(path) == words
    with pytest.raises(ValueError, match="letters"):
        add_to_vocabulary("a/b", path)
    # Words saved by earlier versions are still offered from the default location.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "signs").mkdir(parents=True)
    (tmp_path / "data" / "signs" / "vocabulary.txt").write_text("ээж\n", encoding="utf-8")
    assert "ээж" in load_vocabulary()


def test_cli_list_delete_eval_and_compare(tmp_path, capsys, monkeypatch):
    root = tmp_path / "store"
    store = TemplateStore(root)
    first = store.add("нэг", "day1", movement(0.1), 30.0)
    options = ["--templates", str(root)]
    assert cli.main([*options, "list"]) == 0
    out = capsys.readouterr().out
    assert first.id in out
    assert "1 examples of 1 signs" in out
    assert cli.main([*options, "eval"]) == 0
    assert "too few to measure" in capsys.readouterr().out
    assert cli.main([*options, "delete", first.id]) == 0
    with pytest.raises(SystemExit) as exc:
        cli.main([*options, "delete", first.id])
    assert exc.value.code == 1
    with pytest.raises(SystemExit) as exc:
        cli.main([*options, "compare", str(tmp_path / "none.mp4")])
    assert exc.value.code == 1

    assert store.load() == 0  # deleted on disk by the command above
    rng = np.random.default_rng(0)
    for value, label in ((0.1, "нэг"), (0.9, "хоёр"), (0.1, BACKGROUND)):
        for _ in range(5):
            store.add(label, "day1", movement(value) + rng.normal(0, 0.01, (12, WIDTH)), 30.0)
    report = cli.evaluate(store)
    assert (report.queries, report.signs, report.top1, report.top5) == (10, 2, 10, 10)
    assert "right sign first 10/10" in report.summary()

    from handtracker.recognition.matcher import Matcher

    matches = Matcher(store).match(movement(0.9))
    monkeypatch.setattr(cli, "match_video", lambda *_a: [matches, []])
    assert cli.main([*options, "compare", "clip.mp4"]) == 0
    out = capsys.readouterr().out
    assert "movement 1: хоёр (distance 0.00)" in out
    assert "movement 2: no saved examples" in out
