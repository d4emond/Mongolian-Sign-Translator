import json
from pathlib import Path

import pytest

from handtracker.replay import ReplayResult, compare, replay

FIXTURES = Path(__file__).parent / "fixtures"
CLIPS = sorted(p for p in FIXTURES.glob("*.mp4") if p.with_suffix(".json").exists())

EXPECTED = {
    "frames": 100,
    "hand_frames": 80,
    "events": [
        {"t": 500, "name": "open_palm", "hand": "Right"},
        {"t": 2000, "name": "swipe_left", "hand": "Right"},
    ],
}


def result(frames=100, hand_frames=80, events=None):
    return ReplayResult(
        "x.mp4", frames, hand_frames, events if events is not None else [dict(e) for e in EXPECTED["events"]]
    )


def test_compare_pass_within_tolerance():
    r = result(hand_frames=83)
    r.events[0]["t"] = 650
    assert compare(r, EXPECTED) == []


def test_compare_catches_drift():
    assert compare(result(frames=99), EXPECTED)
    assert compare(result(hand_frames=60), EXPECTED)
    assert compare(result(events=[EXPECTED["events"][0]]), EXPECTED)
    late = result()
    late.events[1]["t"] = 2600
    assert compare(late, EXPECTED)


@pytest.mark.skipif(not CLIPS, reason="no recorded clips in tests/fixtures (see README there)")
@pytest.mark.parametrize("clip", CLIPS, ids=[c.name for c in CLIPS])
def test_recorded_clip_matches_expected(clip):
    problems = compare(replay(clip), json.loads(clip.with_suffix(".json").read_text()))
    assert problems == []
