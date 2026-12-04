from handtracker.gestures.debounce import PoseDebouncer


def run(seq, step=33, **kw):
    d = PoseDebouncer(**kw)
    out = []
    for i, label in enumerate(seq):
        out += [(i * step, k, l) for k, l in d.update(label, i * step)]
    return out


def test_needs_hold_time():
    ev = run(["fist"] * 3, hold_ms=150)  # only 66 ms
    assert ev == []
    ev = run(["fist"] * 6, hold_ms=150)
    assert [(k, l) for _, k, l in ev] == [("start", "fist")]


def test_flicker_ignored():
    seq = ["fist", None] * 20
    assert run(seq, hold_ms=100) == []


def test_long_hold_fires_once():
    ev = run(["fist"] * 60, hold_ms=100, long_hold_ms=500)
    assert [(k, l) for _, k, l in ev] == [("start", "fist"), ("hold", "fist")]


def test_switch_ends_previous():
    ev = run(["fist"] * 10 + ["peace"] * 10, hold_ms=100, long_hold_ms=10_000)
    assert [(k, l) for _, k, l in ev] == [("start", "fist"), ("end", "fist"), ("start", "peace")]


def test_refire_cooldown():
    # fist, brief gap long enough to end it, fist again within cooldown -> no second start
    seq = ["fist"] * 8 + [None] * 5 + ["fist"] * 8
    ev = run(seq, hold_ms=100, long_hold_ms=10_000, refire_cooldown_ms=1000)
    assert [(k, l) for _, k, l in ev].count(("start", "fist")) == 1
    ev = run(seq, hold_ms=100, long_hold_ms=10_000, refire_cooldown_ms=50)
    assert [(k, l) for _, k, l in ev].count(("start", "fist")) == 2
