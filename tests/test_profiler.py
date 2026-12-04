import time

from handtracker.profiler import Profiler


def test_stages_recorded_in_order():
    p = Profiler(window=5)
    for _ in range(12):
        with p.stage("a"):
            time.sleep(0.001)
        p.add("b", 2.0)
    recent = p.recent()
    assert list(recent) == ["a", "b"]
    assert recent["a"] >= 1.0
    assert recent["b"] == 2.0
    s = p.summary(skip=2)
    assert s["b"]["n"] == 10
    assert s["b"]["p90"] == 2.0
    assert "stage" in p.report()
