"""Test the shipped network the way the studio uses it: uncut clips through the real segmenter.

python training/evaluate.py LABELS.tsv JOINTS_FOLDER

LABELS.tsv needs the columns attachment_id and text. Rows marked as training data are skipped. A clip in
which the segmenter finds several movements counts as right only if the longest one is right.
"""

import csv
import sys
from pathlib import Path

import numpy as np
from extract import load

from handtracker.letters import LetterModel, LetterReader, Observation


class Replay:
    """Stored joints in place of MediaPipe."""

    def __init__(self, path: Path) -> None:
        self.seen = {o.ts: o for o in load(path)}
        filler = range(0, max(self.seen, default=0) + 500, 33)  # frames without a hand were not stored
        self.times = sorted({*self.seen, *(t for t in filler if not any(abs(t - s) < 50 for s in self.seen))})

    def observe(self, _frame: np.ndarray, ts: int) -> Observation | None:
        return self.seen.get(ts)


class Recorder(LetterReader):
    def rank(self, seen: list[Observation]) -> list[tuple[str, float]]:
        ranked = super().rank(seen)
        self.answers.append((len(seen), ranked))
        return ranked


def read(path: Path, model: LetterModel) -> list[tuple[str, float]]:
    replay = Replay(path)
    reader = Recorder(replay, model)
    reader.answers = []
    for ts in replay.times:
        reader.update(None, ts)
    reader.flush()
    return max(reader.answers, key=lambda a: a[0], default=(0, []))[1]


def main() -> None:
    model = LetterModel()
    with open(sys.argv[1], encoding="utf-8") as file:
        rows = list(csv.DictReader(file, delimiter="\t"))
    rows = [
        r
        for r in rows
        if r.get("train") != "True" and (Path(sys.argv[2]) / f"{r['attachment_id']}.npz").exists()
    ]
    first = top3 = sure = sure_right = 0
    for r in rows:
        ranked = read(Path(sys.argv[2]) / f"{r['attachment_id']}.npz", model)
        names = [label for label, _ in ranked]
        right = names[:1] == [r["text"]]
        first += right
        top3 += r["text"] in names[:3]
        if ranked and ranked[0][1] >= model.threshold:
            sure += 1
            sure_right += right
        if not right:
            print(f"  {r['text']} read as {', '.join(f'{a} {s:.0%}' for a, s in ranked[:3]) or 'nothing'}")
    print(
        f"{len(rows)} clips: first guess right {first}, in top three {top3}, "
        f"above threshold {sure} (right {sure_right})"
    )


if __name__ == "__main__":
    main()
