"""The optional letter network, without MediaPipe: joints are scripted."""

import io

import numpy as np
import pytest

from conftest import make_hand
from handtracker import letters
from handtracker.letters import CHANNELS, STEPS, LetterModel, LetterReader, Observation, features


def movement(n=20, scale=1.0, shift=(0.0, 0.0), right=True, step=33):
    hand = np.asarray(make_hand(None))
    out = []
    for i in range(n):
        points = hand * scale + [0.1 * scale * i / (n - 1) + shift[0], shift[1], 0]
        out.append(Observation(i * step, points * (1 if right else [-1, 1, 1]), right))
    return out


def test_features_ignore_place_size_speed_and_hand():
    plain = features(movement())
    assert plain.shape == (STEPS, CHANNELS)
    for other in (
        movement(scale=2.5, shift=(0.3, 0.2)),
        movement(right=False),
        movement(step=50),
        movement(n=39, step=16.5),
    ):
        np.testing.assert_allclose(features(other), plain, atol=1e-4)


def test_shipped_network_gives_scores_for_every_letter():
    model = LetterModel()
    scores = model.predict(features(movement()))
    assert len(scores) == len(model.labels) == 34
    assert scores.sum() == pytest.approx(1, abs=1e-5)
    assert letters.NOTHING in model.labels
    assert not {"Ө", "Ү"} & set(model.labels)  # documented: not in the training data


def test_reader_answers_once_per_movement():
    seen = [*movement(), *[None] * 15, *movement()]

    class Landmarks:
        def observe(self, _frame, _ts):
            return seen.pop(0)

    reader = LetterReader(Landmarks())
    answers = [reader.update(None, i * 33) for i in range(len(seen))]
    answers = [a for a in [*answers, reader.flush()] if a]
    assert len(answers) == 2
    assert [s for _, s in answers[0]] == sorted((s for _, s in answers[0]), reverse=True)


def test_hand_model_is_checked_before_it_is_saved(tmp_path, monkeypatch):
    path = tmp_path / "models" / "hand.task"
    with pytest.raises(FileNotFoundError, match="offline"):
        letters.landmarker_file(path, offline=True)
    monkeypatch.setattr(letters.urllib.request, "urlopen", lambda *_a, **_k: io.BytesIO(b"not the model"))
    with pytest.raises(OSError, match="not the expected file"):
        letters.landmarker_file(path)
    assert not path.exists()
