# Contributing

Thanks for helping. This guide gets you from clone to merged PR.

## Development setup

```bash
python3 -m venv .venv && source .venv/bin/activate     # Python 3.10+
pip install -e ".[dev]"
pre-commit install --hook-type pre-commit --hook-type commit-msg
```

On Windows, create the environment with `py -3 -m venv .venv`, activate it with
`.\.venv\Scripts\Activate.ps1`, and run the same `pip` and `pre-commit` commands.

## The one rule: AI stays optional

The app must work fully without artificial intelligence. AI is allowed only in the letter reader
(`src/handtracker/letters.py`, `training/`), which runs only with `studio --ai`. Please don't add any elsewhere,
including parts that are easy to miss:

- trained models of any kind, including OpenCV's Haar cascades, HOG people detector and `cv2.dnn`;
- fitted statistics: `cv2.ml`, k-means, and the MOG2 and KNN background models;
- cloud speech, translation or vision services, and the browser's speech recognition.

`make audit` checks this against `OPTIONAL_AI` in `scripts/audit_no_ai.py`. Call results *distance*, *similarity* or *match quality*, never confidence,
probability or accuracy. If you state how well something works, say how it was measured.

## Before you open a PR

```bash
make check        # ruff lint + format check, mypy, no-AI audit, pytest with coverage
```

CI runs the same steps on Linux, macOS and Windows for Python 3.10–3.14. A PR merges only
when CI is green.

## What makes a good change

- **Tests first for behaviour changes.** Tests draw hands or build them from numbers (`tests/synthetic.py`,
  `tests/conftest.py`), so no camera is needed. Test timing with explicit timestamps, not `sleep`.
- **Keep the layers separate.** `vision` → `detector` → `hand` (tracking) → `features` → `gestures` or
  `recognition` → `studio`. Lower layers never import upper ones.
- **Keep it deterministic.** The same frames must give the same result. No randomness outside tests, and
  a fixed seed there.
- **Thresholds go in `Config`**, never as literals in the logic.
- **Type hints on every public function.** `mypy` must pass.
- **Use `logging`, not `print`,** in library code. CLI entry points may print.
- If you add a gesture, update `gestures.yaml`'s header comment and the README.
- For changes you can only check with a camera, add a regression clip
  (see "Regression clips" in the README) or describe how you tested it in the PR.

## Commit messages

We use [Conventional Commits](https://www.conventionalcommits.org/); the
`commit-msg` hook checks it.

```
feat(gestures): add two-finger scroll gesture
fix(camera): keep timestamps increasing after a camera switch
test(pipeline): cover lost-hand pinch release
docs(readme): document --classifier flag
refactor(main): move key handling into a key map
chore(ci): test on Python 3.12
```

One logical change per commit, with the reason in the body when it isn't obvious.

## Reporting bugs and asking for features

Use the issue templates. For tracking bugs, include your OS, camera, Python
version and, if possible, a short clip recorded with
`python -m handtracker.record_clip`.

By contributing you agree that your work is licensed under the MIT license and
that you follow our [Code of Conduct](CODE_OF_CONDUCT.md).
