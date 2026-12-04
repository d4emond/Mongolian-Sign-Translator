# Contributing to Hand-tracker

Thanks for helping. This guide gets you from clone to merged PR.

## Development setup

```bash
# From the standalone checkout
python3 -m venv .venv && source .venv/bin/activate     # Python 3.10+
pip install -e ".[dev]"
pre-commit install --hook-type pre-commit --hook-type commit-msg
./scripts/download_model.sh                              # only needed to run the app
```

## Before you open a PR

```bash
make check        # ruff lint + format check, mypy, pytest with coverage
```

CI runs the same steps on Linux and macOS for Python 3.10–3.12. A PR merges only
when CI is green.

## What makes a good change

- **Tests first for behaviour changes.** Unit tests use synthetic hands from
  `tests/conftest.py` (`pose("fist")`, `hand_obj(...)`), so no camera or model is
  needed. Gesture logic should be tested with explicit timestamps, not `sleep`.
- **Keep the layers separate.** `detector` → `hand` (tracking) → `features` →
  `gestures` → `commands`. Lower layers never import upper ones, and nothing
  outside `detector.py` touches MediaPipe types.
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
