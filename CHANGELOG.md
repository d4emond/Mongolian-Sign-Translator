# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the
project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- `handtracker studio`: a two-way Mongolian Sign Language studio in the browser. Sign → speech
  shows the colour-per-finger rig, a live finger-layout card per hand and the recognized sign,
  and reads new words aloud with the browser's Mongolian voice. Speech → sign takes Mongolian
  speech (Chrome/Edge) or text and plays mnsl.mn dictionary videos in order. A training drawer
  records samples, adds dictionary words to the vocabulary and retrains in place.
- `handtracker dictionary update|translate|search` and `handtracker.mnsl`: indexes the mnsl.mn
  REST API (word signs, numbers, fingerspelling) and turns text into a sign playlist with
  phrase matching, suffix stripping, place-value number composition and fingerspelling fallback.
- `handtracker.layout`: upright finger-layout data (per-finger state, bend and angles, with
  Mongolian names) shared by the desktop window and the studio.
- `handtracker lexicon build|eval|match` and `handtracker.lexicon`: recognize any of the ~1,700
  mnsl.mn dictionary signs. The build tracks each dictionary video locally into a movement template
  (hand shape, orientation, position relative to the face); the studio segments live signing,
  matches it with banded dynamic time warping and shows the top five guesses. Picking a guess
  saves a personal example that outweighs the dictionary template.
- Studio redesigned as a single translation card: language tabs with a swap button, text and
  microphone input with a character counter, and the signs played as an animated skeleton
  (shoulders, arms, face and finger-coloured hands from the tracked dictionary videos) or as the
  original videos.
- The lexicon build caches raw tracking (hands, face and body pose, `PoseDetector`) in
  `data/mnsl/tracks/`; templates are assembled from it, so features can change without
  re-tracking. Fingertip contact and spread distances added to the features.
  `handtracker lexicon eval` reports a cross-signer benchmark (same sign, other recording).
- Studio framing guide and framing-adaptive templates: the studio measures how far below the
  face the camera sees, warns when signs would be cut off, and crops every dictionary template
  to the visible area. Search scope (words, numbers, letters, topics, practised signs) and a
  practice mode that saves your own example for each sign in a scope.
- `FaceDetector` (MediaPipe BlazeFace) in `detector.py`; `scripts/download_model.sh` also fetches
  `models/face_detector.tflite`.
- Any word can now be a trainable sign (`data/signs/vocabulary.txt`, `--labels` in
  `handtracker sign`). `python -m handtracker.signs` can train without `--holdout`.
- GitHub Actions CI: Ruff lint + format check, mypy, and pytest with coverage on
  Linux and macOS for Python 3.10–3.12.
- `pip install -e ".[dev]"` extra with pytest, coverage, Ruff, mypy and pre-commit.
- Pre-commit hooks, including a Conventional Commits check on commit messages.
- MIT license, contributing guide, code of conduct, security policy, issue and
  PR templates.
- `py.typed` marker so downstream projects get type information.
- Tests for the frame pipeline, the ML classifier, the skeleton topology and the
  app's key bindings.

### Changed
- Cameras are opened in MJPG mode, so USB webcams deliver 30 fps at 1280×720 instead of the
  ~10 fps their default YUYV format allows.
- `handtracker sign` draws the Hand-tracker rig on every hand by default, with finger-layout
  cards, a sign card with a similarity meter and a transcript strip. **D** now toggles joint
  angles and wrist speed.
- The library logs through `logging` instead of `print`, so host apps control output.
- The app's keyboard handling moved from a long `if/elif` chain into a key map.
- Minimum Python version is now 3.10 (3.9 reached end of life in October 2025).

### Removed
- `package.json` npm shortcuts, replaced by a `Makefile`.

## [0.1.0] - 2026-11-27

### Added
- Real-time hand tracking with MediaPipe HandLandmarker and a skeletal rig overlay.
- Stable hand IDs, One Euro smoothing, and normalized features.
- Rule-based and trained (scikit-learn) pose classifiers, debounced pose/hold
  events, swipes, and pinch press/release with hysteresis.
- `gestures.yaml` bindings for keys, clicks, scrolls and shell commands.
- Data recorder, trainer, replay-based regression clips and a benchmark.

[Unreleased]: https://github.com/tejuaee/Hand-tracker/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/tejuaee/Hand-tracker/releases/tag/v0.1.0
