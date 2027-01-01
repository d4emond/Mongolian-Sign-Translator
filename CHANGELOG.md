# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the
project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Optional AI letter reader

**Added**
- `handtracker studio --ai` reads fingerspelled letters with MediaPipe and a small network trained on the
  Russian dataset Bukva. Measured results and limits are in [docs/AI_MODEL.md](docs/AI_MODEL.md). Ө and Ү are
  not recognized.
- `training/`: scripts to extract hand joints, train and test.

**Changed**
- `scripts/audit_no_ai.py` now allows AI in the letter reader's files only. Without `--ai` the app still uses none.

**Fixed**
- `make check` no longer stops at four type errors with current numpy.

### AI and machine learning removed

The app no longer contains or downloads any trained model, and it uses no cloud service. This changes how
it works and what it can do: read [docs/LIMITATIONS.md](docs/LIMITATIONS.md) before upgrading.

**Removed**
- MediaPipe hand, face and body models, and `scripts/download_model.sh`.
- scikit-learn, joblib, `python -m handtracker.train` and the trained pose classifier.
- Browser speech recognition and the microphone button. Text is typed.
- Online voices for reading aloud. Only voices installed on the computer are offered.
- Google Fonts. The page uses the system's own fonts.
- `handtracker lexicon`, which downloaded every dictionary video and built sign templates from them, and
  the skeleton view made from those videos. Dictionary videos are now only played, never analysed.
- `python -m handtracker.signs` and the "train" step for taught signs.

**Added**
- Hand detection with colour segmentation, a running-average background, contours, convexity defects and
  palm geometry (`vision/`), with an optional coloured-glove mode and colour calibration.
- Two-hand tracking that uses position, outline shape and movement, and bridges short losses.
- Sign recognition by dynamic time warping against examples you record (`recognition/`), with a distance
  threshold, the five closest signs and manual correction.
- Template Manager: record, view, compare and delete examples, grouped by sign and session. Examples are
  JSON files, described in [docs/TEMPLATE_FORMAT.md](docs/TEMPLATE_FORMAT.md).
- Settings page: camera, mirror, sensitivity, segmentation, thresholds and offline mode.
- Offline mode, and playback of dictionary videos you saved yourself in `data/mnsl/videos/`.
- `scripts/audit_no_ai.py` (`make audit`), which fails if AI or machine learning comes back.
- Windows support: `scripts/dev.ps1`, the Makefile and CI. Python 3.13 and 3.14.

**Changed**
- `opencv-python` 5.1 or newer is required. The 4.x packages bundled trained cascade files.
- The gesture controller's own-pose recording is matched by distance instead of a trained classifier.
  `--classifier ml` is now `--classifier templates`.
- `scripts/dev.sh` and `make dev` start the studio when no command is given.

**Upgrading**
- Files in `models/`, `data/lexicon/` and `data/signs/` are no longer read, except your word list
  (`data/signs/vocabulary.txt`). They are not deleted, and you can remove them. Their numbers describe a
  different kind of tracking and can't be converted, so record your examples again.
- `data/mnsl/index.json` (the dictionary listing) still works.

### Before the AI removal

These notes describe work from earlier in this development cycle. Parts about speech input, dictionary
video templates, the skeleton view, face and body models, and training no longer apply.

#### Added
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

#### Changed
- Cameras are opened in MJPG mode, so USB webcams deliver 30 fps at 1280×720 instead of the
  ~10 fps their default YUYV format allows.
- `handtracker sign` draws the Hand-tracker rig on every hand by default, with finger-layout
  cards, a sign card with a similarity meter and a transcript strip. **D** now toggles joint
  angles and wrist speed.
- The library logs through `logging` instead of `print`, so host apps control output.
- The app's keyboard handling moved from a long `if/elif` chain into a key map.
- Minimum Python version is now 3.10 (3.9 reached end of life in October 2025).

#### Removed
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
