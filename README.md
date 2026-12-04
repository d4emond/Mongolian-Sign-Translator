# Монгол дохионы хэл · Two-way Mongolian Sign Language studio

**English** · [Монгол](README.mn.md)

A webcam translator between Mongolian Sign Language (MSL) and spoken Mongolian:

- **Sign → speech.** Your webcam tracks both hands with the Hand-tracker rig (a colour per finger,
  red knuckles) at the camera's full 30 fps and shows each hand's finger layout live. It
  recognizes any of the ~1,700 mnsl.mn dictionary signs as ranked guesses, plus signs you teach
  it, and reads the words aloud in Mongolian.
- **Speech → sign.** Speak or type Mongolian. Each word becomes a video from the
  [mnsl.mn](https://mnsl.mn/) dictionary (1,398 word signs, 246 numbers, 35 fingerspelling letters).
  Inflected words map to their dictionary stem, numbers are composed (345 = 300 + 40 + 5), and names
  or unknown words are fingerspelled letter by letter.

This standalone edition starts from TariatiinEserguu/Hand-tracker at commit
`6751036d34bdf24b4f65f92e5bffb16b7f852ba9`. The hand tracker and gesture controller
were authored by tejuaee. The original copyright notice and MIT license are included.
[Source fork](https://github.com/TariatiinEserguu/Hand-tracker) ·
[Upstream tracker](https://github.com/tejuaee/Hand-tracker) · [License](LICENSE)

## Install and start

Run from this checkout using Python 3.10–3.12 (3.12 recommended).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
bash scripts/download_model.sh      # hand, face and body-pose models
handtracker lexicon build           # once: learn every dictionary sign (~25 min, ~400 MB)
handtracker studio
```

`handtracker studio` opens `http://127.0.0.1:8765/` in your browser. On first start it downloads the
mnsl.mn dictionary listing (titles and video links only) to `data/mnsl/index.json`. If you see
`Unable to open zip archive`, the hand model download is damaged: run `bash scripts/download_model.sh`
again.

| Studio feature | Needs |
|---|---|
| Hand tracking, finger layouts, sign recognition | Nothing extra once built; runs offline |
| Reading recognized signs aloud | A browser voice. Microsoft Edge ships Mongolian voices (Bataa, Yesui). Other browsers fall back to the closest voice; pick one under **Хоолой / Voice**. |
| Speech input (**Сонсох / Listen**) | Chrome or Edge. The browser sends audio to its speech service (Google or Microsoft). Typing always works. |
| Dictionary videos | Internet. Videos stream from mnsl.mn and are never copied into this project. |

Useful flags: `--camera 1`, `--port 0` (any free port), `--no-browser`, `--offline`,
`--video clip.mp4`, `--model path/to/hand_landmarker.task`.

## The studio

The page is one translation card. The language tabs on top show the direction, and the ⇄ button
between them swaps it.

**Монгол хэл → Монгол дохионы хэл (text → sign).** Type Mongolian, or press the microphone and
speak. Press **Дохио болгох**, and the signs play on the right as an animated **skeleton**
(**Араг яс**): the signer's shoulders, arms and face, with each finger drawn in its Hand-tracker
colour. The skeleton comes from tracking the dictionary videos, normalized so every signer
appears the same size. **Бичлэг** switches to the original mnsl.mn videos.

**Монгол дохионы хэл → Монгол хэл (sign → text).** The camera with the rig on every hand is on
the left and the recognized words are on the right. **Автоматаар унших** reads each new word
aloud. Below the card, **Хурууны байрлал** shows a card per hand with each finger's bend:
эрхий (thumb), долоовор (index), дунд (middle), ядам (ring) and чигчий (pinky), each tagged
тэнийсэн / хагас / атгасан (extended / half / curled), plus palm direction.

Text → sign turns a sentence into a row of chips, one per sign:

| Chip | Meaning |
|---|---|
| solid | Dictionary word or phrase (`сайн байна уу`) |
| dashed | Inflected form matched to its stem (`идсэн` → идэх) |
| letter tiles | Fingerspelled with the alphabet videos (`Бат` → Б А Т) |
| number | Number sign, composed by decimal place when needed |
| italic | Question particle (уу, үү, вэ, бэ): MSL marks questions with the face |

The signs play in order. Click a chip to jump to it, change the speed or repeat. This is a
word-by-word sign gloss: it does not model MSL grammar, word order, facial grammar or classifiers.

The same lookup works in the terminal:

```bash
handtracker dictionary update                 # refresh data/mnsl/index.json
handtracker dictionary translate Чи хоол идсэн үү
handtracker dictionary search сайн
```

## Recognize every dictionary sign

`handtracker lexicon build` downloads every mnsl.mn video once into `data/mnsl/videos/`, tracks
the signer's hands, face and body exactly as the studio tracks you, and saves one movement
template per sign in `models/mnsl-lexicon.npz`. The raw tracking is cached in
`data/mnsl/tracks/`, so the templates can be rebuilt with new features without tracking the
videos again; it also drives the skeleton view. The build runs in parallel, skips what it has
already tracked, and the studio picks up a new build by itself.

**Get the framing right first.** The dictionary signers are filmed down to the waist, and most
signs happen in front of the chest. If your camera only sees your head and neck, most signs
are simply out of view. The studio measures how far below your face the camera sees and tells
you to move back when it's too little. It also crops every dictionary template to what your
camera can see, so partly visible signs still match and invisible ones stop competing.

In the studio, sign, then **lower your hands** (or drop them out of view) for a moment. The panel
**Толь бичгээс таних / Recognize from the dictionary** lists the five closest signs:

- Click the right one to add it to the text. Your movement is saved as a personal example for
  that sign (`data/lexicon/`), and personal examples count for more than the dictionary's.
  The more you correct it, the better it knows your signing.
- ▶ plays a guess's dictionary video on the right, so you can compare.
- **Итгэлтэй бол нэмэх / Add when confident** adds the top guess by itself only when it clearly
  beats the runner-up.
- **Зүүн гараар дохиолно / I sign left-handed** mirrors your movement so it matches the
  dictionary's right-handed signers.
- **Хайх хүрээ / Search in** limits the guesses to words, numbers, fingerspelling, one of the
  dictionary's 85 topics (greetings, family, food…) or the signs you have practised. Choosing
  among 30 signs is far more accurate than choosing among 1,679.
- **Энэ хүрээгээр дасгал хийх / Practise these signs** steps through the chosen signs: watch
  the dictionary video, sign it once, lower your hands, and it's saved as your example. After
  one pass, recognition of those signs compares you with yourself. This is the most reliable
  way to make the words you use work.

Each frame is described by hand shape (15 joint angles), palm direction, pointing direction, and
wrist and fingertip positions measured from your face, so location (forehead, chin, chest) counts
and camera distance doesn't. Signs are compared with dynamic time warping, which tolerates
signing faster or slower.

**Set expectations.** Every template comes from one performance by the dictionary's signers.
Your hands, speed and framing differ, so the top guess will often be wrong. That's why it shows
five and learns from your picks. The camera sees hands and face position only, not facial
expression or mouth shapes, and it recognizes one sign at a time, not continuous signing.
`handtracker lexicon eval` reports how robust the matcher is to tempo and tracking noise. That
is not accuracy on your signing. To test real clips of yourself, run
`handtracker lexicon match my-clip.mp4`.

The dictionary displays a copyright notice and gives no licence for training or redistribution.
The build uses the videos only on your computer: videos, templates and examples are gitignored
and never published. Using them this way is your decision; mnsl.mn has a contact page if you want
permission for anything beyond personal use.

## Teach it your signs

For the words you use most, recorded examples are more reliable than dictionary guesses. This
recognizer compares your movement with examples **you** record, so it learns your hands, camera
and signing speed. Open **Дохио сургах / Teach signs** at the bottom of the studio:

1. Pick a sign. The starter list holds нэг, хоёр, тав and арван тав. Add any dictionary word under
   **Толь бичгээс үг нэмэх**. The mnsl.mn video for the selected word loops beside the controls.
2. Sign it and press **R** (or **Бичих**) once **Бэлэн** shows. R saves the last 0.6 s.
   Record 5–10 varied takes per sign.
3. Record **background** too: resting hands, scratching, moving between signs. This is what
   stops ordinary movement being read as a sign.
4. Press **Сургах / Train**. The model reloads right away.
5. For an honest accuracy figure, record a second session on another day (change **Сесс**) and
   choose it as **Шалгах сесс** (test session) when training.

From the terminal: `python -m handtracker.signs --holdout day2` (omit `--holdout` to train on
everything without measuring accuracy). The vocabulary lives in `data/signs/vocabulary.txt`.

## Desktop window

`handtracker sign` is the same recognizer in a plain OpenCV window: rig on both hands,
finger-layout cards, sign card with a similarity meter and a transcript strip. It has no speech
or dictionary videos. Keys: **D** angles and wrist speed, **M** mirror, **C** clear, **Q**/**Esc** quit.

```bash
handtracker sign
handtracker sign --session day1 --labels "сайн байна уу,баярлалаа"   # keys 1-n pick a sign, R saves
handtracker sign --video my-local-clip.mp4 --headless                 # print the transcript
```

## How taught signs are recognized

The model compares eight ordered observations per 0.6 s clip. Each left/right hand slot
contains wrist-relative, palm-scaled world landmarks in camera axes, 15 joint angles,
wrist velocity and relative wrist position for two hands. A nearest-template score
compares fit and separation from the next class. The displayed similarity is a heuristic,
not a calibrated probability. Training prints a clip-level score on the reserved
session, including background. Only training-session templates are saved.
Recordings live under `data/signs/`, and the trained model lives at `models/msl-v1.npz`.

A sign must remain confident for 160 ms to append. For a deliberate repeat, lower the hand
out of view or show a learned background pose until released (300 ms of absence or confident
background), then sign again. Brief dropouts discard partial windows.

Signing hand, distance, speed and camera angle affect recognition. Capture the variations
you expect to use. This hand-only recognizer cannot read facial expressions, mouth shapes or
positions relative to the head or torso, and it recognizes isolated signs, not continuous
signing.

## Privacy

- Camera frames stay in memory on your computer. Saving a sample or picking a guess writes only
  numbers (landmark features) under `data/signs/` or `data/lexicon/`.
- The studio server listens on 127.0.0.1 only. Each run creates a random token, and requests
  must carry it and the local host name, so other websites can't read your camera or press
  buttons.
- Network use: the dictionary listing and videos come from mnsl.mn, and `handtracker lexicon
  build` downloads the videos once. Web fonts load from Google Fonts, with system fonts as the
  fallback. Speech input goes through your browser's speech
  service, and only when you press **Сонсох**.
- The sign modes never press keys or run commands. Those belong to the controller below.

## Controller reference

`handtracker controller` (or bare `handtracker`) runs the original Hand-tracker gesture
controller, which maps gestures to keys, clicks, scrolling and shell commands.

### Use it as a library

```python
import cv2
from handtracker.config import Config
from handtracker.camera import open_camera
from handtracker.pipeline import Pipeline

cfg = Config(max_hands=1)
camera = open_camera(0)
pipeline = Pipeline(cfg)
pipeline.engine.bus.subscribe(lambda ev: print(ev.name, ev.handedness, ev.data))

while (item := camera.read()) is not None:
    frame, ts = item
    result = pipeline.process(frame, ts)          # hands, features, gesture events
    for hand in result.hands:
        pinch = pipeline.engine.pinch(hand.id)
        if pinch and pinch.down:
            print("dragging at", pinch.point)     # normalized 0..1 image coords
```

From another project, run `pip install -e ../Mongolian-Sign-Translator`.

### System architecture

```mermaid
flowchart LR
    CAM[camera.py<br/>threaded capture,<br/>monotonic timestamps] --> DET[detector.py<br/>MediaPipe HandLandmarker<br/>adaptive 1-/2-hand]
    DET -->|DetectedHand<br/>numpy only| TRK[hand.py<br/>track IDs, One Euro<br/>smoothing, history]
    TRK -->|Hand| FEAT[features.py<br/>joint angles, finger states,<br/>pinch, palm normal]
    FEAT --> GE[gestures/engine.py]
    subgraph gestures
      GE --> CLF[rules.py / ml.py<br/>pose classifier]
      GE --> DEB[debounce.py<br/>start / hold / cooldown]
      GE --> SW[swipe.py]
      GE --> PIN[pinch.py<br/>hysteresis]
    end
    GE -->|GestureEvent| BUS((EventBus))
    BUS --> CMD[commands.py<br/>gestures.yaml → keys,<br/>clicks, scroll, shell]
    BUS --> APP[main.py App<br/>HUD, recorder]
    TRK --> REN[renderer.py<br/>rig + HUD]
```

`pipeline.py` wires detect → track → features → gestures and is shared by the live app, the video replayer and the benchmark, so all three see identical behaviour.

| Layer | Module | Responsibility |
|---|---|---|
| Input | `camera.py` | Capture on a background thread, drop stale frames, strictly increasing timestamps, black/low-light detection |
| Detection | `detector.py` | The only module that touches MediaPipe types. Converts results to numpy `DetectedHand`s |
| Tracking | `hand.py`, `filters.py` | Nearest-wrist ID matching, dropout grace period, One Euro filter, canonical normalization |
| Features | `features.py` | Flexion angles → finger states, pinch distances in palm units, palm facing, wrist velocity, ML feature vector |
| Gestures | `gestures/` | Pluggable `PoseClassifier` (rules or trained), debouncer, swipe and pinch state machines, `EventBus` |
| Output | `commands.py`, `renderer.py` | YAML-validated bindings executed via pynput; drawing |
| Tooling | `recorder.py`, `train.py`, `replay.py`, `bench.py` | Data capture, training with session-grouped CV, regression clips, profiling |

### Key design decisions

- **Events, not frames.** Raw classifiers flicker. Every pose passes through a debouncer (must hold 150 ms, `_hold` after 800 ms, 400 ms refire cooldown), and pinch uses separate press/release thresholds (0.30 / 0.40 palm widths) plus a 60 ms release delay. A lost hand *always* emits `pinch_up`, so a drag can't get stuck.
- **Scale-free features.** Distances are measured in palm sizes and landmarks are normalized to a canonical right-hand frame, so the same thresholds and trained models work at any distance, rotation, and on either hand.
- **Adaptive two-hand detection.** MediaPipe re-runs palm detection every frame until it finds `num_hands`. With one hand visible that roughly doubles detection time, so a 1-hand landmarker tracks and a 2-hand one scans every 10 frames.
- **Never fall behind the camera.** Capture runs on a background thread that keeps only the newest frame: ~29 FPS on a 30 FPS MacBook camera, versus ~24 when capture and processing take turns (`--no-thread`).
- **Thin MediaPipe boundary.** Only `detector.py` imports MediaPipe; everything downstream is numpy and dataclasses, which is why the suite runs without a camera or model.
- **Safe by default.** Commands start disarmed, bindings are schema-checked at load, shell commands run without a shell. See [SECURITY.md](SECURITY.md) for the trust model.
- **Honest ML evaluation.** `train.py` cross-validates grouped by recording session, so accuracy isn't inflated by near-duplicate neighbouring frames.
- **All thresholds live in [`Config`](src/handtracker/config.py)**, a single typed dataclass. No magic numbers in the logic.

### Controls

| Key | Action |
|---|---|
| `Q` / `Esc` | quit |
| `C` | arm / disarm commands (off at startup) |
| `R` / `V` / `0`–`9` | record on/off, static ↔ sequence mode, pick the label |
| `L` `B` `F` `W` `P` | landmark numbers, bounding box, feature panel, 3D view, stage timings |
| `S` `M` `N` | smoothing, mirror, next camera |

Useful flags: `--max-hands 1`, `--classifier rules|ml|auto`, `--video clip.mp4`, `--camera 1`, `--commands`, `--profile`, `-v`.
If the image is black (for example an idle iPhone Continuity Camera), press `N`.

### Gestures and bindings

| Kind | Events |
|---|---|
| Poses | `open_palm` `fist` `point` `peace` `thumbs_up` `pinch` `ok` |
| Holds | `<pose>_hold` (once, after ~0.8 s) |
| Swipes | `swipe_left` `swipe_right` `swipe_up` `swipe_down` |
| Pinch | `pinch_down` `pinch_up` (with `point` and `distance` in `event.data`) |

```yaml
# gestures.yaml
bindings:
  swipe_right: { action: key, keys: [right], cooldown_ms: 600 }
  fist_hold:   { action: key, keys: [cmd, shift, "4"] }
  pinch_down:  { action: click, button: left }
  peace:       { action: shell, cmd: "say hello", hand: Right }
```

### Training your own poses

1. In the app, press a number to pick a label, then `R` to start and stop recording. Record each label in 2+ sessions, plus some `none`.
2. `python scripts/dataset_stats.py` checks the counts.
3. `python -m handtracker.train` (or `--model knn`) prints session-grouped CV accuracy and a confusion matrix, then saves `models/gesture_classifier.joblib`.
4. Restart. The HUD shows `classifier ml`.

Labels are defined in `Config.static_labels` / `sequence_labels`.

## How to run tests

```bash
make check          # ruff lint + format check, mypy, pytest with coverage (≥75% enforced)
make test           # pytest with coverage
```

Tests build synthetic hands geometrically (`tests/conftest.py`) and drive gestures with explicit timestamps, so they are deterministic and need no camera, model or display. CI runs the full matrix (Ubuntu + macOS × Python 3.10–3.12) on every push and PR.

**Regression clips** cover what synthetic hands can't:

```bash
python -m handtracker.record_clip tests/fixtures/open_then_swipe.mp4 --seconds 8
python -m handtracker.replay tests/fixtures/open_then_swipe.mp4 --save      # writes expected .json
python -m handtracker.replay tests/fixtures/open_then_swipe.mp4 --expect    # PASS / FAIL
```

**Performance:** `make bench` gives headless FPS and per-stage timings, and `handtracker --profile` prints timings on exit.

## Roadmap

See [PLAN.md](PLAN.md). Ideas and PRs welcome: two-hand gestures, a cursor mode, Windows support.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). We use Conventional Commits and every PR runs CI. Please follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## License

[MIT](LICENSE). The MediaPipe hand model is © Google, Apache 2.0.
