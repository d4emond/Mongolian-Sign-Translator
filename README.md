# Монгол дохионы хэл · Mongolian Sign Language studio

**English** · [Монгол](README.mn.md)

A two-way helper between Mongolian Sign Language (MSL) and written Mongolian. It runs on your own
computer and uses no cloud services. Hands are found with classical image processing in OpenCV, and signs are
recognized by measuring how far your movement is from examples **you** recorded.

An **optional AI letter reader** (`studio --ai`) recognizes fingerspelled letters without any examples. It was
trained on the Russian manual alphabet and read 29 of 35 Mongolian letter videos correctly. It can't
recognize Ө and Ү. See [docs/AI_MODEL.md](docs/AI_MODEL.md).

- **Sign → Mongolian.** The camera follows up to two hands and compares each finished movement with your
  saved examples. It shows the five closest signs, and you can correct it.
- **Mongolian → sign.** Type Mongolian. Each word becomes a sign from the [mnsl.mn](https://mnsl.mn/)
  dictionary, inflected words map to their stem, numbers are composed (345 = 300 + 40 + 5) and unknown
  words are fingerspelled.

## Read this first: what it can and can't recognize

- **It recognizes nothing until you record examples**, except letters with `--ai`. Record a few signs, and it can tell those signs apart.
- **It has not been tested on the dictionary's signs.** mnsl.mn is used to look up and play signs. That
  does not mean the camera can recognize them.
- **It compares outlines, not anatomy.** Finger positions are estimated from the hand's silhouette. Signs
  that differ only in hidden fingers, or in facial expression, can't be told apart.
- **It reads one sign at a time**, not continuous signing.
- **Lighting and background matter.** Even light, a plain background that isn't skin-coloured, and long
  sleeves make a large difference.

[docs/LIMITATIONS.md](docs/LIMITATIONS.md) lists the limits in detail, with measured results.

## Install and start

You need Python 3.10 or newer and a webcam.

**Windows (PowerShell)**

```powershell
git clone https://github.com/d4emond/Mongolian-Sign-Translator.git
cd Mongolian-Sign-Translator
.\scripts\dev.ps1
```

If Windows blocks the script, run
`powershell -ExecutionPolicy Bypass -File .\scripts\dev.ps1`. To do the same steps by hand:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m handtracker studio
```

**macOS and Linux**

```bash
git clone https://github.com/d4emond/Mongolian-Sign-Translator.git
cd Mongolian-Sign-Translator
bash scripts/dev.sh
```

Or by hand:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
handtracker studio
```

The first run creates `.venv`, installs the packages and opens `http://127.0.0.1:8765/`. No model is
downloaded unless you use `--ai`. The commands below are written as `handtracker …`; without an activated
environment on Windows, use `.\.venv\Scripts\python.exe -m handtracker …` instead.

## The studio

The page is in Mongolian, with an English switch at the top. It has four places.

### Дохио → Монгол (sign to text)

Raise your hands, sign, then **lower your hands** for a moment. That pause marks the end of the sign. The
five closest signs appear with their distance and similarity.

- Click the right one to put it in the text. Your movement is saved as another example of that sign.
- If none is right, search for the correct word. It replaces the wrong one, and your movement is saved
  under it.
- A sign is added by itself only when its distance is within your threshold **and** it is clearly closer
  than the runner-up. You can turn that off.
- The finger panel shows what the outline suggests about each finger: extended, half or curled.

*Similarity* is computed from the distance. It is not a probability that the answer is right.

### Монгол → Дохио (text to sign)

Type a sentence and press **Дохио болгох**. The sentence becomes a row of chips:

| Chip | Meaning |
|---|---|
| word | Dictionary word or phrase (`сайн байна уу`) |
| near match | Inflected form matched to its stem (`идсэн` → идэх) |
| letters | Fingerspelled (`Бат` → Б А Т) |
| number | Number sign, composed by decimal place when needed |
| particle | Question particle (уу, үү, вэ, бэ): MSL marks questions with the face |

The signs play in order. You can jump, repeat and change the speed, and recent sentences stay in a list
you can clear. This is a **word-by-word** mapping.
It does not translate MSL grammar, word order, facial grammar or classifiers.

### Жишээний сан (Template Manager)

This is how the app gets better: more examples, not training.

1. Choose a dictionary word, or add your own.
2. Press record, sign once and lower your hands. The movement is saved. Record several examples of each
   sign, with small variations.
3. Look through the saved examples and delete bad ones. Examples are grouped by sign and by session, so
   you can keep different days or people apart.
4. Compare your last movement with every saved example to see which signs are close to each other.

Guided recording steps through a group of signs, for example one dictionary topic: watch the video, sign
once, lower your hands, and the next sign comes up.

### Тохиргоо (Settings)

Camera, mirror view, detection sensitivity, segmentation, recognition thresholds and offline mode.
Changes apply immediately and are saved in `data/settings.json`.

- **Colour calibration.** Press the button, then fill the box in the middle of the picture with your hand.
  After three seconds the colour ranges are set from your own skin. Do this if your hands aren't outlined
  properly.
- **Glove mode** (optional). Wear a coloured glove or band on each hand and calibrate each colour. It
  separates the hands from the face and background more reliably and tells left from right with certainty.
  Bare hands work without it.

## Working offline

Recognition, hand tracking, your examples, text lookup, number composition and fingerspelling need no
Internet connection. Only these use the network, all optional:

- downloading the dictionary listing (titles and links) from mnsl.mn, once;
- streaming dictionary videos from mnsl.mn;
- downloading MediaPipe's hand model, once, the first time you use `--ai`.

Turn on **Офлайн горим** or start with `--offline`, and nothing is requested from the Internet. If you
have permission to keep a dictionary video, save it as `data/mnsl/videos/<entry id>.mp4` and the studio
plays it from your disk. This project does not download or redistribute the videos.

**Speech output** is optional and off by default. The page only offers voices installed on your computer
and ignores the browser's online voices. Many computers have no Mongolian voice; the text is always
shown. There is no speech input: type instead.

## Commands

| Command | What it does |
|---|---|
| `handtracker studio` | The browser studio. `--camera 1`, `--port 0`, `--no-browser`, `--offline`, `--video clip.mp4`, `--ai` |
| `handtracker sign` | The same recognizer in a plain desktop window |
| `handtracker templates list` | Your saved examples. Also `delete`, `compare` and `eval` |
| `handtracker dictionary update` | Refresh the mnsl.mn listing. Also `translate` and `search` |
| `handtracker controller` | Hand gestures as keys, clicks and scrolling |

Add `--help` to any of them. For example:

```bash
handtracker dictionary translate Чи хоол идсэн үү
handtracker sign --session day1 --labels "нэг,хоёр"   # number keys pick a sign, R records
handtracker templates compare my-clip.mp4   # match a video of yourself with your examples
handtracker templates eval                  # test each example against all the others
```

### Gesture controller

`handtracker controller` turns poses, swipes and pinches into actions from `gestures.yaml`. Actions are
disarmed until you press **C** or start with `--commands`. Poses follow hand-written rules. You can also
record your own (number key to pick a label, **R** to record), which are matched by distance.

| Kind | Events |
|---|---|
| Poses | `open_palm` `fist` `point` `peace` `thumbs_up` `pinch` `ok` |
| Holds | `<pose>_hold` (once, after about 0.8 s) |
| Swipes | `swipe_left` `swipe_right` `swipe_up` `swipe_down` |
| Pinch | `pinch_down` `pinch_up` |

With outline-based tracking, poses that depend on the thumb or on touching fingertips (`thumbs_up`,
`pinch`, `ok`) are less reliable than open hands, fists and swipes.

### Use it as a library

```python
from handtracker.camera import open_camera
from handtracker.config import Config
from handtracker.pipeline import Pipeline

pipeline = Pipeline(Config(max_hands=2), controller=False)
camera = open_camera(0)
while (item := camera.read()) is not None:
    frame, timestamp_ms = item
    for hand in pipeline.process(frame, timestamp_ms).hands:
        if hand.geometry is not None:
            print(hand.handedness, hand.geometry.finger_count, hand.geometry.palm_center)
```

## Your data and privacy

- Camera pictures are processed in memory and never saved. Examples are JSON files of measurements, not
  pictures: see [docs/TEMPLATE_FORMAT.md](docs/TEMPLATE_FORMAT.md).
- Examples, settings and the dictionary listing stay under `data/`, which git ignores. Recent sentences and
  the language and voice you chose are kept in your browser's storage.
- The studio listens on 127.0.0.1 only, and each run uses a new random key, so other websites can't read
  the camera or press buttons.
- No microphone is used.

## Development

```bash
make check     # ruff, mypy, the no-AI audit, pytest with coverage
make test      # pytest with coverage
make audit     # only the no-AI audit
make bench     # frame rate and time per stage
```

On Windows, run `mingw32-make check` from Git Bash, or run the same tools directly:

```powershell
.\.venv\Scripts\python.exe -m pytest --cov
.\.venv\Scripts\python.exe scripts\audit_no_ai.py
```

Tests draw synthetic hands and use fixed timestamps, so they need no camera, network or graphics card.
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) explains how the parts fit together and why.
`scripts/audit_no_ai.py` fails if AI appears anywhere outside the optional letter reader, or if a cloud
service appears at all.

## Coming from an earlier version

Earlier versions used MediaPipe and scikit-learn. Old files in `models/`, `data/lexicon/` and
`data/signs/` are not read any more, except your word list (`data/signs/vocabulary.txt`), and are not
deleted. Their numbers came from a different kind of tracking, so they can't be converted: record your
examples again. See [CHANGELOG.md](CHANGELOG.md).

## Credits and license

- The letter reader was trained on [Bukva](https://github.com/ai-forever/bukva). Its weights
  (`src/handtracker/letters.npz`) have their own share-alike license: see
  [docs/AI_MODEL.md](docs/AI_MODEL.md#license-of-the-weights).
- This project started from [tejuaee/Hand-tracker](https://github.com/tejuaee/Hand-tracker) at commit
  `6751036d34bdf24b4f65f92e5bffb16b7f852ba9`. The gesture controller, camera code and hand drawing come
  from there. The original copyright notice is in [LICENSE](LICENSE) (MIT).
- The sign dictionary and its videos belong to [mnsl.mn](https://mnsl.mn/). They are not part of this
  repository or its license. Ask mnsl.mn before using them beyond personal viewing.

Contributions are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md) and the
[Code of Conduct](CODE_OF_CONDUCT.md).
