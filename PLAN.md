# Hand-tracker — Coding Plan

Real-time webcam hand tracking that draws a skeletal "rig" over each hand
(joints + bones, coloured per finger). The design is meant to grow into
**hand-gesture commands** later, so every part below keeps the hand data clean,
normalized and easy to reuse.

**Inspiration**
- *Anatomical landmark chart*: name each joint after its real anatomy
  (wrist, metacarpal/knuckle, proximal, intermediate, distal, tip).
- *Live rig window*: an OpenCV window with a grey palm frame and one colour per
  finger (thumb peach, index purple, middle yellow, ring green, pinky blue),
  with red knuckle dots.

**Stack**
- Python 3.11 (MediaPipe wheels lag behind the newest Python, so 3.11 is the safe pick)
- `opencv-python`: camera capture and drawing
- `mediapipe`: the **Tasks API `HandLandmarker`** (not the deprecated `mp.solutions.hands`)
- `numpy`: math on landmarks
- Later: `scikit-learn` for gesture classification, `pyautogui` or `pynput` for OS commands

---

## Section 1: Project setup

**Goal:** a project that installs cleanly and runs anywhere.

```
Hand-tracker/
├── models/hand_landmarker.task     # downloaded MediaPipe model (gitignored)
├── src/handtracker/
│   ├── __init__.py
│   ├── main.py          # entry point / app loop
│   ├── camera.py        # Section 2
│   ├── detector.py      # Section 3
│   ├── skeleton.py      # landmark names + bone topology (shared by everything)
│   ├── renderer.py      # Section 4
│   ├── hand.py          # Section 5: Hand data model, smoothing, normalization
│   ├── features.py      # Section 6
│   ├── gestures/        # Section 7 (stubbed until later)
│   └── recorder.py      # Section 8
├── data/                # recorded landmark datasets (gitignored)
├── tests/
├── requirements.txt
├── .gitignore
└── README.md
```

Tasks:
- [ ] `python3.11 -m venv .venv`, add `requirements.txt`
- [ ] Script or Makefile target to download `hand_landmarker.task` into `models/`
- [ ] `.gitignore`: `.venv/`, `models/*.task`, `data/`, `__pycache__/`
- [ ] `config.py` or a `config.yaml` (camera index, resolution, max hands, confidence thresholds, colours)
- [ ] README: setup steps, plus the macOS note that the Terminal/VS Code needs **Camera** permission
  (System Settings → Privacy & Security → Camera)

---

## Section 2: Camera capture

**Goal:** a steady stream of frames with timestamps.

- [ ] `Camera` class wrapping `cv2.VideoCapture(index)` with resolution set (start at 1280×720, fall back to 640×480)
- [ ] Mirror the frame (`cv2.flip(frame, 1)`) so it acts like a mirror
- [ ] Give each frame a monotonic timestamp in ms (MediaPipe VIDEO/LIVE_STREAM mode needs it)
- [ ] Optional: a threaded reader so slow processing never stalls capture
- [ ] Clean release on exit; a clear error message when no camera is found or permission is missing

---

## Section 3: Landmark detection

**Goal:** 21 3D landmarks per hand, every frame, plus which hand it is.

- [ ] `HandDetector` wraps `mediapipe.tasks.python.vision.HandLandmarker`
  - `running_mode=VIDEO` to start (simple, synchronous). Move to `LIVE_STREAM` with a callback if FPS needs it.
  - `num_hands=2`, with tunable `min_hand_detection_confidence`, `min_hand_presence_confidence` and `min_tracking_confidence`
- [ ] Convert BGR → RGB → `mp.Image` before calling `detect_for_video(image, timestamp_ms)`
- [ ] Return plain Python objects, not MediaPipe types (keeps the rest of the code library-independent):
  - `landmarks`: 21 × (x, y, z) normalized to the image
  - `world_landmarks`: 21 × (x, y, z) in metres, centred on the hand (the better choice for gestures)
  - `handedness`: "Left" or "Right" plus a score. MediaPipe assumes a mirrored (selfie) frame, so **swap the label when the frame is *not* mirrored.**

**`skeleton.py`**: the single source of truth for the rig topology, named after the anatomy chart:

| idx | name | idx | name |
|---|---|---|---|
| 0 | WRIST | | |
| 1 | THUMB_CMC (metacarpal base) | 2 | THUMB_MCP |
| 3 | THUMB_IP | 4 | THUMB_TIP |
| 5 | INDEX_MCP (knuckle) | 6 | INDEX_PIP (proximal) |
| 7 | INDEX_DIP (distal) | 8 | INDEX_TIP |
| 9–12 | MIDDLE_MCP / PIP / DIP / TIP | 13–16 | RING_MCP / PIP / DIP / TIP |
| 17–20 | PINKY_MCP / PIP / DIP / TIP | | |

- `FINGERS = {"thumb": [1,2,3,4], "index": [5,6,7,8], ...}`
- `PALM_BONES = [(0,1), (0,5), (5,9), (9,13), (13,17), (0,17)]`
- `FINGER_BONES`: consecutive pairs inside each finger

---

## Section 4: Rig rendering

**Goal:** the overlay from the inspo window, readable and good-looking.

- [ ] Palm frame in grey, each finger chain in its own colour, joints as filled circles
- [ ] Knuckle (MCP) and wrist joints in red, as in the reference
- [ ] Line thickness and joint radius scale with hand size on screen (using palm width), so distant hands stay readable
- [ ] Use the z depth for a subtle effect: closer joints drawn slightly bigger
- [ ] Label near the wrist: `Left 0.98` / `Right 0.95`
- [ ] HUD: FPS, number of hands, current gesture (empty until Section 7)
- [ ] Debug toggles on keys: `L` landmark index numbers, `B` bounding box, `M` mirror on/off, `Q`/`Esc` quit
- [ ] Stretch: a small 3D side view of `world_landmarks` (rotating rig) in a corner or a second window

---

## Section 5: Hand data model, smoothing and normalization  *(the gesture foundation)*

**Goal:** one clean `Hand` object that every later feature reads from.

```python
@dataclass
class Hand:
    id: int                  # stable track id across frames
    handedness: str          # "Left" | "Right"
    score: float
    image_pts: np.ndarray    # (21, 3) normalized image coords
    world_pts: np.ndarray    # (21, 3) metres
    timestamp_ms: int
```

- [ ] **Tracking IDs**: match hands between frames by nearest wrist position, so "hand #1" stays hand #1
- [ ] **Smoothing**: a One Euro filter per landmark coordinate. It removes jitter when the hand is still and stays responsive when it moves fast. Expose `min_cutoff` and `beta` in config.
- [ ] **Normalization** (for gestures):
  1. translate so WRIST = origin
  2. scale by palm size (distance WRIST → MIDDLE_MCP)
  3. rotate into a canonical palm frame (x = index_mcp→pinky_mcp, y = wrist→middle_mcp)
  4. mirror left hands into right-hand space, so one model covers both
- [ ] **History buffer**: a ring buffer of the last ~30 frames per hand id (needed for swipes and other motion gestures)

---

## Section 6: Feature extraction

**Goal:** turn raw points into numbers that describe a pose.

- [ ] Joint flexion angles: angle at each MCP, PIP and DIP (15 angles)
- [ ] Finger state per finger: `extended` / `curled` / `half` (from angles; the thumb gets its own rule)
- [ ] Fingertip distances: thumb tip ↔ every other tip (pinch detection)
- [ ] Palm normal vector: facing camera, facing away, or sideways
- [ ] Palm velocity and direction from the history buffer
- [ ] `features.vector(hand) -> np.ndarray`: one fixed-length vector (normalized coords + angles) for ML later

---

## Section 7: Gesture commands  *(build later; leave the interfaces now)*

**Goal:** plug gestures in without touching tracking code.

- [ ] `Gesture` base interface: `update(hand, features) -> GestureEvent | None`
- [ ] **Static poses, rule-based first**: open palm, fist, point, peace/V, thumbs up, pinch, OK
- [ ] **Dynamic gestures** from the history buffer: swipe left/right/up/down, pinch-drag, circle
- [ ] **Debounce state machine**: a pose must hold for N frames (~150 ms) to fire, then a cooldown, so commands don't spam
- [ ] **Learned classifier**: train kNN or a small MLP on `features.vector()` using data from Section 8; swap it in for the rules
- [ ] **Command dispatcher**: map `GestureEvent` → action through a config file, e.g.
  ```yaml
  swipe_right: { action: key, keys: [ctrl, right] }
  pinch:       { action: click }
  fist_hold:   { action: shell, cmd: "say paused" }
  ```
- [ ] An event bus (simple callbacks) so other apps or WebSocket clients can subscribe to gesture events

---

## Section 8: Data recorder

**Goal:** collect labelled samples now, so training gestures later is easy.

- [ ] Recording mode: press a number key to choose a label, hold `R` to record frames
- [ ] Save rows to `data/<label>.csv`: timestamp, handedness, 63 normalized coords, feature vector
- [ ] Sequence recording for dynamic gestures (save whole windows of frames)
- [ ] A small script that shows how many samples each label has

---

## Section 9: Testing and performance

- [ ] Unit tests: angle math, normalization (rotate or scale a known hand and expect identical output), One Euro filter, finger-state rules using fixture landmark arrays
- [ ] Record a short test video, then run the pipeline on the file for repeatable checks
- [ ] Performance target: **30+ FPS at 720p** on the Mac. Profile detect vs. render time; drop to 640×480 or switch to LIVE_STREAM mode if it falls short.
- [ ] Edge cases to check: hands leaving or entering the frame, two hands crossing, low light, partially hidden fingers

---

## Milestones

| # | Deliverable | Sections | Status |
|---|---|---|---|
| M1 | Webcam window opens, mirrored, with FPS counter | 1, 2 | built |
| M2 | Coloured 21-point rig drawn on both hands with Left/Right labels | 3, 4 | built |
| M3 | Smooth, stable rig, plus normalized `Hand` objects and features | 5, 6 | built |
| M4 | Recorder working; first labelled dataset | 8 | recorder built; dataset needs recording |
| M5 | Rule-based gestures fire on-screen events | 7 | built |
| M6 | Trained classifier and gestures driving real OS commands | 7, 9 | built; commands untested live |

Notes from building M1–M3:
- Runs on the system Python 3.9 (MediaPipe 1.2.3 still ships wheels for it), so 3.11 isn't required.
- Not built yet: the threaded camera reader and the 3D side view (both optional).
- Finger thresholds were tuned on one real hand photo: a relaxed open hand bends 45–73° in total, so "extended" is < 90° and "curled" is > 160°. Re-tune with recorded data in M4.
- Speed: about 47 ms per frame for detection on CPU (~21 FPS), below the 30 FPS target. (Fixed in M6, see below.)

Notes from building M4–M6:
- Speed fix: the slowness came from `max_hands=2` with one hand in view, which makes MediaPipe re-run palm detection every frame. Resolution made no difference. The detector now tracks with a 1-hand model and scans for a second hand every 10 frames: about 12 ms per frame with one hand in view. Two hands in view still cost about 40 ms (not measured on a real two-hand image yet).
- Recorder: `R` toggles recording rather than "hold R", because OpenCV can't detect a key being held down.
- Commands start disarmed; `C` arms them. Bindings live in `gestures.yaml`.
- Not built: circle and pinch-drag gestures, a WebSocket event feed, and a classifier for recorded sequences (swipes are rule-based; sequences are recorded for later).
- Not yet verified on a live webcam: the full app loop, pynput key sending (needs Accessibility permission), and the trained model on real recorded data. Tests cover these pieces with synthetic hands and a fake key sender, plus one real photo run end to end.

Notes from finishing Sections 1–9:
- Section 2: background capture thread (`ThreadedCamera`), on by default. Live on the FaceTime camera: 29.4 FPS vs 24.3 without it. The 30 FPS camera is now the limit, so the 30+ FPS target is met as far as a 30 FPS camera allows.
- Section 2: picks the first camera with a real picture (an iPhone Continuity Camera can open but send only black frames), `N` switches camera, and on-screen warnings appear for a black picture or low light.
- Section 4: 3D side view (`W`) and per-stage timing panel (`P`).
- Section 9: `pipeline.py` is shared by the app, `replay` (video regression against expected JSON), and `bench` (headless timings). `record_clip` records fixtures. The tracker prefers matching the same Left/Right label, so crossing hands keep their IDs.
- Waiting on you: record at least one clip into `tests/fixtures/`. Until then the replay regression test is skipped.
- Saved for the commands session: Section 7's pinch-drag and circle gestures, and the WebSocket event feed.
