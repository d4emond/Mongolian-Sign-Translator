# Architecture

The app turns camera frames into measurements and compares them with examples you recorded. Every step is
fixed image processing or arithmetic, so the same frames always give the same result. Nothing here is
trained. The one exception is the optional letter reader, which replaces these steps while it is active: see
[AI_MODEL.md](AI_MODEL.md).

```mermaid
flowchart LR
    CAM[camera.py<br/>newest frame,<br/>rising timestamps] --> SEG[vision/segmentation.py<br/>shrink and blur, colour ranges,<br/>running-average background]
    SEG --> HEAD[vision/head.py<br/>head by rules]
    SEG --> CON[vision/contours.py<br/>palm, wrist, fingers,<br/>valleys, outline profile]
    CON --> RIG[vision/rig.py<br/>estimated 21-point hand]
    HEAD --> DET[detector.py]
    RIG --> DET
    DET --> TRK[hand.py<br/>IDs, left/right, smoothing,<br/>brief losses]
    TRK --> FEA[features.py<br/>finger states, palm]
    FEA --> GES[gestures/<br/>controller events]
    FEA --> REC[recognition/features.py<br/>one vector per frame]
    REC --> CUT[recognition/segmenter.py<br/>one movement]
    CUT --> DTW[recognition/dtw.py, matcher.py<br/>distance to every example]
    STORE[(recognition/templates.py<br/>your examples, JSON)] --> DTW
    DTW --> STU[studio/<br/>local web page]
    DIC[(mnsl.py<br/>dictionary listing)] --> STU
```

`pipeline.py` joins the steps up to `features.py`. The studio, the desktop window, the controller, video
replay and the benchmark all use it, so they behave the same way.

## From picture to hand

1. **Prepare.** The frame is shrunk to 480 pixels wide and blurred slightly.
2. **Find skin.** A pixel must fall inside fixed ranges in two colour spaces, HSV and YCrCb. The
   sensitivity setting widens or narrows the ranges, and calibration sets them from your own hand. In glove
   mode, each glove's colour is used instead.
3. **Remove the background.** A running average of the scene removes skin-coloured things that don't
   move. It is not updated underneath a hand or head, so a still hand doesn't fade into the background.
4. **Clean up.** Median filter, morphological opening and closing, small holes filled, connected
   components of a plausible size kept.
5. **Set the head aside.** A head is a skin-coloured area high in the picture that fits an upright
   ellipse and either has dark spots where eyes are or stays still. If it is covered, its last position is
   used for a while, then an assumed one. Sign positions are measured from it, in head widths.
6. **Measure the hand.** The palm is the largest circle inside the outline (distance transform). A forearm
   is cut off where the outline is narrowest. What still sticks out of the palm is fingers, and their names
   are the assignment that best fits typical directions and lengths. Convexity defects give the valleys
   between fingers. The outline's distance from the palm centre in 16 directions describes its shape.
7. **Estimate a rig.** A silhouette shows no joints and no depth. For drawing and for the gesture
   controller, a 21-point hand is filled in from fixed hand proportions: visible fingers run to the measured
   tip, and shortened ones are bent by the amount that explains their length. **These points are an
   estimate.** `HandGeometry` holds what was actually measured.

## Following hands over time

`hand.py` pairs each detection with the track whose predicted position is nearest, with small penalties
for a different side or outline. It smooths positions with a One Euro filter.

- **Left or right.** An outline doesn't show which hand it is. The detector takes the side from the glove
  colour if there is one, then from where that hand was a moment ago, then from the side of the body it
  is on. The tracker keeps the majority of the last 15 frames, and two hands never share a side.
- **Short losses.** For 150 ms a lost hand is carried on by optical flow (Lucas-Kanade), or by its last
  velocity, and is marked `coasting`. After 300 ms it is forgotten.

## From movement to sign

1. **Describe each frame** (`recognition/features.py`). Per hand: presence, palm position from the head,
   finger extension and bend, finger count, palm direction and facing, solidity and elongation, the
   16-direction outline profile, and velocity. For both hands: their offset and distance. Lengths are
   relative, so distance from the camera and picture size cancel out.
2. **Cut out one movement** (`segmenter.py`). It starts when a hand rises into signing space and ends when
   the hands have been down or gone for 300 ms.
3. **Compare** (`dtw.py`). Movements are resampled to 24 steps and compared by dynamic time warping, which
   allows for signing faster or slower. The result is an average weighted distance per frame. The
   weights are set by hand and written in the code.
4. **Rank and decide** (`matcher.py`). Signs are ranked by their closest example. A sign is *accepted* if its
   distance is within the threshold and below that of any `background` example (movement that isn't a
   sign). It is added to the text by itself only if the runner-up is also clearly further away. Everything
   else is left to you.

`similarity` is `exp(-distance / 0.5)`. It only scales a bar on the screen and is **not a probability**.

**Examples instead of training.** Recording writes one JSON file per movement
([format](TEMPLATE_FORMAT.md)). Matching reads those files. Adding or deleting one takes effect at once,
and nothing else changes: there are no weights to fit and no step that could be called training.

## Dictionary and text

`mnsl.py` keeps a local copy of the mnsl.mn listing (titles and links) and turns text into signs with
rules: phrase lookup, suffix stripping, number composition by decimal place and fingerspelling. Dictionary
videos are only played. They are never analysed, and recognition never uses them.

## The studio

`studio/app.py` runs the camera loop. `studio/server.py` serves one page on 127.0.0.1 using only the Python
standard library. Requests need the right host name and a random key made for each run. The page loads
nothing from other sites except dictionary videos, which are off in offline mode. Settings live in
`data/settings.json`.

Speech output uses the browser's voices, but only those marked `localService`, meaning they are installed
on the computer. The others send the text to a server, so the page leaves them out.

## Decisions

**Why no Haar cascades, HOG people detector or `cv2.dnn`?** They look like ordinary OpenCV functions, but
each needs a detector trained on thousands of pictures. Using one would replace one learned model with
another.

**Why no k-means, MOG2 or KNN background subtraction?** They fit a statistical model to the data. A running
average does the job here and can be explained in one sentence.

**Why OpenCV 5.1 or newer?** The 4.x packages bundled trained cascade files. The `opencv-python` 5.1.0.95
package for Windows was checked: it contains no Haar cascade files, no `cv2.ml`, no `CascadeClassifier` and
no `HOGDescriptor`. It still contains the code of the `cv2.dnn` module (and `FaceDetectorYN` and
`FaceRecognizerSF`, which run on it), but no model files. This app never uses them, and the audit fails
if it ever does.

**Why keep a 21-point hand if it is only an estimate?** People read a drawn hand at a glance, and the gesture
rules already worked on those points. Recognition relies mainly on the measured outline. The estimated
bends and palm facing carry the lowest weights.

**Why dynamic time warping?** It compares two sequences directly and needs no training. Its distance can be
traced frame by frame when a match looks wrong.

**Why are the videos not used as examples?** The dictionary gives no permission for that, and one recording
by another person in another setting is a poor reference for this method.

## Proof that AI stays optional

`python scripts/audit_no_ai.py` (or `make audit`, also run by CI and by the tests) checks:

(The files of the optional letter reader are listed in `OPTIONAL_AI`, with what each may use.)

- the source, for AI and machine-learning packages, OpenCV's learned functions, cloud services, browser speech
  recognition, microphone use and outside fonts or scripts;
- the project and the installed OpenCV package, for trained-model files;
- the full dependency tree;
- which packages are really loaded after importing every module of the app.

`tests/test_no_ai.py` also plants violations to prove that the audit notices them.
