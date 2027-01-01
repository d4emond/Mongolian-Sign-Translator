# What this can and can't do

This page is about the app without AI. For the optional letter reader, see [AI_MODEL.md](AI_MODEL.md).

The app used to rely on MediaPipe, a neural network trained on a large number of hand pictures. It now uses
colour, contours and arithmetic. That makes it transparent, offline and repeatable. It also makes it
**much less capable**, and this page says where.

## Compared with the former landmark model

| | Landmark model (removed) | Now |
|---|---|---|
| What it finds | 21 learned joints per hand, with depth | The hand's outline, palm, wrist and visible fingertips |
| Finger joints | Predicted, even when partly hidden | Estimated from how much of each finger is visible |
| Folded or crossed fingers | Usually located | Not visible in an outline, so shown as folded |
| Background | Mostly irrelevant | Must differ from the hand in colour or movement |
| Skin tone and light | Handled by training data | Colour ranges, which may need calibration |
| Left and right hand | Learned | Inferred from position and history (certain only with gloves) |
| Face position | Learned face detector | A rule: a head-shaped, still, skin-coloured area high in the picture |
| Body pose | Learned | Not available |

The drawing still shows a 21-point hand, because it is easy to read. **Those points are an estimate built
from the outline, not measured joints.** The angles in the finger panel are estimates too.

## When hand detection fails

- **Skin-coloured surroundings:** wood, beige walls, cardboard, other people.
- **Uneven or coloured light**, strong shadows, and cameras that keep changing their white balance.
- **Bare forearms.** The arm joins the hand's outline and makes the wrist and the hand's direction less
  certain. Long sleeves help.
- **Hands touching each other or the face.** The outlines merge into one, so fingers and sometimes a whole
  hand are lost until they separate. Many MSL signs touch the face or the other hand.
- **Fast movement**, which blurs the outline.
- **Hands far away**, where fingers are only a few pixels wide.
- **Skin tones outside the default ranges.** Calibrate the colour in the settings, or use glove mode.

The tracker bridges short losses by predicting the movement. It can't recover what the camera didn't show.

## What an outline can't show

- Which finger is folded behind the palm, and whether the thumb lies over or under the fingers.
- Fingers pointing at the camera: they look the same as folded ones.
- Palm or back of the hand: this is inferred from the side the thumb is on and is often uncertain.
- Which fingertips touch, when they are in front of the palm.

Fingerspelling letters that differ mainly in these details will be confused with each other.

## What recognition can't do

- **Know a sign you never recorded.** There are no built-in signs.
- **Give a probability.** Distance and similarity rank your examples against one movement. A close match
  can still be wrong.
- **Read facial expression, mouth shapes or body posture.** MSL uses them for grammar and to separate
  signs.
- **Read continuous signing.** Lower your hands between signs.
- **Carry over well to other people.** Another person's hands, speed and framing differ from your
  examples. Record a session per person.

Text to sign is a word-by-word lookup. It is not a grammatical translation into MSL.

## What was measured

The results below come from this repository's own tests and benchmark. They use **drawn hands**, in good
conditions, so they show whether the geometry and matching work as designed. **They are not accuracy
figures for real people signing.** No test with signers has been done, and recognition has not been
tested on the mnsl.mn dictionary signs.

### Hand detection and tracking

Output of `python scripts/measure_vision.py` (OpenCV 5.1, Windows 11, Python 3.11):

```text
finger count, 288 drawn hands (palm radius 18-38 px at 640x360, uneven light, noise)
  hand found 288/288, count correct 95.8%, all names correct 95.8%
  0 fingers: 100%
  1 fingers: 100%
  2 fingers: 100%
  3 fingers: 96%
  4 fingers: 85%
  5 fingers: 94%
  turned  -90 deg: 92%
  turned  -45 deg: 97%
  turned  -20 deg: 92%
  turned    0 deg: 92%
  turned   20 deg: 97%
  turned   45 deg: 100%
  turned   90 deg: 100%
  turned  180 deg: 97%
  wrist error in palm radii: median 0.14, p90 0.24
  fingertip error in palm radii: median 0.05, p90 0.12
false hands on plain noisy walls: 0/60 frames
false hands on still skin-coloured furniture: first 3 s 30/30 frames, then 0/49
head: located 50/50, not mistaken for a hand 50/50, one hand beside it 50/50
lone fist without an arm read as a hand, not a head: 50/50
1280x720, no hands: median 7.2 ms, p90 8.1 ms
1280x720, one hand: median 14.3 ms, p90 15.9 ms
1280x720, two hands: median 20.4 ms, p90 22.4 ms
```

### Recognition

Output of `python scripts/measure_recognition.py` (OpenCV 5.1, Windows 11, Python 3.11):

```text
24 synthetic signs, 3 saved examples each, 10 new performances each
  static   right sign first 100.0%  in top five 100.0%  within threshold 97.0%  (n=100)
  dynamic  right sign first 100.0%  in top five 100.0%  within threshold 95.7%  (n=140)
  distance to the right sign:         median 0.077, 95th pct 0.233
  distance to the nearest wrong sign: median 0.493, 5th pct 0.336
  distance of unknown movements:      median 0.884, 5th pct 0.233
  unknown movements rejected at threshold 0.25: 91.7%  (n=120)
    threshold 0.10: known kept 65.8%, unknown rejected 100.0%
    threshold 0.15: known kept 81.7%, unknown rejected 100.0%
    threshold 0.20: known kept 90.8%, unknown rejected 100.0%
    threshold 0.25: known kept 96.2%, unknown rejected 91.7%
    threshold 0.30: known kept 97.1%, unknown rejected 82.5%
    threshold 0.40: known kept 100.0%, unknown rejected 73.3%
  matching against  100 examples: median 4.7 ms
  matching against  500 examples: median 14.0 ms
  matching against 2000 examples: median 47.0 ms
```

To check your own setup, record several examples of each sign and run `handtracker templates eval`. It
compares each of your examples with all the others.

## Getting the best out of it

1. Sit so the camera sees you from the head to the waist, with light from the front.
2. Use a plain background that isn't skin-coloured, and wear long sleeves in a different colour.
3. Turn on the mask view in the settings. Your hands should be filled, and little else.
4. Calibrate the colour if they aren't. Try glove mode if the background can't be changed.
5. Record at least five examples per sign, with small variations.
6. Limit the search to the signs you need. Choosing among 20 signs is easier than among 200.
