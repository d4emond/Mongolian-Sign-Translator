# Sign example format

Every example you record is one UTF-8 JSON file on your computer:

```
data/templates/<session>/<label>/<id>.json
data/templates/vocabulary.txt            words you added, one per line
```

- `session` groups recordings, for example `day1`: 1–40 letters, digits, `-` or `_`.
- `label` is the Mongolian word: up to 64 letters, digits, spaces or hyphens. The label `background`
  marks movement that is not a sign. A movement closer to a `background` example than to any sign is
  rejected.
- `id` is 12 hexadecimal characters.

Nothing is trained from these files. Recognition compares a new movement with each of them. Deleting a
file removes that example. Files that are damaged or come from an incompatible version are skipped with
a message in the log, and never deleted.

## Fields

| Field | Type | Meaning |
|---|---|---|
| `format` | string | Always `"msl-template"` |
| `version` | integer | File layout version, now `1` |
| `feature_version` | integer | Version of the columns below, now `3`. Other versions are not comparable |
| `id`, `label`, `session` | string | As above |
| `entry_id` | integer or null | mnsl.mn dictionary entry the example belongs to |
| `source` | string | `recorded`, `guided` (guided recording) or `correction` (you corrected a result) |
| `created` | string | UTC time, ISO 8601 |
| `fps` | number | Frames per second of the recording |
| `aspect` | number | Frame width / height |
| `frames` | array of rows | One row of 77 numbers per frame, rounded to 4 decimals |
| `rig` | array or null | Optional points per frame, used only to play the example back, never to match |

No picture or video is stored.

## Columns of `frames`

Columns 0–36 describe the left hand, 37–73 the right hand (same order, add 37), 74–76 both hands.
A hand that is absent has zeros. "Head width" is the width of the located head, so positions do not
depend on camera distance.

| Left | Right | Group | Meaning | Weight |
|---|---|---|---|---|
| 0 | 37 | presence | 1 present, 0 absent | 3.0 |
| 1–2 | 38–39 | position | Palm centre from the head centre in head widths (x right, y down), limited to ±6 | 1.0 |
| 3–7 | 40–44 | extension | Thumb, index, middle, ring, pinky: 0 folded or hidden, 1 full visible length | 0.35 |
| 8–12 | 45–49 | bend | Same fingers: estimated joint bend / full bend (110° thumb, 230° others) | 0.1 |
| 13 | 50 | count | Visible fingers / 5 | 1.0 |
| 14–15 | 51–52 | direction | Unit vector from wrist to palm on screen | 0.35 |
| 16 | 53 | facing | −1 palm to the camera, 1 palm away (estimate) | 0.05 |
| 17–18 | 54–55 | shape | Outline area / convex hull area; long side / short side / 3 | 0.5 |
| 19–34 | 56–71 | outline | Distance from palm centre to outline in 16 directions, clockwise from `direction`, in palm radii / 3 | 0.25 |
| 35–36 | 72–73 | velocity | Wrist speed (x, y) in head widths per second / 8, limited to ±1 | 1.0 |

| Columns | Meaning | Weight |
|---|---|---|
| 74–75 | Right palm minus left palm (x, y), in head widths | 0.15 |
| 76 | Distance between the palms, in head widths | 0.15 |

The weights are fixed numbers in `src/handtracker/recognition/features.py`.

## How two movements are compared

1. If fewer than a quarter of the frames show two hands, the sign counts as one-handed and the
   left/right label is ignored, because an outline alone often cannot tell them apart.
2. Light smoothing (1‑2‑1), then resampling to 24 steps.
3. Banded dynamic time warping over the weighted squared differences. The result is the average
   difference per frame: 0 means identical.
4. The closest example of each sign gives that sign's distance. Signs are ranked by distance.
5. A sign further away than the threshold (default 0.25) is rejected.

The *similarity* shown on screen is `exp(-distance / 0.25)`. It only rescales the distance for a bar. It
is not a probability that the sign is right.

## Measured behaviour and limits

`python scripts/measure_recognition.py` tests the matcher on synthetic hands with random speed,
position and noise. These figures describe the matching only, not real camera input. For your own
signing run `handtracker templates eval`, which tests each of your examples against the others.

Signs that differ only by a small movement, by finger positions hidden behind the palm, or by facial
expression come out close to each other or identical. Record more examples, or limit the search scope.
