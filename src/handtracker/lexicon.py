"""Recognize any mnsl.mn dictionary sign by comparing your movement with the dictionary videos.

`handtracker lexicon build` downloads every dictionary video once (into data/mnsl/videos),
runs the same hand and face tracking the studio uses, and keeps one movement template per sign
in models/mnsl-lexicon.npz. The videos and templates stay on this computer.

Live, `Segmenter` cuts your signing into signs: a sign starts when a hand rises into signing
space and ends when your hands drop or leave the frame for a moment. `Lexicon.match` compares
the sign with every template using dynamic time warping and returns the closest signs.

The build caches the raw tracking (every landmark of both hands and the face box, per frame) in
data/mnsl/tracks, so the features can be changed and the templates rebuilt without tracking
the videos again.

Each frame is described per hand (two slots, by tracker hand label):
  presence, wrist position relative to the face (in face widths), index tip relative to the
  wrist, 15 finger joint angles, fingertip contact and spread distances, palm normal and
  pointing direction.
Positions are measured from the face so they don't depend on camera distance or framing.

One template per sign, recorded by another signer, means many mistakes: treat the result as
ranked suggestions. Picking the right suggestion in the studio saves your movement as a
personal template for that sign, which then counts for more than the dictionary one.
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import random
import time
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import numpy as np

from . import mnsl
from . import skeleton as sk

if TYPE_CHECKING:
    from .detector import DetectedFace, DetectedPose
    from .pipeline import FrameResult

FEATURE_VERSION = 2
TRACK_VERSION = 2
SLOTS = ("Left", "Right")  # tracker hand labels; build and live use the same assignment
# Within a slot: presence, wrist x/y, index tip x/y, 15 angles, 7 contacts, palm normal, direction.
SLOT_WIDTH = 1 + 2 + 2 + 15 + 7 + 3 + 3
WIDTH = 2 * SLOT_WIDTH
_PRESENT, _WRIST, _TIP, _ANGLES, _CONTACT, _NORMAL, _DIRECTION = 0, 1, 3, 5, 20, 27, 30
# Raw tracking per frame: face (present, centre x, centre y, width), then per slot
# (present, 21 image points, 21 world points), then the body (present, 33 x/y/visibility).
RAW_SLOT = 1 + 63 + 63
RAW_BODY = 4 + 2 * RAW_SLOT
RAW_WIDTH = RAW_BODY + 1 + 33 * 3
STEPS = 20  # every sign is resampled to this many steps before matching
BAND = 5  # dynamic time warping may stretch time by up to this many steps
REST_BELOW = 3.5  # a wrist this many face widths below the face centre is resting
GAP_MS = 300  # hands down or gone this long ends a sign
MIN_FRAMES = 6
MAX_MS = 5000
FACE_HOLD_MS = 1500  # reuse the last face this long when detection drops out
PERSONAL_BONUS = 0.8  # your own examples count as this fraction of their distance
FRAME_MARGIN = 0.15  # a hand this close to the bottom edge is often not detected
MIN_VISIBLE_FRAMES = 3
TAU = 1.0  # cost scale for the displayed similarity

VIDEOS = Path("data/mnsl/videos")
TRACKS = Path("data/mnsl/tracks")
PERSONAL = Path("data/lexicon")
LEXICON = Path("models/mnsl-lexicon.npz")


GROUP_WEIGHTS = {
    "present": 3.0,
    "wrist": 0.5,
    "tip": 0.8,
    "angles": 0.12,
    "contact": 0.3,
    "normal": 0.6,
    "direction": 0.6,
}
_GROUPS = {
    "present": (_PRESENT, 1),
    "wrist": (_WRIST, 2),
    "tip": (_TIP, 2),
    "angles": (_ANGLES, 15),
    "contact": (_CONTACT, 7),
    "normal": (_NORMAL, 3),
    "direction": (_DIRECTION, 3),
}


def make_weights(groups: dict[str, float] | None = None) -> np.ndarray:
    """Per-column weights for both slots from per-group weights."""
    groups = {**GROUP_WEIGHTS, **(groups or {})}
    slot = np.zeros(SLOT_WIDTH)
    for name, (start, size) in _GROUPS.items():
        slot[start : start + size] = groups[name]
    return np.tile(slot, 2)


WEIGHTS = make_weights()


# ---------------------------------------------------------------- per-frame features


def raw_frame(result: FrameResult, face: DetectedFace | None, pose: DetectedPose | None = None) -> np.ndarray:
    """Raw tracking of one frame in a fixed layout (see RAW_WIDTH)."""
    out = np.zeros(RAW_WIDTH)
    if face is not None:
        out[:4] = [1.0, face.center[0], face.center[1], face.width]
    if pose is not None:
        out[RAW_BODY] = 1.0
        out[RAW_BODY + 1 :] = pose.landmarks.ravel()
    hands = sorted(result.hands, key=lambda h: h.image_pts[sk.WRIST, 0])[:2]
    labels = [h.handedness for h in hands]
    if len(hands) == 2 and labels[0] == labels[1]:
        labels = list(SLOTS)  # ambiguous labels: the hand further left in the image takes slot 0
    for hand, label in zip(hands, labels, strict=True):
        if label not in SLOTS:
            continue
        base = 4 + SLOTS.index(label) * RAW_SLOT
        out[base] = 1.0
        out[base + 1 : base + 64] = hand.image_pts.ravel()
        out[base + 64 : base + 127] = hand.world_pts.ravel()
    return out


def _hand_slot(
    image: np.ndarray, world: np.ndarray, right: bool, face: np.ndarray, aspect: float
) -> np.ndarray:
    from .features import flexion_angles, palm_normal

    fw = max(face[3] * aspect, 1e-6)
    fx, fy = face[1] * aspect, face[2]
    wx, wy = image[sk.WRIST, 0] * aspect, image[sk.WRIST, 1]
    tx, ty = image[sk.INDEX_TIP, 0] * aspect, image[sk.INDEX_TIP, 1]
    palm = float(np.linalg.norm(world[sk.MIDDLE_MCP] - world[sk.WRIST])) or 1.0
    tips = world[sk.FINGERTIPS]
    contact = (
        np.r_[
            np.linalg.norm(tips[1:] - tips[0], axis=1),  # thumb to each fingertip
            np.linalg.norm(np.diff(tips[1:], axis=0), axis=1),  # spread between neighbouring fingers
        ]
        / palm
    )
    direction = world[sk.MIDDLE_MCP] - world[sk.WRIST]
    direction = direction / (np.linalg.norm(direction) or 1.0)
    return np.asarray(
        np.r_[
            1.0,
            np.clip([(wx - fx) / fw, (wy - fy) / fw], -6, 6),
            np.clip([(tx - wx) / fw, (ty - wy) / fw], -3, 3),
            flexion_angles(world) / 90.0,
            np.clip(contact, 0, 3),
            palm_normal(world, right),
            direction,
        ]
    )


def vector_from_raw(row: np.ndarray, aspect: float) -> np.ndarray | None:
    """Features of one raw frame, or None when no face is known or no hand is in signing space."""
    if row[0] < 0.5:
        return None
    out = np.zeros(WIDTH)
    active = False
    for slot in range(2):
        base = 4 + slot * RAW_SLOT
        if row[base] < 0.5:
            continue
        image = row[base + 1 : base + 64].reshape(21, 3)
        world = row[base + 64 : base + 127].reshape(21, 3)
        vector = _hand_slot(image, world, slot == 1, row[:4], aspect)
        if vector[_WRIST + 1] > REST_BELOW:
            continue  # a resting hand doesn't take part in the sign
        out[slot * SLOT_WIDTH : (slot + 1) * SLOT_WIDTH] = vector
        active = True
    return out if active else None


def frame_vector(result: FrameResult, face: DetectedFace | None, aspect: float) -> np.ndarray | None:
    """Features of one live frame (same path as the build: raw tracking, then features)."""
    return vector_from_raw(raw_frame(result, face), aspect) if face is not None else None


def vectors_from_track(track: np.ndarray, aspect: float, fps: float) -> np.ndarray:
    """Active-frame features of a whole tracked video, holding the face briefly like `FaceMemory`."""
    rows = []
    face = None
    seen = -1e9
    for index, raw in enumerate(np.asarray(track, dtype=np.float64)):
        ts = index * 1000.0 / fps
        if raw[0] > 0.5:
            face, seen = raw[:4].copy(), ts
        elif face is not None and ts - seen > FACE_HOLD_MS:
            face = None
        if face is None:
            continue
        row = raw.copy()
        row[:4] = face
        vector = vector_from_raw(row, aspect)
        if vector is not None:
            rows.append(vector)
    return np.asarray(rows, dtype=np.float64).reshape(-1, WIDTH)


class FaceMemory:
    """The last detected face, kept briefly so a missed detection doesn't break a sign."""

    def __init__(self, hold_ms: int = FACE_HOLD_MS) -> None:
        self.hold_ms = hold_ms
        self.face: DetectedFace | None = None
        self.seen_ms = -(10**9)

    def update(self, ts: int, face: DetectedFace | None) -> DetectedFace | None:
        if face is not None:
            self.face, self.seen_ms = face, ts
        elif ts - self.seen_ms > self.hold_ms:
            self.face = None
        return self.face


_X_COLUMNS = (_WRIST, _TIP, _NORMAL, _DIRECTION)  # horizontal components flip in a mirror image


def mirror(frames: np.ndarray) -> np.ndarray:
    """Left-right mirror image of frame vectors, so a left-handed signer matches right-handed templates.

    Mirroring swaps which hand is which and flips every horizontal component. Joint angles stay.
    """
    out = np.array(frames, dtype=np.float64, copy=True)
    first = out[..., :SLOT_WIDTH].copy()
    out[..., :SLOT_WIDTH] = out[..., SLOT_WIDTH:]
    out[..., SLOT_WIDTH:] = first
    for base in (0, SLOT_WIDTH):
        for column in _X_COLUMNS:
            out[..., base + column] *= -1
    return out


def resample(frames: np.ndarray, steps: int = STEPS) -> np.ndarray:
    """(M, D) -> (steps, D) by linear interpolation over time."""
    frames = np.asarray(frames, dtype=np.float64)
    if len(frames) == 1:
        return np.repeat(frames, steps, axis=0)
    position = np.linspace(0, len(frames) - 1, steps)
    lower = np.floor(position).astype(int)
    upper = np.minimum(lower + 1, len(frames) - 1)
    frac = (position - lower)[:, None]
    return np.asarray(frames[lower] * (1 - frac) + frames[upper] * frac)


def crop_frames(frames: np.ndarray, below: float) -> np.ndarray:
    """What a camera that sees `below` face widths under the face would have seen of a sign.

    Hands lower than that are out of view (their slot is emptied); frames left with no
    hand are dropped, as the live segmenter would never have seen them.
    """
    out = np.array(frames, dtype=np.float64, copy=True)
    for base in (0, SLOT_WIDTH):
        hidden = (out[:, base] > 0.5) & (out[:, base + 2] > below)
        out[hidden, base : base + SLOT_WIDTH] = 0
    keep = (out[:, 0] > 0.5) | (out[:, SLOT_WIDTH] > 0.5)
    return np.asarray(out[keep])


class Segmenter:
    """Cuts a stream of frame vectors into signs."""

    def __init__(self, gap_ms: int = GAP_MS, min_frames: int = MIN_FRAMES, max_ms: int = MAX_MS) -> None:
        self.gap_ms, self.min_frames, self.max_ms = gap_ms, min_frames, max_ms
        self.frames: list[np.ndarray] = []
        self.start_ms = 0
        self.last_active_ms = 0

    @property
    def capturing(self) -> bool:
        return bool(self.frames)

    def update(self, ts: int, vector: np.ndarray | None) -> np.ndarray | None:
        if vector is not None:
            if not self.frames:
                self.start_ms = ts
            self.frames.append(vector)
            self.last_active_ms = ts
            if ts - self.start_ms >= self.max_ms:
                return self._finish()
            return None
        if self.frames and ts - self.last_active_ms >= self.gap_ms:
            return self._finish()
        return None

    def _finish(self) -> np.ndarray | None:
        frames, self.frames = self.frames, []
        return np.stack(frames) if len(frames) >= self.min_frames else None


# ---------------------------------------------------------------- matching


def dtw_costs(query: np.ndarray, templates: np.ndarray, band: int = BAND) -> np.ndarray:
    """Banded DTW cost between one (N, D) query and (K, N, D) templates, per template."""
    w = np.sqrt(WEIGHTS[: query.shape[1]])
    q = query * w
    t = templates * w
    k, n, d = t.shape
    cross = (t.reshape(k * n, d) @ q.T).reshape(k, n, n)  # [k, j, i]
    dist = (q**2).sum(1)[None, None, :] + (t**2).sum(2)[:, :, None] - 2 * cross
    dist = np.maximum(dist.transpose(0, 2, 1), 0)  # [k, i, j]
    acc = np.full((k, n + 1, n + 1), np.inf)
    acc[:, 0, 0] = 0
    for i in range(1, n + 1):
        for j in range(max(1, i - band), min(n, i + band) + 1):
            best = np.minimum(np.minimum(acc[:, i - 1, j], acc[:, i, j - 1]), acc[:, i - 1, j - 1])
            acc[:, i, j] = dist[:, i - 1, j - 1] + best
    return np.asarray(acc[:, n, n] / (2 * n))


@dataclass
class Candidate:
    id: int
    label: str
    title: str
    video: str
    page: str
    kind: str
    cost: float
    score: float
    personal: bool

    def to_json(self) -> dict[str, Any]:
        return {**self.__dict__, "cost": round(self.cost, 4), "score": round(self.score, 3)}


@dataclass
class Lexicon:
    templates: np.ndarray  # (K, STEPS, WIDTH)
    ids: np.ndarray  # (K,) dictionary entry ids
    labels: np.ndarray
    titles: np.ndarray
    videos: np.ndarray
    pages: np.ndarray
    kinds: np.ndarray
    personal: np.ndarray  # (K,) bool
    # Raw active frames of the dictionary rows, concatenated, for re-cropping to a camera's view.
    raw_frames: np.ndarray | None = None
    raw_offsets: np.ndarray | None = None  # (dictionary rows + 1,)
    visible: np.ndarray | None = None  # (K,) bool: can this sign be seen with the current framing
    framing: float | None = None  # face widths below the face the templates are cropped to

    def __post_init__(self) -> None:
        if self.visible is None:
            self.visible = np.ones(len(self.ids), dtype=bool)

    def __len__(self) -> int:
        return len(self.ids)

    @property
    def signs(self) -> int:
        return len(set(self.ids[~self.personal].tolist()))

    @property
    def personal_count(self) -> int:
        return int(self.personal.sum())

    @property
    def visible_signs(self) -> int:
        assert self.visible is not None
        return len(set(self.ids[self.visible & ~self.personal].tolist()))

    @property
    def can_crop(self) -> bool:
        return self.raw_frames is not None and self.raw_offsets is not None

    def fit_framing(self, below: float) -> int:
        """Re-crop dictionary templates to a camera that sees `below` face widths under the face.

        Returns how many dictionary signs remain visible.
        """
        if self.raw_frames is None or self.raw_offsets is None:
            return self.visible_signs
        assert self.visible is not None
        limit = min(below, REST_BELOW) - FRAME_MARGIN
        templates = self.templates.copy()
        visible = self.visible.copy()
        for row in range(len(self.raw_offsets) - 1):
            frames = crop_frames(self.raw_frames[self.raw_offsets[row] : self.raw_offsets[row + 1]], limit)
            visible[row] = len(frames) >= MIN_VISIBLE_FRAMES
            if visible[row]:
                templates[row] = resample(frames)
        self.templates, self.visible, self.framing = templates, visible, below
        return self.visible_signs

    def similarity(self, segment: np.ndarray, entry_id: int) -> float:
        """How close a performance is to one sign's dictionary template (0..1)."""
        row = self.row_of(entry_id)
        if row is None:
            return 0.0
        cost = float(dtw_costs(resample(segment), self.templates[row : row + 1])[0])
        return float(np.exp(-cost / TAU))

    def match(self, segment: np.ndarray, top: int = 5, allowed: np.ndarray | None = None) -> list[Candidate]:
        """Closest signs, one guess per sign. `allowed` limits the search to these entry ids."""
        assert self.visible is not None
        query = resample(segment)
        costs = dtw_costs(query, self.templates)
        costs = np.where(self.personal, costs * PERSONAL_BONUS, costs)
        mask = self.visible.copy()
        if allowed is not None:
            mask &= np.isin(self.ids, allowed)
        costs = np.where(mask, costs, np.inf)
        best: dict[int, int] = {}
        for index in np.argsort(costs):
            if not np.isfinite(costs[index]):
                break
            entry = int(self.ids[index])
            if entry not in best:
                best[entry] = int(index)
            if len(best) >= top:
                break
        out = []
        for entry, index in best.items():
            cost = float(costs[index])
            out.append(
                Candidate(
                    entry,
                    str(self.labels[index]),
                    str(self.titles[index]),
                    str(self.videos[index]),
                    str(self.pages[index]),
                    str(self.kinds[index]),
                    cost,
                    float(np.exp(-cost / TAU)),
                    bool(self.personal[index]),
                )
            )
        return out

    def add(self, template: np.ndarray, like: int, personal: bool = True) -> None:
        """Append a template that copies the metadata of row `like`."""
        self.templates = np.concatenate([self.templates, template[None].astype(self.templates.dtype)])
        for name in ("ids", "labels", "titles", "videos", "pages", "kinds"):
            column = getattr(self, name)
            setattr(self, name, np.concatenate([column, column[like : like + 1]]))
        self.personal = np.concatenate([self.personal, [personal]])
        assert self.visible is not None
        self.visible = np.concatenate([self.visible, [True]])

    def row_of(self, entry_id: int) -> int | None:
        rows = np.flatnonzero((self.ids == entry_id) & ~self.personal)
        return int(rows[0]) if len(rows) else None

    def save(self, path: Path = LEXICON) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{uuid4().hex}.npz")
        keep = ~self.personal
        arrays: dict[str, Any] = {}
        if self.raw_frames is not None and self.raw_offsets is not None:
            arrays = {"raw_frames": self.raw_frames.astype(np.float32), "raw_offsets": self.raw_offsets}
        np.savez_compressed(
            tmp,
            **arrays,
            version=FEATURE_VERSION,
            templates=self.templates[keep].astype(np.float32),
            ids=self.ids[keep],
            labels=self.labels[keep],
            titles=self.titles[keep],
            videos=self.videos[keep],
            pages=self.pages[keep],
            kinds=self.kinds[keep],
        )
        tmp.replace(path)
        return path

    @classmethod
    def load(cls, path: Path = LEXICON, personal_root: Path | None = PERSONAL) -> Lexicon:
        with np.load(path, allow_pickle=False) as data:
            if int(data["version"]) != FEATURE_VERSION or data["templates"].shape[1:] != (STEPS, WIDTH):
                raise ValueError("Outdated sign lexicon. Run: handtracker lexicon build")
            lexicon = cls(
                data["templates"].astype(np.float64),
                data["ids"],
                data["labels"],
                data["titles"],
                data["videos"],
                data["pages"],
                data["kinds"],
                np.zeros(len(data["ids"]), dtype=bool),
            )
            if "raw_frames" in data.files and "raw_offsets" in data.files:
                offsets = data["raw_offsets"].astype(np.int64)
                if len(offsets) == len(lexicon.ids) + 1:
                    lexicon.raw_frames = data["raw_frames"].astype(np.float64)
                    lexicon.raw_offsets = offsets
        if personal_root is not None:
            load_personal(lexicon, personal_root)
        return lexicon


def save_personal(root: Path, entry_id: int, segment: np.ndarray) -> tuple[Path, np.ndarray]:
    template = resample(segment).astype(np.float32)
    folder = root / str(int(entry_id))
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{uuid4().hex}.npy"
    tmp = path.with_suffix(".tmp")
    try:
        with tmp.open("xb") as file:
            np.save(file, template, allow_pickle=False)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path, template


def load_personal(lexicon: Lexicon, root: Path) -> int:
    added = 0
    for path in sorted(root.glob("*/*.npy")):
        if not path.parent.name.isdigit():
            continue
        row = lexicon.row_of(int(path.parent.name))
        template = np.load(path, allow_pickle=False)
        if row is None or template.shape != (STEPS, WIDTH) or not np.isfinite(template).all():
            continue
        lexicon.add(template.astype(np.float64), row)
        added += 1
    return added


# ---------------------------------------------------------------- building from the dictionary


def _quote(url: str) -> str:
    return urllib.parse.quote(url, safe=":/%")


def download(entry: dict[str, Any], folder: Path, retries: int = 2) -> Path:
    path = folder / f"{entry['id']}.mp4"
    if path.exists() and path.stat().st_size > 0:
        return path
    request = urllib.request.Request(_quote(entry["video"]), headers={"User-Agent": mnsl.USER_AGENT})
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                data = response.read()
            tmp = path.with_name(f".{uuid4().hex}.part")
            tmp.write_bytes(data)
            tmp.replace(path)
            return path
        except OSError:
            if attempt == retries:
                raise
            time.sleep(1.5 * (attempt + 1))
    return path


def extract(
    video: Path, hand_model: Path, face_model: Path, pose_model: Path | None = None
) -> tuple[np.ndarray, float, float]:
    """Raw tracking of every frame of one video (T, RAW_WIDTH), its aspect ratio and fps."""
    import cv2

    from .config import Config
    from .detector import FaceDetector, PoseDetector
    from .pipeline import Pipeline

    cfg = Config(classifier="rules", model_path=hand_model, second_hand_scan_interval=1)
    pipeline = Pipeline(cfg, mirrored=False, controller=False)
    detector = FaceDetector(face_model)
    body = PoseDetector(pose_model) if pose_model is not None and pose_model.exists() else None
    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    rows = []
    aspect = 4 / 3
    try:
        index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            ts = int(index * 1000 / fps)
            index += 1
            aspect = frame.shape[1] / frame.shape[0]
            pose = body.detect(frame, ts) if body is not None else None
            rows.append(raw_frame(pipeline.process(frame, ts), detector.detect(frame, ts), pose))
    finally:
        capture.release()
        pipeline.close()
        detector.close()
        if body is not None:
            body.close()
    return np.asarray(rows, dtype=np.float32).reshape(-1, RAW_WIDTH), float(aspect), float(fps)


def _extract_job(args: tuple[str, ...]) -> tuple[str, int]:
    video, out, hand_model, face_model, *rest = map(Path, args)
    track, aspect, fps = extract(video, hand_model, face_model, rest[0] if rest else None)
    tmp = out.with_name(f".{uuid4().hex}.npz")
    np.savez_compressed(tmp, version=TRACK_VERSION, track=track, aspect=aspect, fps=fps)
    tmp.replace(out)
    return out.stem, len(track)


def load_track(path: Path) -> tuple[np.ndarray, float, float] | None:
    try:
        with np.load(path, allow_pickle=False) as data:
            if int(data["version"]) != TRACK_VERSION:
                return None
            return np.asarray(data["track"]), float(data["aspect"]), float(data["fps"])
    except (OSError, ValueError, KeyError):
        return None


def sign_frames(tracks: Path, entry_id: int) -> np.ndarray | None:
    """Active-frame features of one dictionary sign from its cached tracking."""
    cached = load_track(tracks / f"{entry_id}.npz")
    return None if cached is None else vectors_from_track(*cached)


def assemble(entries: Sequence[mnsl.Entry], tracks: Path) -> tuple[Lexicon, int]:
    """Templates for every entry with cached tracking. Returns the lexicon and how many had no hands."""
    rows, kept, raw, empty = [], [], [], 0
    for entry in entries:
        frames = sign_frames(tracks, entry.id)
        if frames is None:
            continue
        if len(frames) < MIN_VISIBLE_FRAMES:
            empty += 1
            continue
        rows.append(resample(frames))
        raw.append(frames)
        kept.append(entry)
    if not rows:
        raise ValueError("No sign templates could be built.")
    lexicon = Lexicon(
        np.stack(rows),
        np.array([e.id for e in kept]),
        np.array([e.label for e in kept]),
        np.array([e.title for e in kept]),
        np.array([e.video for e in kept]),
        np.array([e.page for e in kept]),
        np.array([e.kind for e in kept]),
        np.zeros(len(kept), dtype=bool),
        np.concatenate(raw).astype(np.float32),
        np.cumsum([0, *(len(f) for f in raw)]),
    )
    return lexicon, empty


def build(
    dictionary: Path = mnsl.INDEX_PATH,
    output: Path = LEXICON,
    videos: Path = VIDEOS,
    tracks: Path = TRACKS,
    hand_model: Path | None = None,
    face_model: Path | None = None,
    workers: int | None = None,
    limit: int | None = None,
    keep_videos: bool = True,
    progress: Callable[[str], None] = print,
    pose_model: Path | None = None,
) -> Lexicon:
    from .config import PROJECT_ROOT

    hand_model = hand_model or PROJECT_ROOT / "models" / "hand_landmarker.task"
    face_model = face_model or PROJECT_ROOT / "models" / "face_detector.tflite"
    pose_model = pose_model or PROJECT_ROOT / "models" / "pose_landmarker.task"
    for model in (hand_model, face_model, pose_model):
        if not model.exists():
            raise FileNotFoundError(f"Missing {model}. Run: bash scripts/download_model.sh")
    if not dictionary.exists():
        mnsl.save_index(mnsl.fetch_index(progress=progress), dictionary)
    entries = mnsl.Dictionary.load(dictionary).entries
    if limit:
        entries = entries[:limit]
    videos.mkdir(parents=True, exist_ok=True)
    tracks.mkdir(parents=True, exist_ok=True)

    todo = [e for e in entries if load_track(tracks / f"{e.id}.npz") is None]
    progress(f"{len(entries)} signs, {len(entries) - len(todo)} already tracked")
    if workers is None:
        workers = max(1, min(8, (os.cpu_count() or 2) - 2))
    failed: list[str] = []
    done = 0
    pool: Any
    if workers == 0:  # inline, for tests and debugging
        pool = ThreadPoolExecutor(max_workers=1)
    else:
        pool = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
    with ThreadPoolExecutor(max_workers=4) as downloader, pool:
        downloads = {downloader.submit(download, vars(e), videos): e for e in todo}
        jobs = {}
        for fetched, future in enumerate(as_completed(downloads), 1):
            entry = downloads[future]
            if fetched % 100 == 0 or fetched == len(downloads):
                progress(f"Downloaded {fetched}/{len(downloads)}")
            try:
                path = future.result()
            except OSError as exc:
                failed.append(f"{entry.title}: {exc}")
                continue
            job = (
                str(path),
                str(tracks / f"{entry.id}.npz"),
                str(hand_model),
                str(face_model),
                str(pose_model),
            )
            jobs[pool.submit(_extract_job, job)] = (entry, path)
        for job_future in as_completed(jobs):
            entry, path = jobs[job_future]
            try:
                job_future.result()
            except Exception as exc:  # noqa: BLE001 - one broken video must not stop the build
                failed.append(f"{entry.title}: {exc}")
            else:
                if not keep_videos:
                    path.unlink(missing_ok=True)
            done += 1
            if done % 50 == 0 or done == len(jobs):
                progress(f"Tracked {done}/{len(jobs)}")

    lexicon, empty = assemble(entries, tracks)
    lexicon.save(output)
    progress(
        f"Saved {output}: {len(lexicon)} sign templates"
        + (f", {empty} without visible hands" if empty else "")
        + (f", {len(failed)} failed" if failed else "")
    )
    for line in failed[:10]:
        progress(f"  failed: {line}")
    return lexicon


# ---------------------------------------------------------------- checks


def evaluate(lexicon: Lexicon, tracks: Path = TRACKS, samples: int = 300, seed: int = 0) -> str:
    """Self-consistency only: each dictionary sign, re-timed and jittered, against all signs.

    This shows how well the matcher copes with different speeds and small tracking noise, and
    how confusable the dictionary signs are with each other. It is *not* an accuracy figure
    for a different signer: see `cross_signer` for that.
    """
    rng = random.Random(seed)
    nprng = np.random.default_rng(seed)
    rows = [i for i in range(len(lexicon)) if not lexicon.personal[i]]
    picks = rng.sample(rows, min(samples, len(rows)))
    top1 = top5 = 0
    for row in picks:
        frames = sign_frames(tracks, int(lexicon.ids[row]))
        if frames is None or len(frames) < MIN_VISIBLE_FRAMES:
            continue
        speed = rng.choice([0.7, 0.85, 1.2, 1.4])
        count = max(3, round(len(frames) / speed))
        trimmed = frames[1:-1] if len(frames) > 8 else frames
        warped = resample(trimmed, count)
        warped = warped + nprng.normal(0, 0.05, warped.shape) * (warped != 0)
        names = [c.id for c in lexicon.match(warped)]
        top1 += names[:1] == [int(lexicon.ids[row])]
        top5 += int(lexicon.ids[row]) in names
    n = len(picks)
    return (
        f"Self-consistency on {n} signs (re-timed ±40%, jittered): top-1 {top1 / n:.0%}, top-5 {top5 / n:.0%}"
    )


def same_sign_pairs(dictionary: mnsl.Dictionary) -> list[tuple[int, int]]:
    """Entry pairs with the same headword, hand count and hand-shape codes.

    The dictionary has many signers, so most of these are one sign performed by two people:
    the closest thing to a test with a new signer that the dictionary offers.
    """
    groups: dict[str, list[mnsl.Entry]] = {}
    for entry in dictionary.entries:
        if entry.kind == "word" and entry.shapes:
            groups.setdefault(entry.label, []).append(entry)
    pairs = []
    for found in groups.values():
        for i, a in enumerate(found):
            for b in found[i + 1 :]:
                if a.hands == b.hands and sorted(a.shapes) == sorted(b.shapes):
                    pairs.append((a.id, b.id))
    return pairs


def cross_signer(
    lexicon: Lexicon, pairs: Sequence[tuple[int, int]], tracks: Path = TRACKS
) -> tuple[float, float, int]:
    """Top-1 and top-5 rate of finding the partner entry, querying with each side of each pair.

    The query's own entry is left out, so the only correct answer is the other recording.
    """
    top1 = top5 = n = 0
    for a, b in pairs:
        for query, target in ((a, b), (b, a)):
            frames = sign_frames(tracks, query)
            if frames is None or len(frames) < MIN_VISIBLE_FRAMES or lexicon.row_of(target) is None:
                continue
            others = np.setdiff1d(lexicon.ids, [query])
            ids = [c.id for c in lexicon.match(frames, allowed=others)]
            top1 += ids[:1] == [target]
            top5 += target in ids
            n += 1
    return (top1 / n if n else 0.0), (top5 / n if n else 0.0), n


def match_video(lexicon: Lexicon, video: Path, hand_model: Path, face_model: Path) -> list[list[Candidate]]:
    """Run a local video through the live segmenter and matcher (for testing your own clips)."""
    import cv2

    from .config import Config
    from .detector import FaceDetector
    from .pipeline import Pipeline

    cfg = Config(classifier="rules", model_path=hand_model, second_hand_scan_interval=1)
    pipeline = Pipeline(cfg, mirrored=False, controller=False)
    detector = FaceDetector(face_model)
    memory, segmenter = FaceMemory(), Segmenter()
    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    found = []
    index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            ts = int(index * 1000 / fps)
            index += 1
            result = pipeline.process(frame, ts)
            face = memory.update(ts, detector.detect(frame, ts))
            segment = segmenter.update(ts, frame_vector(result, face, frame.shape[1] / frame.shape[0]))
            if segment is not None:
                found.append(lexicon.match(segment))
        segment = segmenter.update(ts + GAP_MS * 2, None) if index else None
        if segment is not None:
            found.append(lexicon.match(segment))
    finally:
        capture.release()
        pipeline.close()
        detector.close()
    return found


def main(argv: Sequence[str] | None = None) -> int:
    from .config import PROJECT_ROOT

    p = argparse.ArgumentParser(prog="handtracker lexicon", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="download the dictionary videos and build sign templates")
    b.add_argument("--workers", type=int, help="parallel tracking processes (default: CPU count - 2, max 8)")
    b.add_argument("--limit", type=int, help="only the first N dictionary entries (for a quick try)")
    b.add_argument("--delete-videos", action="store_true", help="delete each video after processing")
    p.add_argument("--lexicon", type=Path, default=LEXICON, help="template file to build or use")
    e = sub.add_parser("eval", help="self-consistency check of the built lexicon")
    e.add_argument("--samples", type=int, default=300)
    m = sub.add_parser("match", help="print the closest signs for each sign in a local video")
    m.add_argument("video", type=Path)
    args = p.parse_args(argv)
    hand_model = PROJECT_ROOT / "models" / "hand_landmarker.task"
    face_model = PROJECT_ROOT / "models" / "face_detector.tflite"
    try:
        if args.command == "build":
            build(
                output=args.lexicon,
                workers=args.workers,
                limit=args.limit,
                keep_videos=not args.delete_videos,
            )
            return 0
        lexicon = Lexicon.load(args.lexicon)
        if args.command == "eval":
            print(evaluate(lexicon, samples=args.samples))
            pairs = same_sign_pairs(mnsl.Dictionary.load())
            top1, top5, n = cross_signer(lexicon, pairs)
            print(
                f"Cross-signer: {n} queries (same sign, other recording): top-1 {top1:.0%}, top-5 {top5:.0%}"
            )
            return 0
        for i, candidates in enumerate(match_video(lexicon, args.video, hand_model, face_model), 1):
            guesses = ", ".join(f"{c.label} ({c.score:.0%})" for c in candidates)
            print(f"sign {i}: {guesses}")
        return 0
    except (OSError, ValueError, KeyError) as exc:
        p.exit(1, f"{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
