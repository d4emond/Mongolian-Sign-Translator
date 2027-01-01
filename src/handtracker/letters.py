"""Optional AI: reads fingerspelled letters with a small trained network. Needs `pip install -e ".[ai]"`.

MediaPipe finds 21 hand joints, and a convolutional network written in plain NumPy turns one movement
into ranked letters. It was trained on Bukva, a dataset of the RUSSIAN manual alphabet, whose handshapes
mostly match the Mongolian ones. Ө and Ү are not in that dataset, so the network can never answer them.
See docs/AI_MODEL.md for the training data, the measured results and the license of the weights.

MediaPipe is imported only when a reader is created: the rest of the app works without it.
"""

from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .recognition.features import WIDTH
from .recognition.segmenter import Segmenter
from .skeleton import FINGER_BONES, PALM_BONES

WEIGHTS = Path(__file__).with_name("letters.npz")
LANDMARKER = Path("data/models/hand_landmarker.task")
LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/"
    "hand_landmarker.task"
)
LANDMARKER_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"

# Russian letters that a Mongolian signer may mean differently, and what else to offer. Ө and Ү look like О
# and Ц to the network, and the Mongolian Ъ and Ь turn the opposite way. These are never added unasked.
AMBIGUOUS = {"О": "Ө", "Ц": "Ү", "Ъ": "Ь", "Ь": "Ъ"}
STEPS = 32  # every movement is resampled to this many moments
NOTHING = "no_event"  # the dataset's own name for clips without a letter
CHANNELS = 65  # 21 joints x, y, z from the wrist, then the wrist's own path x, y


@dataclass
class Observation:
    """One hand in one frame, in units of the frame height."""

    ts: int
    points: np.ndarray  # (21, 3)
    right: bool  # the signer's right hand


def features(seen: list[Observation]) -> np.ndarray:
    """(STEPS, CHANNELS) for one movement: free of position, size, speed and which hand was used."""
    points = np.stack([o.points for o in seen]).astype(np.float64)
    if 2 * sum(o.right for o in seen) > len(seen):
        points[..., 0] *= -1
    ts = np.array([o.ts for o in seen], dtype=np.float64)
    moments = np.linspace(ts[0], ts[-1], STEPS)
    flat = points.reshape(len(points), -1)
    points = np.stack([np.interp(moments, ts, column) for column in flat.T], axis=1).reshape(STEPS, 21, 3)
    wrist = points[:, 0]
    palm = np.linalg.norm(points[:, [5, 9, 17]] - wrist[:, None], axis=2).mean(axis=1)
    size = max(float(np.median(palm)), 1e-6)
    shape = (points - wrist[:, None]) / size
    path = (wrist[:, :2] - np.median(wrist[:, :2], axis=0)) / size
    return np.concatenate([shape.reshape(STEPS, -1), path], axis=1).astype(np.float32)


class LetterModel:
    """The trained network. `predict` gives one score per letter, adding up to 1."""

    def __init__(self, path: Path = WEIGHTS) -> None:
        with np.load(path, allow_pickle=False) as data:
            self.weights = {
                k: data[k].astype(np.float32) for k in data.files if k not in ("labels", "threshold")
            }
            self.labels = [str(label) for label in data["labels"]]
            self.threshold = float(data["threshold"])

    def predict(self, x: np.ndarray) -> np.ndarray:
        w = self.weights
        h = ((x - w["mean"]) / w["std"]).T  # (channels, time)
        for layer in range(3):
            kernel = w[f"conv{layer}.weight"]
            pad = kernel.shape[2] // 2
            windows = np.lib.stride_tricks.sliding_window_view(
                np.pad(h, ((0, 0), (pad, pad))), 2 * pad + 1, 1
            )
            h = np.maximum(np.einsum("oik,itk->ot", kernel, windows) + w[f"conv{layer}.bias"][:, None], 0)
        pooled = np.concatenate([h.mean(axis=1), h.max(axis=1)])
        logits = w["out.weight"] @ pooled + w["out.bias"]
        scores = np.exp(logits - logits.max())
        return np.asarray(scores / scores.sum())


def landmarker_file(path: Path = LANDMARKER, offline: bool = False) -> Path:
    """MediaPipe's hand model, downloaded once (8 MB) and checked against a fixed hash."""
    if not path.exists():
        if offline:
            raise FileNotFoundError(
                f"{path} is missing and offline mode is on. Start once without --offline."
            )
        with urllib.request.urlopen(LANDMARKER_URL, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != LANDMARKER_SHA256:
            raise OSError("The downloaded hand model is not the expected file, so it was not saved.")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return path


class HandLandmarks:
    """MediaPipe's hand landmarker. Returns the raised hand, if there is one."""

    def __init__(self, path: Path) -> None:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        self._landmarker = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_buffer=path.read_bytes()),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=2,
            )
        )

    def observe(self, frame_bgr: np.ndarray, ts: int) -> Observation | None:
        """`frame_bgr` must not be mirrored."""
        image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB, data=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        )
        result: Any = self._landmarker.detect_for_video(image, ts)
        if not result.hand_landmarks:
            return None
        top = min(range(len(result.hand_landmarks)), key=lambda i: result.hand_landmarks[i][0].y)
        aspect = frame_bgr.shape[1] / frame_bgr.shape[0]
        points = np.array([[p.x * aspect, p.y, p.z * aspect] for p in result.hand_landmarks[top]])
        return Observation(ts, points, result.handedness[top][0].category_name == "Right")

    def close(self) -> None:
        self._landmarker.close()


class LetterReader:
    """Frames in, ranked letters out whenever a movement ends."""

    def __init__(self, landmarks: Any, model: LetterModel | None = None) -> None:
        self.landmarks = landmarks
        self.model = model or LetterModel()
        self.segmenter = Segmenter()
        self.observation: Observation | None = None  # the latest frame's hand, for drawing

    def update(self, frame_bgr: np.ndarray, ts: int) -> list[tuple[str, float]] | None:
        observation = self.observation = self.landmarks.observe(frame_bgr, ts)
        # The segmenter only looks at "is a hand there": the joints travel along as extras.
        presence = None if observation is None else np.eye(1, WIDTH)[0]
        segment = self.segmenter.update(ts, presence, observation)
        return None if segment is None else self.rank(segment.extras)

    def flush(self) -> list[tuple[str, float]] | None:
        segment = self.segmenter.flush()
        return None if segment is None else self.rank(segment.extras)

    def draw(self, canvas: np.ndarray, mirror: bool) -> None:
        """The joints of the latest frame, on a picture of any size that is already mirrored if `mirror`."""
        if self.observation is None:
            return
        height, width = canvas.shape[:2]
        points = (self.observation.points[:, :2] * height).round().astype(int)
        if mirror:
            points[:, 0] = width - 1 - points[:, 0]
        for a, b in (*PALM_BONES, *(bone for bones in FINGER_BONES.values() for bone in bones)):
            cv2.line(canvas, points[a].tolist(), points[b].tolist(), (80, 220, 120), 3, cv2.LINE_AA)

    def rank(self, seen: list[Observation]) -> list[tuple[str, float]]:
        scores = self.model.predict(features(seen))
        return [(self.model.labels[i], float(scores[i])) for i in np.argsort(-scores)]
