"""Landmark detection with MediaPipe's HandLandmarker (Section 3).

Returns plain numpy-based objects so the rest of the app never touches
MediaPipe types.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision


@dataclass
class DetectedHand:
    image_pts: np.ndarray  # (21, 3): x, y in 0..1 of the frame; z relative depth (smaller = closer)
    world_pts: np.ndarray  # (21, 3): metres, origin near the hand's centre
    handedness: str  # "Left" or "Right": the person's real hand
    score: float


class HandDetector:
    """Wraps one or two HandLandmarkers.

    MediaPipe re-runs its (slow) palm detector every frame until it has found
    `num_hands` hands. With max_hands=2 and one hand in view that roughly
    doubles the cost. So when max_hands > 1 we track with a 1-hand landmarker
    and run the multi-hand one every `scan_interval` frames; once it sees more
    than one hand we use it every frame until a hand leaves.
    """

    def __init__(
        self,
        model_path: Path,
        max_hands: int = 2,
        min_detection_confidence: float = 0.6,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        mirrored_input: bool = True,
        scan_interval: int = 10,
        landmarker_factory: Callable[[int], Any] | None = None,
    ) -> None:
        """`landmarker_factory(num_hands)` replaces MediaPipe landmarker creation (for tests)."""
        model_path = Path(model_path)
        if landmarker_factory is None and not model_path.exists():
            raise FileNotFoundError(f"Model not found at {model_path}. Run scripts/download_model.sh first.")

        def make(num_hands: int) -> Any:
            if landmarker_factory is not None:
                return landmarker_factory(num_hands)
            options = vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=num_hands,
                min_hand_detection_confidence=min_detection_confidence,
                min_hand_presence_confidence=min_presence_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            return vision.HandLandmarker.create_from_options(options)

        self._single = make(1)
        self._multi: Any | None = make(max_hands) if max_hands > 1 else None
        self._scan_interval = max(1, scan_interval)
        self._frame = 0
        self._multi_active = False
        # MediaPipe labels handedness assuming a mirrored (selfie) image. If the
        # frame isn't mirrored, its labels come out swapped.
        self.mirrored_input = mirrored_input

    @property
    def mode(self) -> str:
        return "multi" if self._multi_active else "single"

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> list[DetectedHand]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        if self._multi is None:
            result = self._single.detect_for_video(image, timestamp_ms)
        elif self._multi_active or self._frame % self._scan_interval == 0:
            result = self._multi.detect_for_video(image, timestamp_ms)
            self._multi_active = len(result.hand_landmarks) > 1
        else:
            result = self._single.detect_for_video(image, timestamp_ms)
        self._frame += 1
        return to_detected_hands(result, self.mirrored_input)

    def close(self) -> None:
        self._single.close()
        if self._multi is not None:
            self._multi.close()

    def __enter__(self) -> HandDetector:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def to_detected_hands(result: Any, mirrored_input: bool) -> list[DetectedHand]:
    """Convert a MediaPipe HandLandmarkerResult into plain numpy DetectedHands.

    MediaPipe labels handedness as if the image were a mirrored selfie, so for
    unmirrored input the labels are swapped back to the person's real hand.
    """
    hands: list[DetectedHand] = []
    for lms, world, handed in zip(
        result.hand_landmarks, result.hand_world_landmarks, result.handedness, strict=True
    ):
        label = handed[0].category_name
        if not mirrored_input:
            label = "Left" if label == "Right" else "Right"
        hands.append(
            DetectedHand(
                image_pts=np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float64),
                world_pts=np.array([[p.x, p.y, p.z] for p in world], dtype=np.float64),
                handedness=label,
                score=float(handed[0].score),
            )
        )
    return hands


@dataclass
class DetectedFace:
    center: np.ndarray  # (2,) box centre, x and y in 0..1 of the frame
    width: float  # box width as a fraction of the frame width
    keypoints: np.ndarray  # (6, 2): right eye, left eye, nose tip, mouth, right ear, left ear
    score: float


class FaceDetector:
    """MediaPipe's BlazeFace (short range), used only as a reference point for sign locations.

    `detector_factory()` replaces MediaPipe creation in tests. Returns the largest face.
    """

    def __init__(
        self,
        model_path: Path,
        min_detection_confidence: float = 0.5,
        detector_factory: Callable[[], Any] | None = None,
    ) -> None:
        model_path = Path(model_path)
        if detector_factory is not None:
            self._detector = detector_factory()
            return
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found at {model_path}. Run scripts/download_model.sh first.")
        options = vision.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            min_detection_confidence=min_detection_confidence,
        )
        self._detector = vision.FaceDetector.create_from_options(options)

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> DetectedFace | None:
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self._detector.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms
        )
        return to_detected_face(result, w, h)

    def close(self) -> None:
        self._detector.close()


def to_detected_face(result: Any, frame_w: int, frame_h: int) -> DetectedFace | None:
    best: DetectedFace | None = None
    for detection in result.detections:
        box = detection.bounding_box
        width = box.width / frame_w
        if best is not None and width <= best.width:
            continue
        center = np.array(
            [(box.origin_x + box.width / 2) / frame_w, (box.origin_y + box.height / 2) / frame_h]
        )
        keypoints = np.array([[k.x, k.y] for k in detection.keypoints], dtype=np.float64).reshape(-1, 2)
        score = float(detection.categories[0].score) if detection.categories else 0.0
        best = DetectedFace(center, float(width), keypoints, score)
    return best


@dataclass
class DetectedPose:
    landmarks: np.ndarray  # (33, 3): x, y in 0..1 of the frame, and visibility 0..1


class PoseDetector:
    """MediaPipe's body pose landmarker (lite): shoulders, arms and hips for the signing skeleton.

    `detector_factory()` replaces MediaPipe creation in tests.
    """

    def __init__(self, model_path: Path, detector_factory: Callable[[], Any] | None = None) -> None:
        model_path = Path(model_path)
        if detector_factory is not None:
            self._detector = detector_factory()
            return
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found at {model_path}. Run scripts/download_model.sh first.")
        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
        )
        self._detector = vision.PoseLandmarker.create_from_options(options)

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> DetectedPose | None:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self._detector.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms
        )
        return to_detected_pose(result)

    def close(self) -> None:
        self._detector.close()


def to_detected_pose(result: Any) -> DetectedPose | None:
    if not result.pose_landmarks:
        return None
    points = result.pose_landmarks[0]
    return DetectedPose(np.array([[p.x, p.y, p.visibility or 0.0] for p in points], dtype=np.float64))
