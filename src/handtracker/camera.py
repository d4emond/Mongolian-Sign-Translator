"""Webcam / video capture (Section 2)."""

from __future__ import annotations

import sys
import threading
import time
from typing import Any

import cv2
import numpy as np


class CameraError(RuntimeError):
    pass


BLACK_FRAME_MEAN = 3.0  # mean pixel value below this counts as a black frame
LOW_LIGHT_MEAN = 45.0  # below this, tracking gets unreliable


def _open(index: int) -> cv2.VideoCapture:
    if sys.platform == "darwin":
        return cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    return cv2.VideoCapture(index)


def probe_camera(index: int, warmup_s: float = 2.0) -> bool:
    """True if the camera opens and shows a non-black picture within warmup_s.

    Some devices open fine but only ever deliver black frames, e.g. an iPhone
    Continuity Camera that isn't streaming. Cameras also start dark while
    exposure settles, hence the warm-up.
    """
    cap = _open(index)
    try:
        if not cap.isOpened():
            return False
        deadline = time.monotonic() + warmup_s
        while time.monotonic() < deadline:
            ok, frame = cap.read()
            if ok and frame is not None and frame.mean() > BLACK_FRAME_MEAN * 3:
                return True
        return False
    finally:
        cap.release()


def find_camera(max_index: int = 4, warmup_s: float = 2.0) -> int | None:
    """First camera index that shows a real picture, or None."""
    for index in range(max_index):
        if probe_camera(index, warmup_s):
            return index
    return None


class Camera:
    """Yields (frame, timestamp_ms) pairs, one per read, in order.

    Timestamps are strictly increasing, which the smoothing and motion features rely on.
    `capture` lets tests pass a fake object with read/isOpened/get/set/release.
    """

    def __init__(
        self,
        index: int = 0,
        width: int = 1280,
        height: int = 720,
        mirror: bool = True,
        video_path: str | None = None,
        capture: Any = None,
    ) -> None:
        self.mirror = mirror
        self.index = index
        self._is_file = video_path is not None
        if capture is not None:
            self._cap = capture
        else:
            self._cap = cv2.VideoCapture(video_path) if video_path is not None else _open(index)
        self.black_frames = 0  # consecutive black frames, to warn about a dead camera
        self.brightness = 0.0  # smoothed mean pixel value, to warn about low light

        if not self._cap.isOpened():
            if self._is_file:
                raise CameraError(f"Could not open video file: {video_path}")
            raise CameraError(
                f"Could not open camera {index}. Check that a camera is connected and that "
                "this app (terminal or editor) may use it: Settings > Privacy & security > Camera on "
                "Windows, System Settings > Privacy & Security > Camera on macOS."
            )

        if not self._is_file and capture is None:
            self._set_resolution(width, height)

        self._fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
        self._last_ts = -1
        self._frame_count = 0

    def _set_resolution(self, width: int, height: int, fps: int = 30) -> None:
        # USB webcams default to raw YUYV, which tops out near 10 fps at 1280x720 over USB 2.
        # Compressed MJPG delivers the full 30 fps. It has to be requested before the size;
        # cameras without MJPG simply keep their format. AVFoundation picks formats itself.
        if sys.platform != "darwin":
            self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*"MJPG"))
        for w, h in ((width, height), (640, 480)):
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            if int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == w:
                break
        self._cap.set(cv2.CAP_PROP_FPS, fps)

    @property
    def is_file(self) -> bool:
        return self._is_file

    @property
    def low_light(self) -> bool:
        return self.black_frames == 0 and 0 < self.brightness < LOW_LIGHT_MEAN

    @property
    def resolution(self) -> tuple[int, int]:
        return (
            int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )

    def read(self) -> tuple[np.ndarray, int] | None:
        """Returns (BGR frame, timestamp_ms), or None at end of stream or on failure."""
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None

        # Sample every 4th pixel: plenty to judge brightness, and cheap.
        mean = float(frame[::4, ::4].mean())
        self.black_frames = self.black_frames + 1 if mean < BLACK_FRAME_MEAN else 0
        self.brightness = mean if self.brightness == 0 else 0.95 * self.brightness + 0.05 * mean

        if self.mirror:
            frame = cv2.flip(frame, 1)

        if self._is_file:
            # Use video time so playback speed doesn't affect filters or motion features.
            ts = int(self._frame_count * 1000.0 / self._fps)
        else:
            ts = time.monotonic_ns() // 1_000_000
        self._frame_count += 1
        ts = max(ts, self._last_ts + 1)
        self._last_ts = ts
        return frame, ts

    def release(self) -> None:
        self._cap.release()

    def __enter__(self) -> Camera:
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()


class ThreadedCamera(Camera):
    """Captures on a background thread and hands out only the newest frame.

    Without this, capture and processing take turns: whenever processing runs
    longer than one frame interval, the app falls behind the camera and the
    picture lags. Here the next frame is captured during processing, and stale
    frames are dropped. read() blocks until a frame newer than the last one
    returned is available. Not for video files, where every frame matters.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if self._is_file:
            raise ValueError("ThreadedCamera is for live cameras; use Camera for video files")
        self._cond = threading.Condition()
        self._latest: tuple[np.ndarray, int] | None = None
        self._seq = 0  # increments on every captured frame
        self._returned_seq = 0
        self.dropped = 0  # frames captured but never handed out
        self._running = True
        self._ended = False
        self._thread = threading.Thread(target=self._loop, name="camera", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while self._running:
            item = Camera.read(self)
            with self._cond:
                if item is None:
                    self._ended = True
                    self._cond.notify_all()
                    return
                if self._latest is not None and self._seq > self._returned_seq:
                    self.dropped += 1
                self._latest = item
                self._seq += 1
                self._cond.notify_all()

    def read(self, timeout: float = 2.0) -> tuple[np.ndarray, int] | None:
        with self._cond:
            ok = self._cond.wait_for(lambda: self._seq > self._returned_seq or self._ended, timeout)
            if not ok or (self._seq == self._returned_seq and self._ended):
                return None
            self._returned_seq = self._seq
            return self._latest

    def release(self) -> None:
        self._running = False
        self._thread.join(timeout=1.0)
        super().release()


def open_camera(
    index: int,
    width: int = 1280,
    height: int = 720,
    mirror: bool = True,
    video_path: str | None = None,
    threaded: bool = True,
) -> Camera:
    """Threaded for live cameras (when asked), plain for video files."""
    if threaded and video_path is None:
        return ThreadedCamera(index, width, height, mirror)
    return Camera(index, width, height, mirror, video_path)
