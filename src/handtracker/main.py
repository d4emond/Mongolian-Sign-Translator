"""App loop: camera -> pipeline (detect, track, features, gestures) -> commands -> render.

`App` owns the per-session state and is split into small, testable steps:
`handle_key` (keyboard controls via a key map), `build_status` (HUD contents)
and `render` (drawing). `run` wires real devices together and drives the loop.
"""

from __future__ import annotations

import argparse
import functools
import logging
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .camera import Camera, CameraError, find_camera, open_camera
from .commands import BindingError, CommandDispatcher
from .config import Config
from .gestures import GestureEvent
from .pipeline import FrameResult, Pipeline
from .recorder import Recorder
from .renderer import HudStatus, Renderer

log = logging.getLogger(__name__)

EVENT_SHOW_MS = 1200
BLACK_WARN_FRAMES = 45  # about 1.5 s of black frames before warning
MAX_CAMERAS = 4
KEY_ESC = 27


def parse_args(argv: Sequence[str] | None = None) -> Config:
    p = argparse.ArgumentParser(
        description="Hand controller. Use handtracker sign --help for Mongolian sign recognition."
    )
    p.add_argument(
        "--camera", type=int, default=None, help="camera index (default: first camera that shows a picture)"
    )
    p.add_argument("--video", help="read from a video file instead of the camera")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--max-hands", type=int, default=2)
    p.add_argument("--no-mirror", action="store_true", help="don't mirror the image")
    p.add_argument("--no-smoothing", action="store_true", help="start with smoothing off")
    p.add_argument(
        "--no-thread", action="store_true", help="capture on the main thread (default: background thread)"
    )
    p.add_argument("--profile", action="store_true", help="print per-stage timings on exit")
    p.add_argument(
        "--classifier",
        choices=["auto", "rules", "templates"],
        default="auto",
        help="pose classifier (auto = your recorded poses if there are any, else rules)",
    )
    p.add_argument("--gestures", type=Path, help="gesture bindings file (default gestures.yaml)")
    p.add_argument("--commands", action="store_true", help="start with commands armed")
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    a = p.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if a.verbose else logging.INFO,
        format="[%(name)s] %(message)s",
    )

    cfg = Config(
        camera_index=a.camera,
        video_path=a.video,
        width=a.width,
        height=a.height,
        max_hands=a.max_hands,
        mirror=not a.no_mirror,
        smoothing=not a.no_smoothing,
        threaded_camera=not a.no_thread,
        profile=a.profile,
        classifier=a.classifier,
        commands_armed=a.commands,
    )
    if a.gestures:
        cfg.commands_path = a.gestures
    return cfg


@dataclass
class _EventBanner:
    """The most recent gesture, shown on the HUD for EVENT_SHOW_MS."""

    text: str | None = None
    until_ms: int = 0

    def show(self, ev: GestureEvent) -> None:
        self.text = f"{ev.name}  ({ev.handedness})"
        self.until_ms = ev.timestamp_ms + EVENT_SHOW_MS

    def current(self, now_ms: int) -> str | None:
        return self.text if now_ms < self.until_ms else None


class App:
    """One interactive session. Devices are injected so tests can use fakes."""

    def __init__(
        self,
        cfg: Config,
        camera: Camera,
        pipeline: Pipeline,
        dispatcher: CommandDispatcher,
        renderer: Renderer | None = None,
        recorder: Recorder | None = None,
        camera_opener: Callable[[Camera, Config], Camera] | None = None,
    ) -> None:
        self.cfg = cfg
        self.camera = camera
        self.pipeline = pipeline
        self.dispatcher = dispatcher
        self.renderer = renderer or Renderer(cfg)
        self.recorder = recorder or Recorder(cfg.data_dir, cfg.static_labels, cfg.sequence_labels)
        self._open_next_camera = camera_opener or _next_camera
        self.banner = _EventBanner()
        self.status = HudStatus(classifier=pipeline.engine.classifier.name)
        self.running = True
        self._keymap: dict[int, Callable[[], None]] = {
            ord("q"): self.quit,
            KEY_ESC: self.quit,
            ord("l"): lambda: self._toggle_flag("show_indices"),
            ord("b"): lambda: self._toggle_flag("show_bbox"),
            ord("f"): lambda: self._toggle_flag("show_features"),
            ord("w"): lambda: self._toggle_flag("show_world"),
            ord("p"): lambda: self._toggle_flag("show_profile"),
            ord("s"): self.toggle_smoothing,
            ord("m"): self.toggle_mirror,
            ord("c"): self.toggle_commands,
            ord("n"): self.next_camera,
            ord("r"): self.toggle_recording,
            ord("v"): self.recorder.toggle_mode,
        }
        for digit in range(10):
            self._keymap[ord(str(digit))] = functools.partial(self._select_label, digit)

        engine = pipeline.engine
        engine.bus.subscribe(self._on_event)
        engine.bus.subscribe(dispatcher.handle)

    # ---- controls -------------------------------------------------------

    def handle_key(self, key: int) -> bool:
        """Run the action bound to `key`. Returns False if the key isn't bound."""
        action = self._keymap.get(key)
        if action is None:
            return False
        action()
        return True

    def quit(self) -> None:
        self.running = False

    def _toggle_flag(self, name: str) -> None:
        flags = self.renderer.flags
        setattr(flags, name, not getattr(flags, name))

    def toggle_smoothing(self) -> None:
        self.pipeline.tracker.smoothing = not self.pipeline.tracker.smoothing

    def toggle_mirror(self) -> None:
        self.camera.mirror = not self.camera.mirror
        self.pipeline.set_mirrored(self.camera.mirror)

    def toggle_commands(self) -> None:
        self.dispatcher.armed = not self.dispatcher.armed
        log.info("%s", "ARMED" if self.dispatcher.armed else "disarmed")

    def next_camera(self) -> None:
        if self.camera.is_file:
            return
        self.camera = self._open_next_camera(self.camera, self.cfg)

    def toggle_recording(self) -> None:
        rec = self.recorder
        saved = rec.toggle_recording()
        if not rec.recording:
            unit = "frames" if rec.mode == "sequence" else "rows"
            log.info("%s: %d %s%s", rec.label, rec.session_count, unit, f" -> {saved}" if saved else "")

    def _select_label(self, index: int) -> None:
        self.recorder.select(index)

    def _on_event(self, ev: GestureEvent) -> None:
        self.banner.show(ev)
        log.info("%s hand#%d %s match=%.2f", ev.name, ev.hand_id, ev.handedness, ev.quality)

    # ---- per frame ------------------------------------------------------

    def process(self, frame: np.ndarray, ts: int) -> FrameResult:
        result = self.pipeline.process(frame, ts)
        self.recorder.update(result.hands)
        return result

    def build_status(self, result: FrameResult, fps: float) -> HudStatus:
        s = self.status
        s.fps = fps
        s.detect_ms = self.pipeline.profiler.recent().get("detect", 0.0)
        s.detector_mode = self.pipeline.detector.mode
        s.hands = len(result.hands)
        s.smoothing = self.pipeline.tracker.smoothing
        s.mirror = self.camera.mirror
        s.commands_armed = self.dispatcher.armed
        s.event = self.banner.current(result.timestamp_ms)
        s.recording = self.recorder.recording
        s.rec_line = rec_line(self.recorder)
        s.warnings = camera_warnings(self.camera)
        return s

    def render(self, frame: np.ndarray, result: FrameResult, fps: float, elapsed_s: float) -> None:
        r, engine = self.renderer, self.pipeline.engine
        for hand in result.hands:
            r.draw_hand(frame, hand, result.feats[hand.id], engine.pose(hand.id))
        if r.flags.show_world and result.hands:
            r.draw_world_view(frame, result.hands[0], elapsed_s)
        if r.flags.show_profile:
            r.draw_profile(frame, self.pipeline.profiler.recent())
        r.draw_hud(frame, self.build_status(result, fps))

    def close(self) -> None:
        if self.recorder.recording:
            self.recorder.toggle_recording()
        self.camera.release()
        self.pipeline.close()


class FpsMeter:
    """Exponentially smoothed frames per second."""

    def __init__(self, alpha: float = 0.1) -> None:
        self.alpha = alpha
        self.fps = 0.0
        self._last: float | None = None

    def tick(self, now_s: float) -> float:
        if self._last is not None:
            dt = now_s - self._last
            if dt > 0:
                inst = 1.0 / dt
                self.fps = inst if self.fps == 0 else (1 - self.alpha) * self.fps + self.alpha * inst
        self._last = now_s
        return self.fps


def run(cfg: Config) -> int:
    try:
        dispatcher = CommandDispatcher.from_file(cfg.commands_path, armed=cfg.commands_armed)
    except BindingError as e:
        log.error("error in %s: %s", cfg.commands_path, e)
        return 1

    try:
        camera = open_camera(
            _pick_camera_index(cfg), cfg.width, cfg.height, cfg.mirror, cfg.video_path, cfg.threaded_camera
        )
    except CameraError as e:
        log.error("%s", e)
        return 1

    try:
        pipeline = Pipeline(cfg, mirrored=cfg.mirror)
    except (OSError, ValueError) as e:
        camera.release()
        log.error("%s", e)
        return 1

    app = App(cfg, camera, pipeline, dispatcher)
    log.info("classifier: %s", pipeline.engine.classifier.name)

    cv2.namedWindow(cfg.window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(cfg.window_name, *camera.resolution)

    prof = pipeline.profiler
    fps = FpsMeter()
    start = time.perf_counter()
    frames = 0
    try:
        while app.running:
            with prof.stage("camera"):
                item = app.camera.read()
            if item is None:
                break
            frame, ts = item
            result = app.process(frame, ts)

            with prof.stage("render"):
                now = time.perf_counter()
                app.render(frame, result, fps.tick(now), now - start)

            with prof.stage("display"):
                cv2.imshow(cfg.window_name, frame)
                key = cv2.waitKey(1) & 0xFF
            frames += 1

            cam_before = app.camera
            app.handle_key(key)
            if app.camera is not cam_before:
                cv2.resizeWindow(cfg.window_name, *app.camera.resolution)

            # Closing the window with the red button also quits.
            if cv2.getWindowProperty(cfg.window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        app.close()
        cv2.destroyAllWindows()
        if cfg.profile and frames:
            elapsed = time.perf_counter() - start
            print(f"\n{frames} frames in {elapsed:.1f}s = {frames / elapsed:.1f} FPS")
            print(prof.report())
    return 0


def _pick_camera_index(cfg: Config) -> int:
    if cfg.camera_index is not None or cfg.video_path is not None:
        return cfg.camera_index or 0
    log.info("looking for a camera with a picture...")
    index = find_camera()
    if index is None:
        log.warning("no camera showed a picture; trying camera 0 (press N in the app to switch)")
        return 0
    log.info("using camera %d", index)
    return index


def camera_warnings(camera: Camera) -> list[str]:
    if camera.black_frames > BLACK_WARN_FRAMES:
        return [f"Camera {camera.index} shows a black image. Press N to try the next camera."]
    if camera.low_light:
        return ["Low light: tracking may be unreliable."]
    return []


def _next_camera(current: Camera, cfg: Config) -> Camera:
    """Switch to the next camera index that opens, wrapping around."""
    mirror = current.mirror
    current.release()
    for step in range(1, MAX_CAMERAS + 1):
        index = (current.index + step) % MAX_CAMERAS
        try:
            cam = open_camera(index, cfg.width, cfg.height, mirror, threaded=cfg.threaded_camera)
        except CameraError:
            continue
        log.info("switched to camera %d", index)
        return cam
    # Nothing else opened: go back to the original.
    return open_camera(current.index, cfg.width, cfg.height, mirror, threaded=cfg.threaded_camera)


def rec_line(rec: Recorder) -> str:
    labels = rec.labels[rec.mode]
    choice = f"[{rec.label_index}] {rec.label}"
    if rec.recording:
        return f"REC {rec.mode}: {choice}  {rec.session_count}"
    return f"{rec.mode} label {choice}  (0-{len(labels) - 1}, R to record)"


def main(argv: Sequence[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["sign"]:
        from .sign_app import main as sign_main

        sys.exit(sign_main(args[1:]))
    if args[:1] == ["studio"]:
        from .studio.app import main as studio_main

        sys.exit(studio_main(args[1:]))
    if args[:1] == ["templates"]:
        from .recognition.cli import main as templates_main

        sys.exit(templates_main(args[1:]))
    if args[:1] == ["lexicon"]:
        message = "`handtracker lexicon` was replaced by `handtracker templates`: record your own signs."
        print(message, file=sys.stderr)
        sys.exit(2)
    if args[:1] == ["dictionary"]:
        from .mnsl import main as dictionary_main

        sys.exit(dictionary_main(args[1:]))
    if args[:1] == ["controller"]:
        args = args[1:]
    sys.exit(run(parse_args(args)))


if __name__ == "__main__":
    main()
