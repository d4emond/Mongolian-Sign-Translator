"""All tunable settings in one place."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Colours are BGR (OpenCV order), matched to the reference rig.
DEFAULT_FINGER_COLORS: dict[str, tuple[int, int, int]] = {
    "thumb": (185, 218, 255),  # peach
    "index": (160, 64, 128),  # purple
    "middle": (0, 200, 255),  # yellow
    "ring": (60, 220, 60),  # green
    "pinky": (220, 110, 20),  # blue
}


@dataclass
class Config:
    # Camera (Section 2)
    camera_index: int | None = None  # None = pick the first camera with a real picture
    video_path: str | None = None  # read from a file instead of the webcam
    width: int = 1280
    height: int = 720
    mirror: bool = True
    threaded_camera: bool = True  # capture on a background thread, always use the newest frame
    profile: bool = False  # print per-stage timings on exit

    # Detection (Section 3)
    model_path: Path = PROJECT_ROOT / "models" / "hand_landmarker.task"
    max_hands: int = 2
    # With max_hands > 1, track with a fast 1-hand model and scan for more hands every N frames.
    # MediaPipe re-runs palm detection every frame while it can't find all max_hands hands,
    # which roughly doubles detection time when only one hand is visible.
    second_hand_scan_interval: int = 10
    min_detection_confidence: float = 0.6
    min_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5

    # Rendering (Section 4)
    window_name: str = "Hand Tracking"
    finger_colors: dict[str, tuple[int, int, int]] = field(
        default_factory=lambda: dict(DEFAULT_FINGER_COLORS)
    )
    palm_color: tuple[int, int, int] = (150, 150, 150)
    knuckle_color: tuple[int, int, int] = (48, 48, 235)

    # Smoothing: One Euro filter (Section 5). Image coords are 0..1, world coords are metres,
    # so they move at different speeds and need different beta values.
    smoothing: bool = True
    filter_min_cutoff: float = 1.5
    filter_beta_image: float = 5.0
    filter_beta_world: float = 20.0
    filter_d_cutoff: float = 1.0

    # Tracking (Section 5)
    track_match_distance: float = 0.2  # max wrist jump between frames, in image units
    track_max_missing_ms: int = 300  # forget a hand after this long unseen
    history_length: int = 30  # frames kept per hand for motion features

    # Finger state thresholds in degrees (Section 6)
    finger_extended_max: float = 90.0  # summed MCP+PIP+DIP flexion
    finger_curled_min: float = 160.0
    thumb_extended_max: float = 50.0  # summed MCP+IP flexion
    thumb_curled_min: float = 90.0

    # Recorder (Section 8)
    data_dir: Path = PROJECT_ROOT / "data"
    # Number keys 0-9 select a label. Static poses are single frames; sequences are motions.
    static_labels: list[str] = field(
        default_factory=lambda: [
            "none",
            "open_palm",
            "fist",
            "point",
            "peace",
            "thumbs_up",
            "pinch",
            "ok",
        ]
    )
    sequence_labels: list[str] = field(
        default_factory=lambda: [
            "none",
            "swipe_left",
            "swipe_right",
            "swipe_up",
            "swipe_down",
        ]
    )

    # Gestures (Section 7)
    classifier: str = "auto"  # "rules" | "ml" | "auto" (ml if a trained model exists)
    classifier_path: Path = PROJECT_ROOT / "models" / "gesture_classifier.joblib"
    ml_min_confidence: float = 0.7
    pinch_max: float = 0.35  # thumb-index tip distance / palm size (pinch / ok poses)
    # pinch_down / pinch_up events (clicks, drags): press below, release above, with a gap
    # between them so fingertips hovering near one threshold can't flicker.
    pinch_press: float = 0.30
    pinch_release: float = 0.40
    pinch_release_ms: int = 60  # must stay open this long before release counts
    pose_hold_ms: int = 150  # a pose must hold this long before it fires
    pose_long_hold_ms: int = 800  # then "<pose>_hold" fires once
    pose_refire_cooldown_ms: int = 400  # ignore the same pose flickering back on
    swipe_window_ms: int = 350
    swipe_min_distance: float = 0.18  # in image widths/heights
    swipe_axis_ratio: float = 2.0  # dominant axis must beat the other by this much
    swipe_cooldown_ms: int = 800

    # Commands (Section 7)
    commands_path: Path = PROJECT_ROOT / "gestures.yaml"
    commands_armed: bool = False  # off by default: events are logged, not executed
