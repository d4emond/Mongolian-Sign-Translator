"""Studio settings: changed live on the page, kept in data/settings.json.

Every value is validated and clamped on the way in, so a damaged or hand-edited file can only fall
back to defaults, never stop the studio from starting. The colour ranges at the end are written by
calibration (sampling the pixels of your hand), not typed by hand.
"""

from __future__ import annotations

import json
import logging
import math
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any
from uuid import uuid4

from .recognition.matcher import MARGIN, THRESHOLD
from .vision.types import HsvColor, SegmentationSettings

log = logging.getLogger(__name__)

SETTINGS_PATH = Path("data/settings.json")
SETTINGS_VERSION = 1

_DEFAULT = SegmentationSettings()

# Numbers the page may change: (lowest, highest). Values outside are clamped.
LIMITS: dict[str, tuple[float, float]] = {
    "camera": (0, 15),
    "sensitivity": (0.0, 1.0),
    "min_area": (0.001, 0.05),
    "threshold": (0.05, 2.0),
    "margin": (1.0, 2.0),
}
MODES = ("skin", "glove")
# Set by calibration, never by the page.
COLOUR_KEYS = (
    "hsv_low",
    "hsv_high",
    "hue_wrap",
    "ycrcb_low",
    "ycrcb_high",
    "glove_left",
    "glove_right",
    "glove_tolerance",
)


@dataclass
class StudioSettings:
    camera: int = 0
    mirror: bool = True
    mode: str = _DEFAULT.mode
    sensitivity: float = _DEFAULT.sensitivity
    use_background: bool = _DEFAULT.use_background
    min_area: float = _DEFAULT.min_area
    show_mask: bool = False
    threshold: float = THRESHOLD  # examples further away than this don't count as a match
    margin: float = MARGIN  # the runner-up must be this many times further away to add a word
    auto_add: bool = True
    left_handed: bool = False
    offline: bool = False
    # Calibrated colours (OpenCV units), see vision.types.SegmentationSettings.
    hsv_low: HsvColor = _DEFAULT.hsv_low
    hsv_high: HsvColor = _DEFAULT.hsv_high
    hue_wrap: int = _DEFAULT.hue_wrap
    ycrcb_low: HsvColor = _DEFAULT.ycrcb_low
    ycrcb_high: HsvColor = _DEFAULT.ycrcb_high
    glove_left: HsvColor | None = None
    glove_right: HsvColor | None = None
    glove_tolerance: HsvColor = _DEFAULT.glove_tolerance

    # ---- reading and changing -------------------------------------------

    def set(self, key: str, value: Any) -> bool:
        """Change one page setting. Returns False for an unknown key or a value of the wrong type."""
        if key not in PAGE_KEYS:
            return False
        clean = _clean(key, value)
        if clean is None:
            return False
        setattr(self, key, clean)
        return True

    def reset(self) -> None:
        """Back to the defaults, calibrated colours included. The camera choice stays."""
        camera = self.camera
        for f in fields(self):
            setattr(self, f.name, f.default)
        self.camera = camera

    def page(self) -> dict[str, Any]:
        """The values the settings panel shows."""
        return {key: getattr(self, key) for key in PAGE_KEYS}

    # ---- hand segmentation ----------------------------------------------

    def segmentation(self) -> SegmentationSettings:
        """The detector's settings with everything the user changed or calibrated applied."""
        return SegmentationSettings(
            mode=self.mode,
            sensitivity=self.sensitivity,
            use_background=self.use_background,
            min_area=self.min_area,
            **{key: getattr(self, key) for key in COLOUR_KEYS},
        )

    def absorb(self, segmentation: SegmentationSettings) -> None:
        """Keep the colour ranges a calibration has just written into the detector's settings."""
        for key in COLOUR_KEYS:
            setattr(self, key, getattr(segmentation, key))

    # ---- file -----------------------------------------------------------

    def save(self, path: Path = SETTINGS_PATH) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{uuid4().hex}.json")
        try:
            data = {"version": SETTINGS_VERSION, **asdict(self)}
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
        return path

    @classmethod
    def load(cls, path: Path = SETTINGS_PATH) -> StudioSettings:
        """Saved settings; anything missing, damaged or out of range keeps its default."""
        settings = cls()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return settings
        except (OSError, ValueError) as exc:
            log.warning("couldn't read %s (%s); using default settings", path, exc)
            return settings
        if not isinstance(data, dict):
            log.warning("%s is not a settings file; using default settings", path)
            return settings
        for key in PAGE_KEYS:
            if key in data:
                settings.set(key, data[key])
        for key in COLOUR_KEYS:
            colour = _clean_colour(key, data.get(key))
            if colour is not None:
                setattr(settings, key, colour)
        return settings


PAGE_KEYS = tuple(f.name for f in fields(StudioSettings) if f.name not in COLOUR_KEYS)
_BOOLS = tuple(k for k in PAGE_KEYS if isinstance(getattr(StudioSettings, k), bool))


def _clean(key: str, value: Any) -> Any:
    """`value` as the type and range `key` needs, or None if it can't be used."""
    if key == "mode":
        return value if value in MODES else None
    if key in _BOOLS:
        return value if isinstance(value, bool) else None
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    if not math.isfinite(number):
        return None
    low, high = LIMITS[key]
    number = min(max(number, low), high)
    return round(number) if key == "camera" else number


def _clean_colour(key: str, value: Any) -> Any:
    if key == "hue_wrap":
        return min(max(value, 0), 180) if isinstance(value, int) and not isinstance(value, bool) else None
    if (
        isinstance(value, (list, tuple))
        and len(value) == 3
        and all(isinstance(v, int) and not isinstance(v, bool) for v in value)
    ):
        return tuple(min(max(v, 0), 255) for v in value)
    return None


def safe_console() -> None:
    """Printing Mongolian must not crash on a console or pipe with a Western code page (cp1252)."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(errors="replace")
