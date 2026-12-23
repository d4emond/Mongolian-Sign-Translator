"""Your recorded examples: one JSON file per movement, kept on this computer.

    data/templates/<session>/<label>/<id>.json

There is no training step. Recording another example simply adds one more movement to compare with,
and deleting a file removes it. The format is described in docs/TEMPLATE_FORMAT.md.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from .features import FEATURE_VERSION, WIDTH

log = logging.getLogger(__name__)

FORMAT = "msl-template"
FORMAT_VERSION = 1
TEMPLATES = Path("data/templates")
VOCABULARY = TEMPLATES / "vocabulary.txt"
OLD_VOCABULARY = Path("data/signs/vocabulary.txt")  # written by earlier versions
BACKGROUND = "background"  # movement that is not a sign; examples of it cause rejection
LABELS = ("нэг", "хоёр", "тав", "арван тав", BACKGROUND)  # starter vocabulary
MAX_LABEL = 64

_LABEL = re.compile(rf"[^\W_](?:[\w -]{{0,{MAX_LABEL - 2}}}[^\W_])?")
_SESSION = re.compile(r"[A-Za-z0-9_-]{1,40}")
_ID = re.compile(r"[0-9a-f]{12}")
# Windows treats these as devices, whatever the extension.
_RESERVED = {"con", "prn", "aux", "nul", *(f"{p}{n}" for p in ("com", "lpt") for n in range(1, 10))}


def valid_label(label: str) -> bool:
    """Letters, digits, spaces and hyphens: safe as a folder name on every platform."""
    return bool(_LABEL.fullmatch(label)) and label.lower() not in _RESERVED


def valid_session(session: str) -> bool:
    return bool(_SESSION.fullmatch(session)) and session.lower() not in _RESERVED


def load_vocabulary(path: Path = VOCABULARY) -> list[str]:
    """Starter labels, then words saved in the vocabulary file, background last."""
    words = list(LABELS[:-1])
    for source in (OLD_VOCABULARY, path) if path == VOCABULARY else (path,):
        if not source.exists():
            continue
        for line in source.read_text(encoding="utf-8").splitlines():
            word = line.strip()
            if valid_label(word) and word not in words and word != BACKGROUND:
                words.append(word)
    return [*words, BACKGROUND]


def add_to_vocabulary(word: str, path: Path = VOCABULARY) -> list[str]:
    word = " ".join(word.split())
    if not valid_label(word):
        raise ValueError(f"Use letters, digits, spaces or hyphens (up to {MAX_LABEL} characters).")
    words = load_vocabulary(path)
    if word not in words:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as file:
            file.write(word + "\n")
        words.insert(-1, word)
    return words


@dataclass
class Template:
    id: str
    label: str
    session: str
    frames: np.ndarray  # (T, WIDTH), as recorded
    fps: float = 30.0
    created: str = ""  # ISO 8601, UTC
    entry_id: int | None = None  # mnsl.mn dictionary entry
    source: str = "recorded"  # recorded | guided | correction
    rig: list[Any] | None = None  # points per frame, only for playback
    aspect: float = 16 / 9

    def to_json(self) -> dict[str, Any]:
        return {
            "format": FORMAT,
            "version": FORMAT_VERSION,
            "feature_version": FEATURE_VERSION,
            "id": self.id,
            "label": self.label,
            "session": self.session,
            "entry_id": self.entry_id,
            "source": self.source,
            "created": self.created,
            "fps": round(float(self.fps), 3),
            "aspect": round(float(self.aspect), 6),
            "frames": np.round(self.frames, 4).tolist(),
            "rig": self.rig,
        }

    @classmethod
    def from_json(cls, data: Any) -> Template:
        """Check and read one example. Raises ValueError with the reason if it cannot be used."""
        if not isinstance(data, dict) or data.get("format") != FORMAT:
            raise ValueError("not a sign example")
        if data.get("version") != FORMAT_VERSION or data.get("feature_version") != FEATURE_VERSION:
            raise ValueError("recorded by an incompatible version")
        label, session, name = data.get("label"), data.get("session"), data.get("id")
        if not isinstance(label, str) or not valid_label(label):
            raise ValueError("invalid label")
        if not isinstance(session, str) or not valid_session(session):
            raise ValueError("invalid session")
        if not isinstance(name, str) or not _ID.fullmatch(name):
            raise ValueError("invalid id")
        try:
            frames = np.asarray(data["frames"], dtype=np.float64)
            fps, aspect = float(data.get("fps", 30.0)), float(data.get("aspect", 16 / 9))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("unreadable frames") from exc
        if frames.ndim != 2 or frames.shape[1] != WIDTH or not len(frames) or not np.isfinite(frames).all():
            raise ValueError("unreadable frames")
        entry = data.get("entry_id")
        rig = data.get("rig")
        return cls(
            name,
            label,
            session,
            frames,
            fps,
            str(data.get("created", "")),
            entry if isinstance(entry, int) else None,
            str(data.get("source", "recorded")),
            rig if isinstance(rig, list) else None,
            aspect,
        )

    def summary(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "session": self.session,
            "created": self.created,
            "frames": len(self.frames),
            "seconds": round(len(self.frames) / self.fps, 2) if self.fps > 0 else 0.0,
            "source": self.source,
            "entry_id": self.entry_id,
        }


class TemplateStore:
    """All saved examples, in memory and on disk. `version` changes whenever the set changes."""

    def __init__(self, root: Path = TEMPLATES) -> None:
        self.root = Path(root)
        self.templates: list[Template] = []
        self.version = 0
        self._paths: dict[str, Path] = {}

    def __len__(self) -> int:
        return len(self.templates)

    def load(self) -> int:
        """Read every example. Damaged or outdated files are skipped and logged, never deleted."""
        self.templates, self._paths = [], {}
        for path in sorted(self.root.glob("*/*/*.json")):
            try:
                template = Template.from_json(json.loads(path.read_text(encoding="utf-8")))
                if template.id in self._paths:
                    raise ValueError("duplicate id")
            except (OSError, ValueError) as exc:  # JSON and encoding errors are ValueErrors
                log.warning("skipped %s: %s", path, exc)
                continue
            self.templates.append(template)
            self._paths[template.id] = path
        self.templates.sort(key=lambda t: t.created)
        self.version += 1
        return len(self.templates)

    def add(
        self,
        label: str,
        session: str,
        frames: np.ndarray,
        fps: float,
        entry_id: int | None = None,
        source: str = "recorded",
        rig: Sequence[Any] | None = None,
        aspect: float = 16 / 9,
    ) -> Template:
        """Save one movement as an example of `label`."""
        if not valid_label(label):
            raise ValueError(f"Invalid sign name: {label!r}")
        if not valid_session(session):
            raise ValueError("Use letters, digits, - or _ in the session name (up to 40 characters).")
        frames = np.asarray(frames, dtype=np.float64)
        if frames.ndim != 2 or frames.shape[1] != WIDTH or not len(frames) or not np.isfinite(frames).all():
            raise ValueError("This movement has no usable frames.")
        template = Template(
            uuid4().hex[:12],
            label,
            session,
            np.round(frames, 4),
            float(fps),
            datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            entry_id,
            source,
            list(rig) if rig is not None else None,
            float(aspect),
        )
        folder = self.root / session / label
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{template.id}.json"
        partial = folder / f".{template.id}.tmp"
        try:
            partial.write_text(json.dumps(template.to_json(), ensure_ascii=False), encoding="utf-8")
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)
        self.templates.append(template)
        self._paths[template.id] = path
        self.version += 1
        return template

    def get(self, template_id: str) -> Template | None:
        return next((t for t in self.templates if t.id == template_id), None)

    def delete(self, template_id: str) -> bool:
        """Remove one example and its file. Only files found inside the store can be deleted."""
        path = self._paths.get(template_id)
        if path is None or not path.resolve().is_relative_to(self.root.resolve()):
            return False
        path.unlink(missing_ok=True)
        for folder in (path.parent, path.parent.parent):
            try:
                folder.rmdir()  # only succeeds when empty
            except OSError:
                break
        del self._paths[template_id]
        self.templates = [t for t in self.templates if t.id != template_id]
        self.version += 1
        return True

    def counts(self) -> dict[str, dict[str, int]]:
        """{session: {label: number of examples}}"""
        out: dict[str, dict[str, int]] = {}
        for template in self.templates:
            labels = out.setdefault(template.session, {})
            labels[template.label] = labels.get(template.label, 0) + 1
        return out

    def labels(self) -> list[str]:
        """Signs with at least one example."""
        return sorted({t.label for t in self.templates} - {BACKGROUND})

    def summary(self) -> list[dict[str, Any]]:
        return [template.summary() for template in reversed(self.templates)]
