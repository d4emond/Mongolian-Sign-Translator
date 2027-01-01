"""`handtracker studio`: camera loop + local web page for two-way MSL translation.

`Session` is everything the camera loop knows. Per frame it feeds the segmenter; when a movement
ends it is compared once with the saved examples, so recognition never holds up the video.
Nothing here uses the network except `update_dictionary`, which runs only when the user asks for
it and offline mode is off.
"""

from __future__ import annotations

import argparse
import logging
import secrets
import threading
import time
import webbrowser
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .. import camera as camera_module
from .. import mnsl
from ..camera import Camera, CameraError, open_camera
from ..config import Config
from ..detector import HandDetector
from ..hand import mirror_hand
from ..layout import hand_layout
from ..letters import AMBIGUOUS, NOTHING, HandLandmarks, LetterReader, landmarker_file
from ..pipeline import FrameResult, Pipeline
from ..recognition import features
from ..recognition.matcher import Match, Matcher
from ..recognition.segmenter import Segment, Segmenter
from ..recognition.templates import (
    BACKGROUND,
    MAX_LABEL,
    TEMPLATES,
    VOCABULARY,
    TemplateStore,
    add_to_vocabulary,
    load_vocabulary,
    valid_label,
    valid_session,
)
from ..recognition.transcript import Transcript
from ..renderer import Renderer
from ..settings import SETTINGS_PATH, StudioSettings, safe_console
from .server import Hub, make_server

log = logging.getLogger(__name__)

STREAM_WIDTH = 960
JPEG_QUALITY = 80
TOP = 5
MAX_CAMERAS = 4
CAMERA_SCAN_S = 30.0  # how long a camera listing stays valid
IDLE_S = 0.1  # pause between page updates while no camera is open
DEFAULT_ASPECT = 16 / 9
CALIBRATION_BOX = (0.42, 0.36, 0.58, 0.64)  # hold the palm here (image coords) to sample its colour
SCOPES = ("all", "words", "numbers", "letters", "mine")
KINDS = {"words": "word", "numbers": "number", "letters": "letter"}
SEGMENTATION_KEYS = {"mode", "sensitivity", "use_background", "min_area"}
MASK_TINT = (90, 220, 90)

Rig = dict[str, Any]  # {"hands": [21 points | None, 21 points | None], "head": [x, y, width] | None}


@dataclass
class Paths:
    """Everything the studio stores lives under one data folder unless told otherwise."""

    templates: Path = TEMPLATES
    vocabulary: Path = VOCABULARY
    dictionary: Path = mnsl.INDEX_PATH
    settings: Path = SETTINGS_PATH
    videos: Path = mnsl.VIDEOS

    @classmethod
    def under(cls, data: Path) -> Paths:
        return cls(
            data / "templates",
            data / "templates" / "vocabulary.txt",
            data / "mnsl" / "index.json",
            data / "settings.json",
            data / "mnsl" / "videos",
        )


@dataclass
class Take:
    """The last finished movement, kept so that a correction can still be saved from it."""

    frames: np.ndarray
    fps: float
    rig: list[Rig]
    aspect: float
    template_id: str | None = None  # the example saved from this movement, if any


# ---------------------------------------------------------------- schematic hands for playback


def rig_frame(result: FrameResult) -> Rig:
    """The estimated hand points and head of one frame, small enough to store with an example."""
    slots: list[list[list[float]] | None] = [None, None]
    hands = sorted(result.hands, key=lambda h: float(h.image_pts[0, 0]))[:2]
    sides = [h.handedness for h in hands]
    if len(sides) == 2 and sides[0] == sides[1]:
        sides = ["Right", "Left"]  # the camera faces the signer: their right hand is on the image's left
    for hand, side in zip(hands, sides, strict=True):
        slots[int(side == "Right")] = np.round(hand.image_pts[:, :2], 4).tolist()
    head = result.head
    spot = None if head is None else [float(head.center[0]), float(head.center[1]), float(head.width)]
    return {"hands": slots, "head": spot and [round(v, 4) for v in spot]}


def mirror_rig(rig: Rig) -> Rig:
    """The same frame as seen in a mirror: hands swap sides and x flips."""
    left, right = ([[round(1 - x, 4), y] for x, y in hand] if hand else None for hand in rig["hands"])
    head = rig["head"]
    return {"hands": [right, left], "head": [round(1 - head[0], 4), head[1], head[2]] if head else None}


# ---------------------------------------------------------------- session


@dataclass
class Session:
    """The studio's state. `step` runs once per frame; `apply` runs page actions."""

    paths: Paths
    hub: Hub
    settings: StudioSettings = field(default_factory=StudioSettings)
    forced_offline: bool = False  # started with --offline: the page can't turn it off
    reader: LetterReader | None = None  # started with --ai: reads letters in the "letters" scope
    start: Callable[[Callable[[], None]], None] = lambda task: _background(task)

    transcript: Transcript = field(default_factory=Transcript)
    epoch: int = 0  # bumps when the text is cleared, so the page doesn't speak old words again
    fps: float = 0.0
    # Recognition
    matches: list[Match] = field(default_factory=list)
    accepted: str | None = None
    segment_id: int = 0
    take: Take | None = None
    added_at: int | None = None  # position of the word the last movement added
    scope: str = "all"
    message: str = ""
    # Recording examples
    armed: bool = False
    skip_current: bool = False  # recording started mid-movement: ignore what is left of it
    session_id: str = "day1"
    label: str = ""
    record_message: str = ""
    vocabulary: list[str] = field(default_factory=list)
    guided: list[dict[str, Any]] = field(default_factory=list)
    guided_index: int = 0
    guided_saved: int = 0
    guided_message: str = ""
    # Camera and settings
    detector: HandDetector | None = None
    frame: np.ndarray | None = None
    camera_request: int | None = None
    settings_message: str = ""
    dictionary_message: str = ""
    dictionary_busy: bool = False

    def __post_init__(self) -> None:
        self.lock = threading.RLock()  # the page reads examples from other threads
        self.segmenter = Segmenter()
        self.store = TemplateStore(self.paths.templates)
        self.store.load()
        self.matcher = Matcher(self.store, self.settings.threshold, self.settings.margin)
        self.vocabulary = load_vocabulary(self.paths.vocabulary)
        self.label = self.vocabulary[0]
        self._last_ts: int | None = None
        self._cache: dict[str, tuple[Any, Any]] = {}
        self._apply_offline()
        hub = self.hub
        hub.videos = self.paths.videos
        hub.templates, hub.template, hub.compare = self.list_templates, self.show_template, self.compare

    # -- per frame --

    def step(self, ts: int, result: FrameResult, aspect: float) -> None:
        if self._last_ts is not None and ts > self._last_ts:
            instant = 1000.0 / (ts - self._last_ts)
            self.fps = instant if self.fps == 0 else 0.9 * self.fps + 0.1 * instant
        self._last_ts = ts
        vector = features.frame_vector(result, aspect)
        extra = (rig_frame(result), aspect) if vector is not None else None
        segment = self.segmenter.update(ts, vector, extra)
        if segment is not None:
            with self.lock:
                self._finish(segment)
        if self.skip_current and vector is None and not self.segmenter.capturing:
            self.skip_current = False  # the hands have been lowered: the next movement counts

    def flush(self) -> None:
        """End the movement in progress, e.g. when a video file ends."""
        segment = self.segmenter.flush()
        if segment is not None:
            with self.lock:
                self._finish(segment)
        ranked = self.reader.flush() if self.reader is not None and self.reading else None
        if ranked is not None:
            with self.lock:
                self._show_letters(ranked)

    def _finish(self, segment: Segment) -> None:
        """A movement has ended: save it if recording, otherwise find the closest examples."""
        if self.skip_current and (self.armed or self.guided):
            return
        frames, rig = segment.frames, [r for r, _ in segment.extras]
        if self.settings.left_handed:  # stored mirrored too, so all examples stay comparable
            frames, rig = features.mirror(frames), [mirror_rig(r) for r in rig]
        self.take = Take(frames, segment.fps, rig, segment.extras[-1][1])
        self.segment_id += 1
        self.matches, self.accepted, self.added_at, self.message = [], None, None, ""
        if self.guided:
            self._guided_take()
        elif self.armed:
            self.armed = False
            self.record_message = self._save_as(self.label, None, "recorded")
        else:
            self._recognize(frames)

    def _recognize(self, frames: np.ndarray) -> None:
        if not self.store.templates:
            self.message = "Харьцуулах жишээ алга. Эхлээд өөрийн дохионы жишээг бичнэ үү."
            return
        self.matches = self.matcher.match(frames, top=TOP, allowed=self.scope_labels())
        best = self.matcher.decide(self.matches)
        if best is None:
            found = bool(self.matches)
            self.message = (
                "Хангалттай ойр, бусдаас ялгаатай жишээ олдсонгүй."
                if found
                else "Энэ хүрээнд харьцуулах жишээ алга."
            )
            return
        self.accepted = best.label
        if self.settings.auto_add:
            self._put_word(best.label)

    @property
    def reading(self) -> bool:
        """The letter network answers now, instead of the comparison with saved examples."""
        return self.reader is not None and self.scope == "letters" and not self.armed and not self.guided

    def read_letter(self, ts: int, frame: np.ndarray) -> None:
        """`reading` counterpart of `step`'s recognition, for one unmirrored frame."""
        assert self.reader is not None
        ranked = self.reader.update(frame, ts)
        if ranked is not None:
            with self.lock:
                self._show_letters(ranked)

    def _show_letters(self, ranked: list[tuple[str, float]]) -> None:
        assert self.reader is not None
        threshold = self.reader.model.threshold
        first = ranked[0]
        other = AMBIGUOUS.get(first[0])
        if other is not None:  # offer both, and let the signer choose
            ranked = [first, (other, dict(ranked).get(other, 0.0)), *(r for r in ranked[1:] if r[0] != other)]
        self.take = None  # joints from MediaPipe can't be compared with outline examples: never saved
        self.segment_id += 1
        self.accepted, self.added_at, self.message = None, None, ""
        self.matches = [
            Match(
                label.lower(),
                1 - score,
                score,
                "good" if score >= threshold else "weak",
                score >= threshold and label not in AMBIGUOUS,
                "",
                "ai",
                self._entry_id(label.lower()),
                0,
            )
            for label, score in ranked[: TOP + 1]
            if label != NOTHING
        ][:TOP]
        if ranked[0][0] == NOTHING:
            self.message = "Үсэг биш хөдөлгөөн байж магадгүй. Үсэг мөн бол доороос сонгоно уу."
            return
        if other is not None:
            self.message = f"«{first[0]}» эсвэл «{other}» байж магадгүй. Зөвийг нь сонгоно уу."
            return
        if not self.matches[0].accepted:
            self.message = "Загвар эргэлзэж байна. Зөв үсгийг сонгоно уу."
            return
        self.accepted = self.matches[0].label
        if self.settings.auto_add:
            self._put_word(self.accepted)

    # -- text --

    def _put_word(self, label: str) -> None:
        """Add the word, or replace the one this movement added before."""
        if label != BACKGROUND:
            self.added_at = self.transcript.replace(self.added_at, label)
            return
        # "That was not a sign": take the word back out.
        if self.added_at is not None and self.added_at < len(self.transcript.words):
            del self.transcript.words[self.added_at]
        self.added_at = None

    # -- examples --

    def _save_as(self, label: str, entry_id: int | None, source: str) -> str:
        """Save the last movement as an example of `label`. Returns the message for the page.

        A movement is only ever one example: saving it again under another sign moves it.
        """
        take = self.take
        if take is None:
            return "Хадгалах хөдөлгөөн алга."
        if entry_id is None:
            entry_id = self._entry_id(label)
        warning = self._looks_like_another(take, label)
        previous = take.template_id
        try:
            template = self.store.add(
                label,
                self.session_id,
                take.frames,
                take.fps,
                entry_id=entry_id,
                source=source,
                rig=take.rig,
                aspect=take.aspect,
            )
            take.template_id = template.id
            if previous is not None:
                self.store.delete(previous)
        except (OSError, ValueError) as exc:
            return f"Хадгалж чадсангүй: {exc}"
        n = self.store.counts().get(self.session_id, {}).get(label, 0)
        return f"Хадгалсан: «{label}» · {self.session_id} · {n} дахь{warning}"

    def _looks_like_another(self, take: Take, label: str) -> str:
        """A hint when the movement is closest to an example of a different sign."""
        closest = next(
            (m for m in self.matcher.match(take.frames, top=2) if m.template_id != take.template_id), None
        )
        if label != BACKGROUND and closest is not None and closest.accepted and closest.label != label:
            return f" · Анхаар: «{closest.label}» дохионы жишээтэй төстэй"
        return ""

    def _entry_id(self, label: str) -> int | None:
        dictionary = self.hub.dictionary
        found = dictionary.lookup(label) if dictionary is not None else []
        return found[0].id if found else None

    def _is_current(self, segment_id: Any) -> bool:
        """True for the movement on screen. One read by the letter network has matches but no take."""
        return (self.take is not None or bool(self.matches)) and segment_id == self.segment_id

    def pick(self, segment_id: Any, index: Any) -> None:
        """The user confirmed one of the closest matches."""
        if self._is_current(segment_id) and isinstance(index, int) and 0 <= index < len(self.matches):
            choice = self.matches[index]
            self._put_word(choice.label)
            if self.take is not None:
                self.message = self._save_as(choice.label, choice.entry_id, "correction")

    def correct(self, segment_id: Any, label: Any, entry_id: Any) -> None:
        """The user said which sign it was: fix the text and keep the movement as its example."""
        if not self._is_current(segment_id):
            self.message = "Засах хөдөлгөөн алга. Дахин дохиолно уу."
            return
        word = " ".join(str(label or "").split())
        if not valid_label(word):
            self.message = f"Үг зөвхөн үсэг, тоо, зай, зурааснаас бүрдэнэ ({MAX_LABEL} тэмдэгт хүртэл)."
            return
        known = isinstance(entry_id, int) and not isinstance(entry_id, bool)
        self._put_word(word)
        if self.take is not None:
            self.message = self._save_as(word, entry_id if known else None, "correction")

    def delete_template(self, template_id: Any) -> None:
        template = self.store.get(str(template_id))
        try:
            deleted = template is not None and self.store.delete(template.id)
        except OSError as exc:
            self.record_message = f"Жишээг устгаж чадсангүй: {exc}"
            return
        if template is None or not deleted:
            self.record_message = "Ийм жишээ олдсонгүй."
            return
        if self.take is not None and self.take.template_id == template.id:
            self.take.template_id = None
        self.record_message = f"Жишээг устгалаа: «{template.label}» · {template.session}"

    # -- what other threads read --

    def list_templates(self) -> dict[str, Any]:
        with self.lock:
            return {"templates": self.store.summary()}

    def show_template(self, template_id: str) -> dict[str, Any] | None:
        with self.lock:
            template = self.store.get(template_id)
        if template is None:
            return None
        return {
            "id": template.id,
            "label": template.label,
            "fps": template.fps,
            "aspect": template.aspect,
            "frames": template.rig or [],
        }

    def compare(self) -> dict[str, Any]:
        """The last movement against every saved example, closest first (without itself)."""
        with self.lock:
            take, segment = self.take, self.segment_id
            if take is None:
                return {"segment": segment, "rows": []}
            rows = [r for r in self.matcher.rank_all(take.frames) if r["id"] != take.template_id]
            return {"segment": segment, "rows": rows}

    # -- scope and guided recording --

    def _cached(self, name: str, key: Any, make: Callable[[], Any]) -> Any:
        """`make()`, computed again only when `key` changes: the state is built for every frame."""
        found = self._cache.get(name)
        if found is None or found[0] != key:
            found = (key, make())
            self._cache[name] = found
        return found[1]

    def scope_entries(self) -> list[mnsl.Entry]:
        """Dictionary entries in the current scope, in dictionary order."""
        dictionary = self.hub.dictionary
        if dictionary is None:
            return []
        if self.scope in KINDS:
            return [e for e in dictionary.entries if e.kind == KINDS[self.scope]]
        if self.scope.startswith("topic:"):
            topic = self.scope[len("topic:") :]
            return [e for e in dictionary.entries if topic in e.topics]
        return list(dictionary.entries)

    def scope_labels(self) -> set[str] | None:
        """Sign names the search is limited to, or None for no limit."""
        if self.scope == "all":
            return None
        key = (self.scope, self.store.version, id(self.hub.dictionary))
        labels: set[str] = self._cached("scope", key, self._scope_labels)
        return labels

    def _scope_labels(self) -> set[str]:
        if self.scope == "mine":
            return set(self.store.labels())
        entries = self.scope_entries()
        ids = {e.id for e in entries}
        labels = {word for e in entries for word in (e.label, *e.words)}
        return labels | {t.label for t in self.store.templates if t.entry_id in ids}

    def set_scope(self, scope: str) -> None:
        if scope in SCOPES or scope.startswith("topic:"):
            self.scope = scope
            if self.reader is not None:
                self.reader.segmenter.reset()  # a movement from before the change is not finished later

    def guided_start(self) -> None:
        """Step through the signs in scope: watch each one, sign it once, and it is saved."""
        self.guided, self.guided_index, self.guided_saved, self.guided_message = [], 0, 0, ""
        self.armed = False
        dictionary = self.hub.dictionary
        if self.scope == "mine":
            items = []
            for label in self.store.labels():
                found = dictionary.lookup(label) if dictionary is not None else []
                items.append(_guided_item(label, found[0] if found else None))
        elif dictionary is None:
            self.guided_message = "Толь бичиг алга. Эхлээд толь бичгийг татна уу."
            return
        else:
            items = [_guided_item(entry.label, entry) for entry in self.scope_entries()]
        unusable = [item["label"] for item in items if not valid_label(item["label"])]
        self.guided = [item for item in items if valid_label(item["label"])]
        if unusable:  # say so instead of dropping them quietly
            shown = ", ".join(unusable[:3]) + ("…" if len(unusable) > 3 else "")
            self.guided_message = f"Нэрийг нь хадгалах боломжгүй {len(unusable)} дохиог алгаслаа: {shown}"
        elif not self.guided:
            self.guided_message = "Энэ хүрээнд дасгал хийх дохио алга."
        self.skip_current = self.segmenter.capturing

    def _guided_take(self) -> None:
        item = self.guided[self.guided_index]
        self.guided_message = self._save_as(item["label"], item["id"], "guided")
        if self.take is None or self.take.template_id is None:
            return  # not saved: stay on this sign, the message says why
        self.guided_saved += 1
        self.guided_index += 1
        if self.guided_index >= len(self.guided):
            self.guided, self.guided_index = [], 0
            self.guided_message = f"Дасгал дууслаа: {self.guided_saved} жишээ хадгалагдлаа."

    def _guided_state(self) -> dict[str, Any]:
        item = self.guided[self.guided_index] if self.guided else _guided_item("", None)
        entry, folder = item["id"], self.paths.videos
        local = self._cached(
            "local", entry, lambda: entry is not None and mnsl.local_video(folder, entry) is not None
        )
        return {
            "active": bool(self.guided),
            "index": self.guided_index,
            "total": len(self.guided),
            **item,
            "local": local,
            "message": self.guided_message,
        }

    # -- page actions --

    def apply(self, action: dict[str, Any]) -> None:
        with self.lock:
            self._apply(action)

    def _apply(self, action: dict[str, Any]) -> None:
        kind = action.get("action")
        if kind == "clear":
            self.transcript.clear()
            self.added_at = None
            self.epoch += 1
        elif kind == "undo":
            self.transcript.undo()
        elif kind == "mirror":
            self.change_setting("mirror", not self.settings.mirror)
        elif kind == "pick":
            self.pick(action.get("segment"), action.get("index"))
        elif kind == "correct":
            self.correct(action.get("segment"), action.get("label"), action.get("entry"))
        elif kind in ("auto_add", "left_handed"):
            self.change_setting(kind, action.get("value"))
        elif kind == "scope":
            self.set_scope(str(action.get("value", "all")))
        elif kind == "select":
            self._select(action)
        elif kind == "add_word":
            self._add_word(str(action.get("word", "")))
        elif kind == "record":
            self._arm(action)
        elif kind == "delete_template":
            self.delete_template(action.get("id"))
        elif kind == "guided_start":
            self.guided_start()
        elif kind == "guided_next" and self.guided:
            self.guided_index = min(self.guided_index + 1, len(self.guided) - 1)
        elif kind == "guided_prev" and self.guided:
            self.guided_index = max(self.guided_index - 1, 0)
        elif kind == "guided_stop":
            self.guided, self.guided_index, self.guided_message = [], 0, ""
        elif kind == "setting":
            self.change_setting(str(action.get("key", "")), action.get("value"))
        elif kind == "reset_settings":
            self.settings.reset()
            self._use_settings()
            self._save_settings("Тохиргоог анхны байдалд нь орууллаа.")
        elif kind == "calibrate":
            self.calibrate(str(action.get("target") or "skin"))
        elif kind == "reset_background":
            if self.detector is not None:
                self.detector.reset_background()
            self.settings_message = "Дэвсгэрийг дахин хэмжиж байна. Хэдэн секунд гараа кадраас гаргана уу."
        elif kind == "dictionary_update" and not self.dictionary_busy:
            if self.offline:
                self.dictionary_message = "Офлайн горим асаалттай тул толь бичгийг татахгүй."
                return
            self.dictionary_busy = True
            self.dictionary_message = "Толь бичиг татаж байна…"
            self.start(self.update_dictionary)

    def _select(self, action: dict[str, Any]) -> bool:
        """Choose the sign and session to record. False if either name can't be used."""
        ok = True
        session = action.get("session")
        if isinstance(session, str) and session != self.session_id:
            if valid_session(session):
                self.session_id = session
            else:
                ok = False
                self.record_message = "Сессийн нэрэнд латин үсэг, тоо, - эсвэл _ ашиглана уу."
        label = action.get("label")
        if isinstance(label, str) and label != self.label:
            if label not in self.vocabulary and self._entry_id(label) is not None:
                self._add_word(label)  # any dictionary word can be chosen directly
            if label in self.vocabulary:
                self.label = label
            else:
                ok = False
                self.record_message = f"«{label}» үгийн санд алга. Эхлээд нэмнэ үү."
        return ok

    def _add_word(self, word: str) -> None:
        try:
            self.vocabulary = add_to_vocabulary(word, self.paths.vocabulary)
        except (OSError, ValueError) as exc:
            self.record_message = str(exc)
            return
        self.label = " ".join(word.split())
        self.record_message = f"«{self.label}» нэмэгдлээ"

    def _arm(self, action: dict[str, Any]) -> None:
        if self.armed:
            self.armed = False
            self.record_message = "Бичлэгийг болиуллаа."
            return
        if not self._select(action):
            return
        self.guided = []
        self.armed = True
        # Hands already up: that movement has lost its start, so let it pass and save the next one.
        self.skip_current = self.segmenter.capturing
        self.record_message = f"Бэлэн: «{self.label}» дохиог нэг удаа үзүүлээд гараа буулгана уу."

    # -- settings --

    @property
    def offline(self) -> bool:
        return self.forced_offline or self.settings.offline

    def _apply_offline(self) -> None:
        mnsl.set_offline(self.offline)
        self.hub.offline = self.offline

    def _use_settings(self) -> None:
        """Hand every setting to the part that uses it."""
        self.matcher.threshold, self.matcher.margin = self.settings.threshold, self.settings.margin
        if self.detector is not None:
            self.detector.configure(self.settings.segmentation())
        self._apply_offline()

    def _save_settings(self, message: str = "") -> None:
        try:
            self.settings.save(self.paths.settings)
            self.settings_message = message
        except OSError as exc:
            self.settings_message = f"Тохиргоог хадгалж чадсангүй: {exc}"

    def change_setting(self, key: str, value: Any) -> None:
        if key == "offline" and self.forced_offline and value is False:
            self.settings_message = "Студи --offline горимоор эхэлсэн тул үүнийг энд унтраах боломжгүй."
            return
        if not self.settings.set(key, value):
            self.settings_message = f"Тохиргооны утга буруу байна: {key}"
            return
        message = ""
        if key == "camera":
            self.camera_request = self.settings.camera
        elif key in SEGMENTATION_KEYS:
            if self.detector is not None:
                self.detector.configure(self.settings.segmentation())
            if self.settings.mode == "glove" and not (self.settings.glove_left or self.settings.glove_right):
                message = "Бээлийтэй гараа дүрсний голд барьж, өнгийг нь тохируулна уу."
        else:
            self.matcher.threshold, self.matcher.margin = self.settings.threshold, self.settings.margin
            self._apply_offline()
        self._save_settings(message)

    def calibrate(self, target: str) -> None:
        """Take the colour range from the pixels in the middle of the picture."""
        names = {
            "skin": "Арьсны өнгийг",
            "glove_left": "Зүүн гарын бээлийний өнгийг",
            "glove_right": "Баруун гарын бээлийний өнгийг",
        }
        if target not in names:
            self.settings_message = f"Тохиргооны утга буруу байна: {target}"
        elif self.detector is None or self.frame is None:
            self.settings_message = "Камерын дүрс алга."
        elif self.detector.calibrate(self.frame, target, CALIBRATION_BOX):
            self.settings.absorb(self.detector.settings)
            self._save_settings(f"{names[target]} тохирууллаа.")
        else:
            self.settings_message = "Өнгө тогтсонгүй. Гараа дүрсний голд ойртуулаад дахин оролдоно уу."

    def update_dictionary(self) -> None:
        """Download the dictionary listing. Runs on its own thread, only when the user asks."""
        try:
            index = mnsl.fetch_index(progress=lambda msg: setattr(self, "dictionary_message", msg))
            mnsl.save_index(index, self.paths.dictionary)
            self.hub.dictionary = mnsl.Dictionary.from_json(index)
            self.dictionary_message = ""
        except (OSError, ValueError, KeyError) as exc:
            self.dictionary_message = f"Толь бичиг татаж чадсангүй: {exc}"
        finally:
            self.dictionary_busy = False

    # -- what the page sees --

    def state(self, result: FrameResult, aspect: float) -> dict[str, Any]:
        dictionary, settings, version = self.hub.dictionary, self.settings, self.store.version
        allowed = self.scope_labels()
        labels = self._cached("labels", version, self.store.labels)
        counts = self._cached("counts", version, self.store.counts)
        hands = [
            hand_layout(hand, result.feats[hand.id], aspect, settings.mirror)
            for hand in sorted(result.hands, key=lambda h: h.handedness)
            if hand.id in result.feats
        ]
        return {
            "fps": round(self.fps, 1),
            "mirror": settings.mirror,
            "offline": self.offline,
            "head": result.head.source if result.head is not None else None,
            "hands": hands,
            "words": list(self.transcript.words),
            "epoch": self.epoch,
            "recognition": {
                "capturing": (
                    self.reader.segmenter.capturing
                    if self.reader is not None and self.reading
                    else self.segmenter.capturing
                ),
                "ai": self.reading,
                "segment": self.segment_id,
                "matches": [m.to_json() for m in self.matches],
                "accepted": self.accepted,
                "added": self.added_at is not None,
                "auto": settings.auto_add,
                "left_handed": settings.left_handed,
                "threshold": settings.threshold,
                "scope": self.scope,
                "scope_size": None if allowed is None else len(allowed),
                "templates": len(self.store),
                "labels": len(labels),
                "message": self.message,
            },
            "recorder": {
                "armed": self.armed,
                "label": self.label,
                "session": self.session_id,
                "message": self.record_message,
                "vocabulary": self.vocabulary,
                "counts": counts,
                "guided": self._guided_state(),
            },
            "templates": {"version": version, "total": len(self.store)},
            "settings": {**settings.page(), "offline": self.offline},
            "settings_message": self.settings_message,
            "dictionary": {
                "ready": dictionary is not None,
                "entries": len(dictionary) if dictionary else 0,
                "fetched": dictionary.fetched if dictionary else "",
                "busy": self.dictionary_busy,
                "message": self.dictionary_message,
            },
        }


def _guided_item(label: str, entry: mnsl.Entry | None) -> dict[str, Any]:
    return {
        "id": entry.id if entry else None,
        "label": label,
        "title": entry.title if entry else label,
        "video": entry.video if entry else "",
        "page": entry.page if entry else "",
    }


# ---------------------------------------------------------------- drawing


def overlay_mask(canvas: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Darken what the segmentation ignores, tint what it takes for a hand, show the calibration box."""
    h, w = canvas.shape[:2]
    hand = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST) > 0
    out = np.asarray(cv2.convertScaleAbs(canvas, alpha=0.35))
    tint = np.full_like(canvas, MASK_TINT)
    out[hand] = cv2.addWeighted(canvas, 0.65, tint, 0.35, 0)[hand]
    x0, y0, x1, y1 = CALIBRATION_BOX
    corners = (round(x0 * w), round(y0 * h)), (round(x1 * w), round(y1 * h))
    cv2.rectangle(out, *corners, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def render(
    frame: np.ndarray, result: FrameResult, mirror: bool, renderer: Renderer, show_mask: bool = False
) -> np.ndarray:
    """Mirrored, downscaled frame with the finger-coloured rig and measured outline on every hand."""
    h, w = frame.shape[:2]
    if w > STREAM_WIDTH:
        size = (STREAM_WIDTH, round(h * STREAM_WIDTH / w))
        canvas = np.asarray(cv2.resize(frame, size, interpolation=cv2.INTER_AREA))
    else:
        canvas = frame.copy()
    if show_mask and result.mask is not None:
        canvas = overlay_mask(canvas, result.mask)
    if mirror:
        canvas = np.asarray(cv2.flip(canvas, 1))
    for hand in result.hands:
        renderer.draw_hand(canvas, mirror_hand(hand) if mirror else hand)
    return canvas


# ---------------------------------------------------------------- camera


class CameraFeed:
    """The open camera or video file. A camera that doesn't work never replaces one that does."""

    def __init__(self, cfg: Config, video: Path | None = None) -> None:
        self.cfg = cfg
        self.video = video
        self.camera: Camera | None = None
        self.index: int | None = None
        self.lock = threading.Lock()  # listing and switching both open devices
        self._first: tuple[np.ndarray, int] | None = None
        self._listed: list[int] = []
        self._listed_at = -CAMERA_SCAN_S

    def open(self, index: int) -> str:
        """Use camera `index`. Returns "" on success, otherwise why it can't be used."""
        if self.video is None and self.camera is not None and index == self.index:
            return ""
        with self.lock:
            source = str(self.video) if self.video else None
            try:
                camera = open_camera(index, self.cfg.width, self.cfg.height, False, source)
            except CameraError:
                if self.video is not None:
                    raise
                return f"Камер {index} нээгдсэнгүй."
            first = None
            if self.video is None:
                first = camera.read()
                if first is None:
                    camera.release()
                    return f"Камер {index} дүрс өгөхгүй байна."
            self.close()
            self.camera, self.index, self._first = camera, index, first
            return ""

    def read(self) -> tuple[np.ndarray, int] | None:
        if self._first is not None:
            item, self._first = self._first, None
            return item
        return self.camera.read() if self.camera is not None else None

    def close(self) -> None:
        if self.camera is not None:
            self.camera.release()
        self.camera, self.index, self._first = None, None, None

    def listing(self) -> dict[str, Any]:
        """Cameras that open. The one in use is listed without touching it."""
        if self.video is not None:
            return {"cameras": [], "current": 0}
        with self.lock:
            if time.monotonic() - self._listed_at >= CAMERA_SCAN_S:
                self._listed = [i for i in range(MAX_CAMERAS) if i == self.index or _opens(i)]
                self._listed_at = time.monotonic()
            found = sorted({*self._listed, *([self.index] if self.index is not None else [])})
            cameras = [{"index": i, "label": f"Камер {i}"} for i in found]
            return {"cameras": cameras, "current": self.index if self.index is not None else 0}


def _opens(index: int) -> bool:
    capture = camera_module._open(index)
    try:
        return bool(capture.isOpened())
    finally:
        capture.release()


def switch_camera(session: Session, feed: CameraFeed) -> None:
    """Follow a camera choice made on the page; on failure stay with the one that works."""
    wanted, session.camera_request = session.camera_request, None
    if wanted is None:
        return
    error = feed.open(wanted)
    if error and feed.index is not None:
        session.settings.set("camera", feed.index)
        session._save_settings(f"{error} Өмнөх камераар үргэлжлүүлж байна.")
    else:
        session.settings_message = error


# ---------------------------------------------------------------- running


def _background(task: Callable[[], None]) -> None:
    threading.Thread(target=task, daemon=True).start()


def load_dictionary(session: Session) -> None:
    """The cached listing, if there is one. Never downloads: that is the user's call."""
    path = session.paths.dictionary
    if not path.exists():
        return
    try:
        session.hub.dictionary = mnsl.Dictionary.load(path)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        session.dictionary_message = str(exc)


def loop(session: Session, feed: CameraFeed, pipeline: Pipeline, renderer: Renderer) -> int:
    """Camera -> pipeline -> session -> page, until the video ends or Ctrl+C. Returns frames seen."""
    hub = session.hub
    seen = 0
    while True:
        while not hub.actions.empty():
            session.apply(hub.actions.get_nowait())
        switch_camera(session, feed)
        item = feed.read()
        if item is None:
            if feed.video is not None:
                session.flush()
                return seen
            if feed.camera is not None:
                session.settings_message = f"Камер {feed.index} дүрс өгөхөө больсон. Өөр камер сонгоно уу."
                feed.close()
            session.fps, session.frame = 0.0, None
            hub.publish(None, session.state(FrameResult(0, [], {}), DEFAULT_ASPECT))
            time.sleep(IDLE_S)
            continue
        frame, ts = item
        seen += 1
        aspect = frame.shape[1] / frame.shape[0]
        session.frame = frame
        reader = session.reader if session.reading else None
        result = pipeline.process(frame, ts) if reader is None else FrameResult(ts, [], {})
        session.step(ts, result, aspect)
        if reader is not None:
            session.read_letter(ts, frame)
        annotated = render(frame, result, session.settings.mirror, renderer, session.settings.show_mask)
        if reader is not None:
            reader.draw(annotated, session.settings.mirror)
        ok, jpeg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        hub.publish(jpeg.tobytes() if ok else None, session.state(result, aspect))
        if feed.video is not None:
            time.sleep(0.03)  # play files at roughly camera speed


def run(args: argparse.Namespace) -> int:
    paths = Paths.under(args.data)
    for name in ("templates", "dictionary", "settings", "videos"):
        if getattr(args, name) is not None:
            setattr(paths, name, getattr(args, name))
    if args.templates is not None:
        paths.vocabulary = args.templates / "vocabulary.txt"
    settings = StudioSettings.load(paths.settings)
    if args.camera is not None:
        settings.set("camera", args.camera)
    if args.no_mirror:
        settings.mirror = False
    hub = Hub(secrets.token_urlsafe(18))
    session = Session(paths, hub, settings, forced_offline=args.offline)
    load_dictionary(session)
    if args.ai:
        try:
            model = landmarker_file(args.data / "models" / "hand_landmarker.task", session.offline)
            session.reader = LetterReader(HandLandmarks(model))
        except ImportError as exc:
            raise ValueError('--ai needs MediaPipe: python -m pip install -e ".[ai]"') from exc
        session.scope = "letters"

    cfg = Config(classifier="rules", segmentation=settings.segmentation())
    feed = CameraFeed(cfg, args.video)
    hub.cameras = feed.listing
    error = feed.open(settings.camera)
    if error:  # typing text and watching signs works without a camera
        session.settings_message = f"{error} Тохиргооноос өөр камер сонгоно уу."
        print(f"Camera {settings.camera} is not available. Pick another one in the studio's settings.")

    seen = 0
    server = None
    try:
        server = make_server(hub, args.port)
        url = f"http://127.0.0.1:{server.server_address[1]}/"
        threading.Thread(target=server.serve_forever, daemon=True).start()
        print(f"Studio: {url}   (Ctrl+C to stop)")
        if hub.dictionary is None:
            print("No dictionary listing yet. Download it once from the studio page (needs internet).")
        if not args.no_browser:
            webbrowser.open(url)
        renderer = Renderer(cfg)
        renderer.flags.show_features = False
        pipeline = Pipeline(cfg, mirrored=False, controller=False)
        session.detector = pipeline.detector
        try:
            seen = loop(session, feed, pipeline, renderer)
        finally:
            pipeline.close()
            if session.reader is not None:
                session.reader.landmarks.close()
    except KeyboardInterrupt:
        pass
    finally:
        feed.close()
        hub.close()
        if server is not None:
            server.shutdown()
            server.server_close()
    print(f"{seen} frames. Text: {session.transcript.text}")
    return 0 if seen or args.video is None else 1


def main(argv: Sequence[str]) -> int:
    safe_console()
    p = argparse.ArgumentParser(
        prog="handtracker studio",
        description="Two-way Mongolian Sign Language studio in your browser: signs compared with your "
        "own recorded examples -> Mongolian text, Mongolian text -> mnsl.mn sign videos. "
        "Uses no AI unless started with --ai.",
    )
    p.add_argument("--camera", type=int, help="camera number (default: the one saved in the settings)")
    p.add_argument("--video", type=Path, help="local video file instead of the camera")
    p.add_argument("--port", type=int, default=8765, help="local port (0 picks a free one)")
    p.add_argument("--no-browser", action="store_true", help="don't open the page automatically")
    p.add_argument("--no-mirror", action="store_true")
    p.add_argument("--offline", action="store_true", help="never contact mnsl.mn")
    p.add_argument(
        "--ai",
        action="store_true",
        help="read fingerspelled letters with the trained network (see docs/AI_MODEL.md)",
    )
    p.add_argument("--data", type=Path, default=Path("data"), help="folder for everything the studio saves")
    p.add_argument("--dictionary", type=Path, help="dictionary listing (default: DATA/mnsl/index.json)")
    p.add_argument("--templates", type=Path, help="your recorded examples (default: DATA/templates)")
    p.add_argument("--settings", type=Path, help="saved settings (default: DATA/settings.json)")
    p.add_argument(
        "--videos", type=Path, help="dictionary videos you saved, <entry id>.mp4 (default: DATA/mnsl/videos)"
    )
    args = p.parse_args(argv)
    if args.video and not args.video.is_file():
        p.error("--video requires an existing local file")
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
    try:
        return run(args)
    except (CameraError, OSError, ValueError) as exc:
        p.exit(1, f"{exc}\n")
