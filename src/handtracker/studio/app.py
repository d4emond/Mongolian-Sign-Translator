"""`handtracker studio`: camera loop + local web page for two-way MSL translation."""

from __future__ import annotations

import argparse
import logging
import secrets
import threading
import time
import webbrowser
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .. import lexicon as lex
from .. import mnsl
from ..camera import CameraError, open_camera
from ..config import PROJECT_ROOT, Config
from ..detector import DetectedFace, FaceDetector
from ..layout import hand_layout
from ..pipeline import FrameResult, Pipeline
from ..renderer import Renderer
from ..signs import (
    BACKGROUND,
    DATA,
    MODEL,
    VOCABULARY,
    Templates,
    Transcript,
    Window,
    add_to_vocabulary,
    descriptor,
    load_vocabulary,
    sample_counts,
    save_sample,
    train,
    valid_session,
)
from .server import Hub, make_server

log = logging.getLogger(__name__)

STREAM_WIDTH = 960
JPEG_QUALITY = 80
# A dictionary guess is added to the text by itself only when it clearly beats the runner-up.
AUTO_MIN_SCORE = 0.25
AUTO_MIN_MARGIN = 1.25  # runner-up cost / best cost
LEXICON_CHECK_FRAMES = 150  # look for a newly built lexicon file about every 5 s
# Framing: how far below the face the camera sees, in face widths. The dictionary videos show
# about 3; most signs happen within 2.3.
FRAMING_GOOD = 2.3
FRAMING_STEP = 0.25  # re-crop the templates when the framing moves by this much
FRAMING_SMOOTHING = 0.05
SCOPES = ("all", "words", "numbers", "letters", "mine")


@dataclass
class Paths:
    data: Path = DATA
    model: Path = MODEL
    vocabulary: Path = VOCABULARY
    dictionary: Path = mnsl.INDEX_PATH
    lexicon: Path = lex.LEXICON
    personal: Path = lex.PERSONAL


@dataclass
class Session:
    """Everything the camera loop knows. `step` runs once per frame; `apply` runs page actions."""

    paths: Paths
    mirror: bool = True
    model: Templates | None = None
    window: Window = field(default_factory=Window)
    transcript: Transcript = field(default_factory=Transcript)
    epoch: int = 0  # bumps when the text is cleared, so the page doesn't speak old words again
    sign: str | None = None
    score: float = 0.0
    sample: np.ndarray | None = None
    session_id: str = "day1"
    label: str = ""
    record_message: str = ""
    train_message: str = ""
    training: bool = False
    dictionary_message: str = ""
    dictionary_busy: bool = False
    fps: float = 0.0
    vocabulary: list[str] = field(default_factory=list)
    counts: dict[str, dict[str, int]] = field(default_factory=dict)
    # Dictionary recognizer (every mnsl.mn sign)
    lexicon: lex.Lexicon | None = None
    lexicon_message: str = ""
    lexicon_mtime: float = 0.0
    segmenter: lex.Segmenter = field(default_factory=lex.Segmenter)
    faces: lex.FaceMemory = field(default_factory=lex.FaceMemory)
    candidates: list[lex.Candidate] = field(default_factory=list)
    segment_id: int = 0
    last_segment: np.ndarray | None = None
    auto_add: bool = True
    left_handed: bool = False  # mirror your signing to match the right-handed dictionary
    framing: float | None = None  # smoothed: face widths below the face that the camera sees
    scope: str = "all"
    allowed: np.ndarray | None = None  # entry ids the search is limited to
    practice_ids: list[int] = field(default_factory=list)
    practice_index: int = 0
    practice_message: str = ""
    added_at: int | None = None  # transcript index of the word the last segment added
    _words_at_start: int = 0
    _last_ts: int | None = None

    def __post_init__(self) -> None:
        self.reload_model()
        self.reload_lexicon()
        self.vocabulary = load_vocabulary(self.paths.vocabulary)
        self.label = self.vocabulary[0]
        self.counts = sample_counts(self.paths.data)

    def reload_model(self) -> None:
        try:
            self.model = Templates.load(self.paths.model) if self.paths.model.exists() else None
        except (OSError, ValueError, KeyError) as exc:
            self.model = None
            self.train_message = str(exc)

    def reload_lexicon(self) -> None:
        path = self.paths.lexicon
        if not path.exists():
            self.lexicon = None
            self.lexicon_message = ""
            return
        try:
            self.lexicon_mtime = path.stat().st_mtime
            self.lexicon = lex.Lexicon.load(path, self.paths.personal)
            self.lexicon_message = ""
            if self.framing is not None:
                self.lexicon.fit_framing(self._framing_bucket())
            if self.scope == "mine":
                self.allowed = self._scope_ids(self.scope, None)
        except (OSError, ValueError, KeyError) as exc:
            self.lexicon = None
            self.lexicon_message = str(exc)

    def lexicon_changed(self) -> bool:
        try:
            return self.paths.lexicon.stat().st_mtime != self.lexicon_mtime
        except OSError:
            return False

    # -- per frame --

    def step(self, ts: int, result: FrameResult, aspect: float, face: DetectedFace | None = None) -> None:
        if self._last_ts is not None and ts > self._last_ts:
            instant = 1000.0 / (ts - self._last_ts)
            self.fps = instant if self.fps == 0 else 0.9 * self.fps + 0.1 * instant
        self._last_ts = ts
        self.sample = self.window.update(ts, descriptor(result, aspect))
        label, score = (None, 0.0)
        if self.sample is not None and self.model is not None:
            label, score = self.model.predict(self.sample)
        released = not result.hands or label == BACKGROUND
        self.sign = label if label and label != BACKGROUND else None
        self.score = score
        self.transcript.update(ts, self.sign, released)
        self._step_lexicon(ts, result, aspect, face)

    def _framing_bucket(self) -> float:
        assert self.framing is not None
        return float(np.clip(round(self.framing / FRAMING_STEP) * FRAMING_STEP, 0.75, lex.REST_BELOW))

    def _update_framing(self, face: DetectedFace | None, aspect: float) -> None:
        """Track how much of the body the camera sees, and crop the templates to match."""
        if face is None or face.width <= 0:
            return
        below = (1.0 - face.center[1]) / (face.width * aspect)
        self.framing = (
            below
            if self.framing is None
            else (1 - FRAMING_SMOOTHING) * self.framing + FRAMING_SMOOTHING * below
        )
        lexicon = self.lexicon
        if lexicon is None or not lexicon.can_crop or self.segmenter.capturing:
            return
        bucket = self._framing_bucket()
        if lexicon.framing is None or abs(bucket - lexicon.framing) >= FRAMING_STEP - 1e-9:
            lexicon.fit_framing(bucket)

    def _step_lexicon(self, ts: int, result: FrameResult, aspect: float, face: DetectedFace | None) -> None:
        if self.lexicon is None:
            return
        self._update_framing(face, aspect)
        was_capturing = self.segmenter.capturing
        vector = lex.frame_vector(result, self.faces.update(ts, face), aspect)
        segment = self.segmenter.update(ts, vector)
        if self.segmenter.capturing and not was_capturing:
            self._words_at_start = len(self.transcript.words)
        if segment is None:
            return
        if self.left_handed:
            segment = lex.mirror(segment)  # also stored mirrored, so personal examples stay comparable
        if self.practice_ids:
            self._practice_take(segment)
            return
        self.candidates = self.lexicon.match(segment, allowed=self.allowed)
        self.segment_id += 1
        self.last_segment = segment
        self.added_at = None
        # Your trained signs take priority: if one was added during this sign, don't add twice.
        if not self.auto_add or len(self.transcript.words) > self._words_at_start or not self.candidates:
            return
        best = self.candidates[0]
        runner_up = self.candidates[1].cost if len(self.candidates) > 1 else np.inf
        if best.score >= AUTO_MIN_SCORE and runner_up >= AUTO_MIN_MARGIN * max(best.cost, 1e-9):
            self.transcript.words.append(best.label)
            self.added_at = len(self.transcript.words) - 1

    def pick(self, segment_id: Any, index: Any) -> None:
        """The user chose the right guess: put it in the text and learn from this performance."""
        if (
            self.lexicon is None
            or segment_id != self.segment_id
            or not isinstance(index, int)
            or not 0 <= index < len(self.candidates)
        ):
            return
        choice = self.candidates[index]
        if self.added_at is not None and self.added_at < len(self.transcript.words):
            self.transcript.words[self.added_at] = choice.label
        else:
            self.transcript.words.append(choice.label)
            self.added_at = len(self.transcript.words) - 1
        row = self.lexicon.row_of(choice.id)
        if self.last_segment is not None and row is not None:
            try:
                _path, template = lex.save_personal(self.paths.personal, choice.id, self.last_segment)
                self.lexicon.add(template.astype(np.float64), row)
                self.lexicon_message = f"«{choice.label}»: таны жишээ хадгалагдлаа"
            except OSError as exc:
                self.lexicon_message = str(exc)
        self.last_segment = None  # one example per performance
        if self.scope == "mine":
            self.allowed = self._scope_ids("mine", None)

    # -- search scope and practice --

    def _scope_ids(self, scope: str, dictionary: mnsl.Dictionary | None) -> np.ndarray | None:
        lexicon = self.lexicon
        if lexicon is None or scope == "all":
            return None
        if scope == "mine":
            return np.unique(lexicon.ids[lexicon.personal])
        kinds = {"words": "word", "numbers": "number", "letters": "letter"}
        if scope in kinds:
            return np.unique(lexicon.ids[lexicon.kinds == kinds[scope]])
        if scope.startswith("topic:") and dictionary is not None:
            topic = scope[len("topic:") :]
            return np.array(sorted(e.id for e in dictionary.entries if topic in e.topics), dtype=np.int64)
        return None

    def set_scope(self, scope: str, dictionary: mnsl.Dictionary | None) -> None:
        if scope not in SCOPES and not scope.startswith("topic:"):
            return
        self.scope = scope
        self.allowed = self._scope_ids(scope, dictionary)

    def practice_list(self) -> list[int]:
        """Signs to practise: the current scope, in dictionary order, visible with this framing."""
        lexicon = self.lexicon
        if lexicon is None:
            return []
        assert lexicon.visible is not None
        rows = np.flatnonzero(~lexicon.personal & lexicon.visible)
        ids = [int(lexicon.ids[r]) for r in rows]
        if self.allowed is not None:
            allowed = set(self.allowed.tolist())
            ids = [i for i in ids if i in allowed]
        return ids

    def _practice_take(self, segment: np.ndarray) -> None:
        """Save this performance as your example of the current practice sign, then move on."""
        lexicon = self.lexicon
        assert lexicon is not None
        entry = self.practice_ids[self.practice_index]
        row = lexicon.row_of(entry)
        if row is None:
            return
        similarity = lexicon.similarity(segment, entry)
        try:
            _path, template = lex.save_personal(self.paths.personal, entry, segment)
        except OSError as exc:
            self.practice_message = str(exc)
            return
        lexicon.add(template.astype(np.float64), row)
        label = str(lexicon.labels[row])
        self.practice_message = f"«{label}» хадгалагдлаа · толь бичигтэй {similarity:.0%} төстэй"
        self.practice_index += 1
        if self.practice_index >= len(self.practice_ids):
            done = len(self.practice_ids)
            self.practice_ids, self.practice_index = [], 0
            self.practice_message = f"Дасгал дууслаа: {done} дохио таны жишээтэй боллоо."
        if self.scope == "mine":
            self.allowed = self._scope_ids("mine", None)

    def _practice_state(self) -> dict[str, Any]:
        if not self.practice_ids or self.lexicon is None:
            return {"active": False, "message": self.practice_message}
        entry = self.practice_ids[self.practice_index]
        row = self.lexicon.row_of(entry)
        assert row is not None
        return {
            "active": True,
            "index": self.practice_index,
            "total": len(self.practice_ids),
            "id": entry,
            "label": str(self.lexicon.labels[row]),
            "title": str(self.lexicon.titles[row]),
            "video": str(self.lexicon.videos[row]),
            "page": str(self.lexicon.pages[row]),
            "message": self.practice_message,
        }

    # -- page actions --

    def apply(self, action: dict[str, Any], hub: Hub, start: Callable[[Callable[[], None]], None]) -> None:
        kind = action.get("action")
        if kind == "clear":
            self.transcript.words.clear()
            self.epoch += 1
        elif kind == "undo" and self.transcript.words:
            self.transcript.words.pop()
        elif kind == "mirror":
            self.mirror = not self.mirror
        elif kind == "select":
            self._select(action)
        elif kind == "record":
            self._select(action)
            self._record()
        elif kind == "add_word":
            try:
                self.vocabulary = add_to_vocabulary(str(action.get("word", "")), self.paths.vocabulary)
                self.label = " ".join(str(action.get("word", "")).split())
                self.record_message = f"«{self.label}» нэмэгдлээ"
            except (OSError, ValueError) as exc:
                self.record_message = str(exc)
        elif kind == "train" and not self.training:
            holdout = action.get("holdout") or None
            self.training = True
            self.train_message = "Сургаж байна…"
            start(lambda: self._train(holdout if isinstance(holdout, str) else None, hub))
        elif kind == "dictionary_update" and not self.dictionary_busy:
            self.dictionary_busy = True
            self.dictionary_message = "Толь бичиг татаж байна…"
            start(lambda: self.update_dictionary(hub))
        elif kind == "reload_model":
            self.reload_model()
            self.training = False
        elif kind == "train_failed":
            self.training = False
        elif kind == "pick":
            self.pick(action.get("segment"), action.get("index"))
        elif kind == "auto_add":
            self.auto_add = bool(action.get("value"))
        elif kind == "left_handed":
            self.left_handed = bool(action.get("value"))
        elif kind == "scope":
            self.set_scope(str(action.get("value", "all")), hub.dictionary)
        elif kind == "practice_start":
            self.practice_ids, self.practice_index = self.practice_list(), 0
            self.practice_message = "" if self.practice_ids else "Энэ хүрээнд дасгал хийх дохио алга."
            self.segmenter = lex.Segmenter()
        elif kind == "practice_next" and self.practice_ids:
            self.practice_index = min(self.practice_index + 1, len(self.practice_ids) - 1)
        elif kind == "practice_prev" and self.practice_ids:
            self.practice_index = max(self.practice_index - 1, 0)
        elif kind == "practice_stop":
            self.practice_ids, self.practice_index, self.practice_message = [], 0, ""

    def _select(self, action: dict[str, Any]) -> None:
        session = action.get("session")
        if isinstance(session, str) and session != self.session_id:
            if valid_session(session):
                self.session_id = session
            else:
                self.record_message = "Сессийн нэрэнд латин үсэг, тоо, - эсвэл _ ашиглана уу."
        label = action.get("label")
        if isinstance(label, str) and label in self.vocabulary and label != self.label:
            self.label = label
            self.window.frames.clear()

    def _record(self) -> None:
        if self.sample is None:
            self.record_message = "Бэлэн биш: гараа 0.6 секунд тасралтгүй харуулна уу."
            return
        try:
            save_sample(self.paths.data, self.session_id, self.label, self.sample)
        except (OSError, ValueError) as exc:
            self.record_message = str(exc)
            return
        self.window.frames.clear()
        self.counts = sample_counts(self.paths.data)
        n = self.counts.get(self.session_id, {}).get(self.label, 0)
        self.record_message = f"Хадгалсан: «{self.label}» · {self.session_id} · {n} дахь"

    def _train(self, holdout: str | None, hub: Hub) -> None:
        try:
            report = train(self.paths.data, holdout, self.paths.model)
            self.train_message = report.summary()
            hub.actions.put({"action": "reload_model"})
        except (OSError, ValueError) as exc:
            self.train_message = str(exc)
            hub.actions.put({"action": "train_failed"})

    def update_dictionary(self, hub: Hub) -> None:
        try:
            index = mnsl.fetch_index(progress=lambda msg: setattr(self, "dictionary_message", msg))
            mnsl.save_index(index, self.paths.dictionary)
            hub.dictionary = mnsl.Dictionary.from_json(index)
            self.dictionary_message = ""
        except (OSError, ValueError, KeyError) as exc:
            self.dictionary_message = f"Толь бичиг татаж чадсангүй: {exc}"
        finally:
            self.dictionary_busy = False

    # -- what the page sees --

    def state(self, result: FrameResult, aspect: float, hub: Hub) -> dict[str, Any]:
        hands = [
            hand_layout(hand, result.feats[hand.id], aspect, self.mirror)
            for hand in sorted(result.hands, key=lambda h: h.handedness)
            if hand.id in result.feats
        ]
        dictionary = hub.dictionary
        return {
            "fps": round(self.fps, 1),
            "mirror": self.mirror,
            "hands": hands,
            "sign": self.sign,
            "score": round(self.score, 3),
            "words": list(self.transcript.words),
            "epoch": self.epoch,
            "ready": self.sample is not None,
            "model": {
                "loaded": self.model is not None,
                "labels": self.model.vocabulary if self.model else [],
            },
            "record": {
                "session": self.session_id,
                "label": self.label,
                "message": self.record_message,
                "counts": self.counts,
                "vocabulary": self.vocabulary,
            },
            "train": {"busy": self.training, "message": self.train_message},
            "lexicon": {
                "ready": self.lexicon is not None,
                "signs": self.lexicon.signs if self.lexicon else 0,
                "personal": self.lexicon.personal_count if self.lexicon else 0,
                "capturing": self.segmenter.capturing,
                "face": self.faces.face is not None,
                "segment": self.segment_id,
                "candidates": [c.to_json() for c in self.candidates],
                "added": self.added_at is not None,
                "auto": self.auto_add,
                "left_handed": self.left_handed,
                "visible": self.lexicon.visible_signs if self.lexicon else 0,
                "framing": round(self.framing, 2) if self.framing is not None else None,
                "framing_good": FRAMING_GOOD,
                "scope": self.scope,
                "scope_size": len(self.allowed) if self.allowed is not None else None,
                "practice": self._practice_state(),
                "message": self.lexicon_message,
            },
            "dictionary": {
                "ready": dictionary is not None,
                "entries": len(dictionary) if dictionary else 0,
                "fetched": dictionary.fetched if dictionary else "",
                "busy": self.dictionary_busy,
                "message": self.dictionary_message,
            },
        }


def render(frame: np.ndarray, result: FrameResult, mirror: bool, renderer: Renderer) -> np.ndarray:
    """Mirrored, downscaled frame with the Hand-tracker rig on every hand."""
    canvas = cv2.flip(frame, 1) if mirror else frame.copy()
    h, w = canvas.shape[:2]
    if w > STREAM_WIDTH:
        canvas = cv2.resize(canvas, (STREAM_WIDTH, round(h * STREAM_WIDTH / w)), interpolation=cv2.INTER_AREA)
    for hand in result.hands:
        points = hand.image_pts.copy()
        if mirror:
            points[:, 0] = 1 - points[:, 0]
        renderer.draw_hand(canvas, replace(hand, image_pts=points))
    return canvas


def _background(task: Callable[[], None]) -> None:
    threading.Thread(target=task, daemon=True).start()


def run(args: argparse.Namespace) -> int:
    paths = Paths(
        args.data, args.sign_model, args.data / "vocabulary.txt", args.dictionary, args.lexicon, args.personal
    )
    session = Session(paths, mirror=not args.no_mirror)
    hub = Hub(secrets.token_urlsafe(18))
    hub.tracks = args.tracks
    if paths.dictionary.exists():
        try:
            hub.dictionary = mnsl.Dictionary.load(paths.dictionary)
        except (OSError, ValueError, KeyError) as exc:
            session.dictionary_message = str(exc)
    if hub.dictionary is None and not args.offline:
        session.dictionary_busy = True
        session.dictionary_message = "Толь бичиг татаж байна…"
        print("Downloading the mnsl.mn dictionary listing (titles and video links, once)...")
        _background(lambda: session.update_dictionary(hub))

    server = make_server(hub, args.port)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"Studio: {url}   (Ctrl+C to stop)")
    if not args.no_browser:
        webbrowser.open(url)

    # Scan for a second hand often: two-handed dictionary signs were tracked the same way.
    cfg = Config(classifier="rules", second_hand_scan_interval=2)
    if args.model:
        cfg.model_path = args.model
    face_model = args.face_model or PROJECT_ROOT / "models" / "face_detector.tflite"
    faces = FaceDetector(face_model) if face_model.exists() else None
    if faces is None:
        session.lexicon_message = "Нүүр илрүүлэх загвар алга: bash scripts/download_model.sh"
    renderer = Renderer(cfg)
    renderer.flags.show_features = False
    seen = 0
    try:
        with open_camera(
            args.camera, cfg.width, cfg.height, False, str(args.video) if args.video else None
        ) as cam:
            pipeline = Pipeline(cfg, mirrored=False, controller=False)
            try:
                while (item := cam.read()) is not None:
                    frame, ts = item
                    seen += 1
                    aspect = frame.shape[1] / frame.shape[0]
                    result = pipeline.process(frame, ts)
                    face = faces.detect(frame, ts) if faces is not None else None
                    while not hub.actions.empty():
                        session.apply(hub.actions.get_nowait(), hub, _background)
                    if seen % LEXICON_CHECK_FRAMES == 0 and session.lexicon_changed():
                        session.reload_lexicon()
                    session.step(ts, result, aspect, face)
                    annotated = render(frame, result, session.mirror, renderer)
                    ok, jpeg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                    hub.publish(jpeg.tobytes() if ok else None, session.state(result, aspect, hub))
                    if args.video:
                        time.sleep(0.03)  # play files at roughly camera speed
            finally:
                pipeline.close()
                if faces is not None:
                    faces.close()
    except KeyboardInterrupt:
        pass
    finally:
        hub.close()
        server.shutdown()
        server.server_close()
    print(f"{seen} frames. Text: {' '.join(session.transcript.words)}")
    return 0 if seen else 1


def main(argv: Sequence[str]) -> int:
    p = argparse.ArgumentParser(
        prog="handtracker studio",
        description="Two-way Mongolian Sign Language studio in your browser: "
        "sign -> Mongolian speech, Mongolian speech or text -> mnsl.mn sign videos.",
    )
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--video", type=Path, help="local video file instead of the camera")
    p.add_argument("--port", type=int, default=8765, help="local port (0 picks a free one)")
    p.add_argument("--no-browser", action="store_true", help="don't open the page automatically")
    p.add_argument("--no-mirror", action="store_true")
    p.add_argument("--offline", action="store_true", help="don't download the dictionary listing")
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--sign-model", type=Path, default=MODEL)
    p.add_argument("--dictionary", type=Path, default=mnsl.INDEX_PATH)
    p.add_argument("--model", type=Path, help="path to hand_landmarker.task")
    p.add_argument("--face-model", type=Path, help="path to face_detector.tflite")
    p.add_argument("--lexicon", type=Path, default=lex.LEXICON, help="dictionary sign templates")
    p.add_argument("--personal", type=Path, default=lex.PERSONAL, help="your saved dictionary examples")
    p.add_argument(
        "--tracks", type=Path, default=lex.TRACKS, help="tracked dictionary videos (skeleton view)"
    )
    args = p.parse_args(argv)
    if args.video and not args.video.is_file():
        p.error("--video requires an existing local file")
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
    try:
        return run(args)
    except (CameraError, OSError, ValueError) as exc:
        p.exit(1, f"{exc}\n")
    except RuntimeError as exc:  # MediaPipe reports a broken model file this way
        p.exit(1, f"{exc}\nIf the hand model is damaged, run: bash scripts/download_model.sh\n")
