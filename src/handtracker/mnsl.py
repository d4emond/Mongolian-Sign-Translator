"""Mongolian text -> sign playlist, using the public mnsl.mn dictionary.

The dictionary (https://mnsl.mn) is a WordPress site with three public REST collections:
word signs (`ug`), numbers (`too`) and fingerspelling letters (`khuruu-useg`). Every entry
holds one demonstration video. `update` downloads only titles, page links and video links
into a local cache. Videos stay on mnsl.mn and play from there, credited to their page.

`update` is the only thing here that uses the network, and only when the user asks for it.
Everything else works from the cached listing. `set_offline(True)` (the studio's offline setting,
or HANDTRACKER_OFFLINE=1) blocks even that.

`Dictionary.translate` turns a sentence into segments:

- word:    a dictionary headword or multi-word phrase
- approx:  an inflected word matched to its dictionary stem (Mongolian adds suffixes)
- number:  digits, from the number videos (composed, e.g. 345 = 300 + 40 + 5)
- spelled: anything else, letter by letter with the fingerspelling videos
- particle: question particles (уу, үү, вэ, бэ), which MSL shows with facial expression
- missing: characters the dictionary has no video for (Latin letters, symbols)

This is a word-by-word sign gloss. It is not a grammatical MSL translation: MSL word order,
facial grammar and classifier constructions are not modelled.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

SITE = "https://mnsl.mn"
API = SITE + "/wp-json/wp/v2"
INDEX_PATH = Path("data/mnsl/index.json")
INDEX_VERSION = 1
VIDEOS = Path("data/mnsl/videos")  # optional <entry id>.mp4 files you saved yourself, for offline use
USER_AGENT = "handtracker-mnsl/0.2"

# REST collection -> entry kind.
COLLECTIONS = {"ug": "word", "too": "number", "khuruu-useg": "letter"}
FIELDS = "id,title,link,content,negesvelhoyorgar,garynkhelber,sedev"

ALPHABET = "абвгдеёжзийклмноөпрстуүфхцчшщъыьэюя"

# Inflectional endings, longest first. Stripping one exposes a candidate stem.
SUFFIXES = sorted(
    {
        # case
        "ын",
        "ийн",
        "ны",
        "ний",
        "н",
        "ы",
        "ий",
        "ыг",
        "ийг",
        "г",
        "д",
        "т",
        "нд",
        "аас",
        "ээс",
        "оос",
        "өөс",
        "наас",
        "нээс",
        "ноос",
        "нөөс",
        "иас",
        "иос",
        "аар",
        "ээр",
        "оор",
        "өөр",
        "иар",
        "иор",
        "гаар",
        "гээр",
        "гоор",
        "гөөр",
        "тай",
        "тэй",
        "той",
        "руу",
        "рүү",
        "луу",
        "лүү",
        # plural
        "ууд",
        "үүд",
        "нууд",
        "нүүд",
        "чууд",
        "чүүд",
        "ид",
        "с",
        # verb endings
        "на",
        "нэ",
        "но",
        "нө",
        "на уу",
        "лаа",
        "лээ",
        "лоо",
        "лөө",
        "сан",
        "сэн",
        "сон",
        "сөн",
        "даг",
        "дэг",
        "дог",
        "дөг",
        "ж",
        "ч",
        "в",
        "х",
        "хаар",
        "хээр",
        "хоор",
        "хөөр",
        "аарай",
        "ээрэй",
        "оорой",
        "өөрэй",
        "гаарай",
        "гээрэй",
        "сангүй",
        "сэнгүй",
        "аагүй",
        "ээгүй",
        "хгүй",
        "ъя",
        "ья",
        "ъё",
        "ьё",
        "ъе",
        "ье",
        "я",
        "е",
    },
    key=len,
    reverse=True,
)
# Dictionary verbs are listed in the -х form (мартах): try these after a stripped stem.
VERB_ENDINGS = ("ах", "эх", "ох", "өх", "их", "х")
# Question particles carry no manual sign: MSL marks questions with the face and eyebrows.
PARTICLES = {"уу", "үү", "вэ", "бэ"}
MIN_STEM = 3
MAX_PHRASE = 6


@dataclass
class Entry:
    id: int
    kind: str  # word | number | letter
    title: str
    words: list[str]
    video: str
    page: str
    value: int | None = None  # numbers only
    variant: int | None = None  # "(2)" style variant marker
    hands: int | None = None  # 1 or 2 for word signs
    shapes: list[str] = field(default_factory=list)  # hand-shape codes such as G1.1
    topics: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        return self.words[0] if self.words else self.title


@dataclass
class Item:
    label: str
    title: str
    video: str
    page: str
    kind: str
    alternatives: int = 0
    id: int = 0  # dictionary entry id (for the skeleton view)

    @classmethod
    def of(cls, entry: Entry, label: str | None = None, alternatives: int = 0) -> Item:
        label = label or entry.label
        return cls(label, entry.title, entry.video, entry.page, entry.kind, alternatives, entry.id)


@dataclass
class Segment:
    text: str
    kind: str  # word | approx | number | spelled | particle | missing
    items: list[Item]
    note: str = ""

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------- parsing


def normalize(text: str) -> str:
    """Lowercase, keep letters/digits/hyphens, collapse whitespace."""
    text = html.unescape(text).lower().replace("́", "")
    text = re.sub(r"[^\w\s-]", " ", text)
    return re.sub(r"\s+", " ", text.replace("_", " ")).strip()


def parse_title(raw: str, kind: str) -> tuple[list[str], int | None, int | None]:
    """'1396. мартах, умартах (тайлбар)' -> (['мартах', 'умартах'], value, variant).

    The leading number is the entry index for words and the numeric value for numbers.
    Parenthetical notes are dropped; a bare '(2)' becomes the variant number.
    """
    title = html.unescape(raw).strip()
    value = None
    match = re.match(r"^\s*(\d[\d,]*)\s*\.\s*(.*)$", title)
    if match:
        if kind == "number":
            value = int(match.group(1).replace(",", ""))
        title = match.group(2)
    variant_match = re.search(r"\((\d+)\)\s*$", title) or re.search(r"\s(\d+)\s*$", title)
    variant = int(variant_match.group(1)) if variant_match else None
    if variant_match:
        title = title[: variant_match.start()]
    title = re.sub(r"\([^)]*\)", " ", title)
    words = []
    for part in re.split(r"[,/;]", title):
        word = normalize(part)
        if word and not part.strip().startswith("-") and not word.isdigit():
            words.append(word)
    return words, value, variant


def video_url(content_html: str) -> str | None:
    match = re.search(r'<video[^>]*\ssrc="([^"]+)"', content_html) or re.search(
        r'src="([^"]+\.(?:mp4|webm|mov))"', content_html, re.I
    )
    return html.unescape(match.group(1)) if match else None


def entry_from_post(post: dict[str, Any], kind: str, terms: dict[int, str]) -> Entry | None:
    content = post.get("content", {}).get("rendered", "")
    video = video_url(content)
    title = post.get("title", {}).get("rendered", "")
    if not video or not title:
        return None
    words, value, variant = parse_title(title, kind)
    if kind == "letter":
        words = [normalize(title)]
    hands_terms = [terms.get(t, "") for t in post.get("negesvelhoyorgar", [])]
    hands = {"1H": 1, "2H": 2}.get(hands_terms[0]) if len(hands_terms) == 1 else None
    return Entry(
        id=int(post["id"]),
        kind=kind,
        title=html.unescape(title).strip(),
        words=words,
        video=video,
        page=urllib.parse.unquote(post.get("link", "")),
        value=value,
        variant=variant,
        hands=hands,
        shapes=[terms[t] for t in post.get("garynkhelber", []) if t in terms],
        topics=[terms[t] for t in post.get("sedev", []) if t in terms],
    )


# ---------------------------------------------------------------- fetching

GetJson = Callable[[str], tuple[Any, int]]  # url -> (decoded JSON, total pages)

OFFLINE_ENV = "HANDTRACKER_OFFLINE"
_offline = False


class OfflineError(OSError):
    """A download was asked for while offline mode is on."""


def set_offline(value: bool) -> None:
    global _offline
    _offline = value


def is_offline() -> bool:
    return _offline or os.environ.get(OFFLINE_ENV, "") not in ("", "0")


def http_get_json(url: str) -> tuple[Any, int]:
    if is_offline():
        raise OfflineError("Offline mode is on, so nothing is downloaded from mnsl.mn.")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as response:
        pages = int(response.headers.get("X-WP-TotalPages") or 1)
        return json.loads(response.read().decode("utf-8")), pages


def _collect(get_json: GetJson, base: str, delay: float) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    page, pages = 1, 1
    while page <= pages:
        sep = "&" if "?" in base else "?"
        data, pages = get_json(f"{base}{sep}per_page=100&page={page}")
        rows += data
        page += 1
        if page <= pages and delay:
            time.sleep(delay)
    return rows


def fetch_index(
    get_json: GetJson = http_get_json, delay: float = 0.2, progress: Callable[[str], None] = print
) -> dict[str, Any]:
    """Download the dictionary listing (titles and links only) from the REST API."""
    terms: dict[int, str] = {}
    for taxonomy in ("negesvelhoyorgar", "garynkhelber", "sedev"):
        progress(f"Fetching {taxonomy} terms")
        for term in _collect(get_json, f"{API}/{taxonomy}?_fields=id,name", delay):
            terms[int(term["id"])] = html.unescape(str(term["name"]))
    entries = []
    for collection, kind in COLLECTIONS.items():
        progress(f"Fetching {collection}")
        for post in _collect(get_json, f"{API}/{collection}?_fields={FIELDS}", delay):
            entry = entry_from_post(post, kind, terms)
            if entry is not None:
                entries.append(asdict(entry))
    if not any(e["kind"] == "letter" for e in entries):
        raise ValueError("The dictionary returned no fingerspelling letters. Try again later.")
    return {
        "version": INDEX_VERSION,
        "source": SITE,
        "fetched": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "entries": entries,
    }


def save_index(index: dict[str, Any], path: Path = INDEX_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{uuid4().hex}.json")
    try:
        tmp.write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


# ---------------------------------------------------------------- lookup


def local_video(folder: Path, entry_id: int) -> Path | None:
    """The video of a dictionary entry if the user keeps a copy on this computer."""
    path = folder / f"{int(entry_id)}.mp4"
    return path if path.is_file() else None


class Dictionary:
    def __init__(self, entries: Iterable[Entry], fetched: str = "") -> None:
        self.entries = list(entries)
        self.fetched = fetched
        self.words: dict[str, list[Entry]] = {}
        self.numbers: dict[int, list[Entry]] = {}
        self.letters: dict[str, Entry] = {}
        for entry in self.entries:
            if entry.kind == "letter":
                self.letters.setdefault(entry.label, entry)
                continue
            if entry.kind == "number" and entry.value is not None:
                self.numbers.setdefault(entry.value, []).append(entry)
            for word in entry.words:
                self.words.setdefault(word, []).append(entry)
        # Prefer word signs, then entries where the word is the main headword, then entries
        # without a usage note, then the first variant.
        rank = {"word": 0, "number": 1}

        def preference(entry: Entry, word: str) -> tuple[int, int, bool, int]:
            return rank.get(entry.kind, 2), entry.words.index(word), "(" in entry.title, entry.variant or 0

        for word, found in self.words.items():
            found.sort(key=lambda e, w=word: preference(e, w))  # type: ignore[misc]
        for found in self.numbers.values():
            found.sort(key=lambda e: (e.variant or 0, e.id))
        self.max_phrase = min(MAX_PHRASE, max((len(w.split()) for w in self.words), default=1))

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Dictionary:
        if data.get("version") != INDEX_VERSION:
            raise ValueError("Outdated dictionary index. Run: handtracker dictionary update")
        return cls((Entry(**row) for row in data["entries"]), str(data.get("fetched", "")))

    @classmethod
    def load(cls, path: Path = INDEX_PATH) -> Dictionary:
        return cls.from_json(json.loads(path.read_text(encoding="utf-8")))

    def __len__(self) -> int:
        return len(self.entries)

    # -- public API --

    def search(self, query: str, limit: int = 30) -> list[Item]:
        """Headwords starting with the query first, then headwords containing it."""
        q = normalize(query)
        if not q:
            return []
        starts = sorted(w for w in self.words if w.startswith(q))
        contains = sorted(w for w in self.words if q in w and not w.startswith(q))
        out = []
        for word in [*starts, *contains][:limit]:
            found = self.words[word]
            out.append(Item.of(found[0], word, len(found) - 1))
        return out

    def lookup(self, word: str) -> list[Entry]:
        return self.words.get(normalize(word), [])

    def translate(self, text: str) -> list[Segment]:
        tokens = re.findall(r"\d[\d,]*\d|\d|[^\W\d_]+(?:-[^\W\d_]+)*", text.lower())
        segments: list[Segment] = []
        i = 0
        while i < len(tokens):
            token = tokens[i]
            if token[0].isdigit():
                segments.append(self._number(token))
                i += 1
                continue
            if token in PARTICLES:
                segments.append(Segment(token, "particle", [], "question: raise eyebrows"))
                i += 1
                continue
            phrase = self._phrase(tokens, i)
            if phrase:
                n, word = phrase
                found = self.words[word]
                segments.append(Segment(word, "word", [Item.of(found[0], word, len(found) - 1)]))
                i += n
                continue
            stem = self.stem(token)
            if stem:
                found = self.words[stem]
                segments.append(
                    Segment(token, "approx", [Item.of(found[0], stem, len(found) - 1)], f"≈ {stem}")
                )
            else:
                segments.append(self.spell(token))
            i += 1
        return segments

    # -- helpers --

    def _phrase(self, tokens: Sequence[str], start: int) -> tuple[int, str] | None:
        for n in range(min(self.max_phrase, len(tokens) - start), 0, -1):
            words = tokens[start : start + n]
            if any(w[0].isdigit() for w in words):
                continue
            phrase = normalize(" ".join(words))
            if phrase in self.words:
                return n, phrase
        return None

    def stem(self, word: str) -> str | None:
        """Best dictionary headword for an inflected form, or None."""
        word = normalize(word)
        if len(word) < MIN_STEM:
            return None
        candidates = []
        for suffix in SUFFIXES:
            if word.endswith(suffix) and len(word) - len(suffix) >= MIN_STEM - 1:
                base = word[: -len(suffix)]
                candidates += [base, *(base + end for end in VERB_ENDINGS)]
                # Fleeting vowel: "номын" <- "ном", "аавын" <- "аав", "эгчийн" <- "эгч".
                if len(base) > MIN_STEM and base[-1] in "аэоөуүиы":
                    candidates.append(base[:-1])
        for candidate in candidates:
            if len(candidate) >= MIN_STEM and candidate in self.words:
                return candidate
        # Fallback: the longest headword that the word starts with, covering most of it.
        for n in range(len(word) - 1, MIN_STEM, -1):
            prefix = word[:n]
            if prefix in self.words and n >= 0.6 * len(word):
                return prefix
        return None

    def spell(self, word: str) -> Segment:
        items = []
        missing = []
        for ch in normalize(word).replace(" ", ""):
            letter = self.letters.get(ch)
            if letter:
                items.append(Item.of(letter, ch.upper()))
            elif ch != "-":
                missing.append(ch)
        if not items:
            return Segment(word, "missing", [], "no sign or letter video")
        note = f"no video for: {' '.join(missing)}" if missing else ""
        return Segment(word, "spelled", items, note)

    def _number(self, token: str) -> Segment:
        digits = re.sub(r"\D", "", token)
        value = int(digits) if digits else 0
        if value in self.numbers:
            found = self.numbers[value]
            return Segment(token, "number", [Item.of(found[0], f"{value:,}", len(found) - 1)])
        parts = compose_number(value, sorted(self.numbers))
        if not parts:
            spelled = [Item.of(self.numbers[int(d)][0], d) for d in digits if int(d) in self.numbers]
            return Segment(token, "number", spelled, "digit by digit")
        items = [Item.of(self.numbers[p][0], f"{p:,}") for p in parts]
        return Segment(token, "number", items, " + ".join(f"{p:,}" for p in parts))


def _place(value: int) -> int:
    """10 ** (trailing zeros): the decimal place a number sign covers (300 -> 100, 15 -> 1)."""
    place = 1
    while value % (place * 10) == 0:
        place *= 10
    return place


def compose_number(value: int, available: Sequence[int]) -> list[int]:
    """Split by decimal place into the dictionary's number signs: 1345 -> [1000, 300, 40, 5].

    Each part must account for everything at its place, so 7 never becomes 5 + 1 + 1.
    Returns [] when the dictionary lacks a needed sign.
    """
    if value == 0:
        return [0] if 0 in available else []
    parts = []
    rest = value
    ordered = sorted((v for v in available if v > 0), reverse=True)
    while rest:
        part = next((v for v in ordered if v <= rest and rest - v < _place(v)), None)
        if part is None:
            return []
        parts.append(part)
        rest -= part
    return parts


# ---------------------------------------------------------------- CLI


def update(path: Path = INDEX_PATH) -> Dictionary:
    index = fetch_index()
    save_index(index, path)
    dictionary = Dictionary.from_json(index)
    kinds = {k: sum(e.kind == k for e in dictionary.entries) for k in COLLECTIONS.values()}
    print(f"Saved {path}: {kinds['word']} word signs, {kinds['number']} numbers, {kinds['letter']} letters.")
    return dictionary


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="handtracker dictionary", description="Mongolian text to MSL sign videos (mnsl.mn)"
    )
    p.add_argument("--index", type=Path, default=INDEX_PATH)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("update", help="download the dictionary listing from mnsl.mn")
    tr = sub.add_parser("translate", help="print the sign playlist for Mongolian text")
    tr.add_argument("text", nargs="+")
    se = sub.add_parser("search", help="find dictionary headwords")
    se.add_argument("query")
    args = p.parse_args(argv)
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(errors="replace")  # Mongolian text must not crash a cp1252 console or pipe
    try:
        if args.command == "update":
            update(args.index)
            return 0
        if not args.index.exists():
            p.exit(1, "No dictionary index yet. Run: handtracker dictionary update\n")
        dictionary = Dictionary.load(args.index)
    except (OSError, ValueError, KeyError) as exc:
        p.exit(1, f"{exc}\n")
    if args.command == "search":
        for item in dictionary.search(args.query):
            print(f"{item.label:<28} {item.page}")
        return 0
    for segment in dictionary.translate(" ".join(args.text)):
        note = f"  ({segment.note})" if segment.note else ""
        print(f"[{segment.kind}] {segment.text}{note}")
        for item in segment.items:
            print(f"    {item.label:<12} {item.video}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
