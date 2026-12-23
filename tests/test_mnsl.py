import json

import pytest

from handtracker import mnsl
from handtracker.mnsl import Dictionary, compose_number, entry_from_post, parse_title, video_url

UPLOADS = "https://mnsl.mn/wp-content/uploads/2024/08/"
TERMS = {125: "1H", 126: "2H", 4: "G1.1", 128: "1.1. Түгээмэл хэрэглэдэг дохио"}


def post(pid, title, video, link="https://mnsl.mn/ug/x/", **taxonomies):
    content = (
        f'<figure class="wp-block-video"><video controls muted src="{video}" playsinline></video></figure>'
    )
    return {
        "id": pid,
        "title": {"rendered": title},
        "link": link,
        "content": {"rendered": content},
        **taxonomies,
    }


WORDS = [
    post(1, "28. сайн байна уу?", UPLOADS + "0028.mp4", negesvelhoyorgar=[125], sedev=[128]),
    post(2, "987. би", UPLOADS + "0987.mp4"),
    post(3, "9. унших", UPLOADS + "0009.mp4"),
    post(4, "855. уулзах, учрах", UPLOADS + "0855.mp4"),
    post(5, "778. хоол", UPLOADS + "0778.mp4", garynkhelber=[4]),
    post(6, "175. идэх (шатахуун, мөнгө), шамшигдуулах", UPLOADS + "0175.mp4"),
    post(7, "431. идэх, зооглох, хооллох", UPLOADS + "0431.mp4"),
    post(8, "1301. тулд, гэж байна, -аар4, гээд", UPLOADS + "1301.mp4"),
    post(9, "100. хоног", UPLOADS + "0100.mp4"),
    post(10, "<b>broken</b>", ""),
]
NUMBERS = [
    post(20, "1. нэг", UPLOADS + "1.mp4"),
    post(21, "5. тав", UPLOADS + "5.mp4"),
    post(22, "15. арван тав (1)", UPLOADS + "15_1.mp4"),
    post(23, "15. арван тав (2)", UPLOADS + "15_2.mp4"),
    post(24, "40. дөч", UPLOADS + "40.mp4"),
    post(25, "300. гурван зуу", UPLOADS + "300.mp4"),
    post(26, "1,000. мянга", UPLOADS + "1000.mp4"),
    post(27, "та хоёр", UPLOADS + "ta2.mp4"),
]
LETTERS = [post(30 + i, ch, f"{UPLOADS}{i}.-{ch}.mp4") for i, ch in enumerate("АБТНОМЫГ")]


def make_dictionary():
    entries = []
    for rows, kind in ((WORDS, "word"), (NUMBERS, "number"), (LETTERS, "letter")):
        entries += [e for row in rows if (e := entry_from_post(row, kind, TERMS))]
    return Dictionary(entries, "2026-12-04")


@pytest.fixture
def dictionary():
    return make_dictionary()


@pytest.mark.parametrize(
    ("title", "kind", "expected"),
    [
        ("1396. мартах, умартах, төсөөрөх", "word", (["мартах", "умартах", "төсөөрөх"], None, None)),
        ("1394. хатах (хуурай болох)", "word", (["хатах"], None, None)),
        ("1388.  улирал", "word", (["улирал"], None, None)),
        ("1301. тулд, -аар4, гээд", "word", (["тулд", "гээд"], None, None)),
        ("90,000. ерэн мянга (2)", "number", (["ерэн мянга"], 90000, 2)),
        ("15. арван тав 1", "number", (["арван тав"], 15, 1)),
        ("28. сайн байна уу?", "word", (["сайн байна уу"], None, None)),
        ("826. ямар (утга, тайлбар), юу", "word", (["ямар", "юу"], None, None)),
        ("Америк &#8211; улс", "word", (["америк улс"], None, None)),
    ],
)
def test_parse_title(title, kind, expected):
    assert parse_title(title, kind) == expected


def test_video_url_and_entry():
    assert video_url('<video poster="a.jpg" src="https://x/a.mp4">') == "https://x/a.mp4"
    assert video_url("<p>none</p>") is None
    entry = entry_from_post(WORDS[0], "word", TERMS)
    assert entry is not None
    assert (entry.hands, entry.topics, entry.label) == (1, [TERMS[128]], "сайн байна уу")
    assert entry_from_post(WORDS[-1], "word", TERMS) is None


def test_translate_words_phrases_and_particles(dictionary):
    segments = dictionary.translate("Сайн байна уу? Би хоол идсэн үү")
    assert [(s.kind, s.text) for s in segments] == [
        ("word", "сайн байна уу"),
        ("word", "би"),
        ("word", "хоол"),
        ("approx", "идсэн"),
        ("particle", "үү"),
    ]
    # The plain "идэх" entry wins over the figurative one with a usage note.
    assert segments[3].items[0].title == "431. идэх, зооглох, хооллох"
    assert segments[3].items[0].alternatives == 1


@pytest.mark.parametrize(
    ("word", "stem"),
    [("уншсан", "унших"), ("уулзъя", "уулзах"), ("хоногт", "хоног"), ("хоолоо", "хоол"), ("ном", None)],
)
def test_stem(dictionary, word, stem):
    assert dictionary.stem(word) == stem


def test_numbers(dictionary):
    exact, composed, digits = dictionary.translate("15 1345 7")
    assert exact.kind == "number"
    assert exact.items[0].video.endswith("15_1.mp4")
    assert [i.label for i in composed.items] == ["1,000", "300", "40", "5"]
    assert composed.note == "1,000 + 300 + 40 + 5"
    assert digits.items == []
    assert digits.note == "digit by digit"
    assert compose_number(0, [0, 1]) == [0]
    assert compose_number(7, [5]) == []


def test_fingerspelling_and_missing(dictionary):
    name, latin = dictionary.translate("Бат hello")
    assert name.kind == "spelled"
    assert [i.label for i in name.items] == ["Б", "А", "Т"]
    assert latin.kind == "missing"
    assert latin.items == []
    partly = dictionary.spell("баяр")
    assert partly.note == "no video for: я р"


def test_number_words_and_search(dictionary):
    assert dictionary.translate("та хоёр")[0].items[0].video.endswith("ta2.mp4")
    assert dictionary.translate("нэг")[0].kind == "word"
    assert [item.label for item in dictionary.search("хоо")] == ["хоол", "хооллох"]
    assert [item.label for item in dictionary.search("лох")] == ["зооглох", "хооллох"]
    assert dictionary.search("") == []
    assert dictionary.lookup("ХООЛ")[0].title == "778. хоол"


def test_fetch_save_load_roundtrip(tmp_path):
    pages = {
        "negesvelhoyorgar": [[{"id": 125, "name": "1H"}]],
        "garynkhelber": [[{"id": 4, "name": "G1.1"}]],
        "sedev": [[{"id": 128, "name": TERMS[128]}]],
        "ug": [WORDS[:5], WORDS[5:]],
        "too": [NUMBERS],
        "khuruu-useg": [LETTERS],
    }
    calls = []

    def get_json(url):
        calls.append(url)
        name = url.split("/wp/v2/")[1].split("?")[0]
        page = int(url.rsplit("page=", 1)[1])
        return pages[name][page - 1], len(pages[name])

    index = mnsl.fetch_index(get_json, delay=0, progress=lambda _m: None)
    assert sum("/ug?" in c for c in calls) == 2
    path = mnsl.save_index(index, tmp_path / "index.json")
    loaded = Dictionary.load(path)
    assert len(loaded) == len(make_dictionary())
    assert loaded.translate("хоол")[0].items[0].video == UPLOADS + "0778.mp4"

    data = json.loads(path.read_text(encoding="utf-8"))
    data["version"] = 0
    with pytest.raises(ValueError, match="Outdated"):
        Dictionary.from_json(data)
    pages["khuruu-useg"] = [[]]
    with pytest.raises(ValueError, match="letters"):
        mnsl.fetch_index(get_json, delay=0, progress=lambda _m: None)


def test_cli(tmp_path, capsys, monkeypatch):
    index_path = tmp_path / "index.json"
    with pytest.raises(SystemExit) as exc:
        mnsl.main(["--index", str(index_path), "search", "x"])
    assert exc.value.code == 1

    entries = [vars(e) for e in make_dictionary().entries]
    monkeypatch.setattr(mnsl, "fetch_index", lambda: {"version": 1, "fetched": "now", "entries": entries})
    assert mnsl.main(["--index", str(index_path), "update"]) == 0
    assert "word signs" in capsys.readouterr().out
    assert mnsl.main(["--index", str(index_path), "translate", "би", "Бат", "15"]) == 0
    out = capsys.readouterr().out
    assert "[word] би" in out
    assert "[spelled] бат" in out
    assert "[number] 15" in out
    assert mnsl.main(["--index", str(index_path), "search", "хоо"]) == 0
    assert "хоол" in capsys.readouterr().out


def test_local_video_needs_a_saved_file(tmp_path):
    assert mnsl.local_video(tmp_path, 5) is None
    (tmp_path / "5.mp4").write_bytes(b"x")
    assert mnsl.local_video(tmp_path, 5) == tmp_path / "5.mp4"
    (tmp_path / "6.mp4").mkdir()
    assert mnsl.local_video(tmp_path, 6) is None


def test_cli_survives_a_console_without_cyrillic(tmp_path, monkeypatch):
    import io
    import sys

    index = {"version": 1, "fetched": "now", "entries": [vars(e) for e in make_dictionary().entries]}
    path = mnsl.save_index(index, tmp_path / "index.json")
    buffer = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(buffer, encoding="cp1252"))
    assert mnsl.main(["--index", str(path), "translate", "хоол"]) == 0
    sys.stdout.flush()
    assert b"[word]" in buffer.getvalue()
