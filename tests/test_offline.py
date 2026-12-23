"""Offline means offline: these run whole studio cycles with every way out of the computer blocked."""

import socket
import urllib.request

import pytest

from handtracker import mnsl
from handtracker.studio import app as studio_app
from handtracker.studio.server import Hub
from test_mnsl import make_dictionary
from test_studio import Clock, perform, record, state


@pytest.fixture
def no_network(monkeypatch):
    """Fail loudly on any outgoing connection, name lookup or URL request."""
    attempts = []

    def blocked(*args, **_kwargs):
        attempts.append(args)
        raise AssertionError(f"network access: {args}")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)
    monkeypatch.setattr(urllib.request, "urlopen", blocked)
    yield attempts
    mnsl.set_offline(False)


def full_cycle(session):
    clock = Clock()
    record(session, clock, "нэг", "up")
    record(session, clock, "хоёр", "side")
    perform(session, clock, "up")
    assert session.transcript.words == ["нэг"]
    session.apply({"action": "correct", "segment": session.segment_id, "label": "хоол"})
    session.apply({"action": "scope", "value": "numbers"})
    session.apply({"action": "guided_start"})
    perform(session, clock, "side")
    session.apply({"action": "guided_stop"})
    assert session.compare()["rows"]
    segments = session.hub.dictionary.translate("Би хоол идсэн үү Бат 345")
    assert [s.kind for s in segments] == ["word", "word", "approx", "particle", "spelled", "number"]
    assert state(session)["dictionary"]["ready"]


@pytest.mark.parametrize("forced", [True, False])
def test_whole_cycle_without_network(no_network, tmp_path, forced):
    paths = studio_app.Paths.under(tmp_path)
    entries = [vars(e) for e in make_dictionary().entries]
    mnsl.save_index({"version": 1, "fetched": "x", "entries": entries}, paths.dictionary)
    session = studio_app.Session(paths, Hub("t"), forced_offline=forced, start=lambda task: task())
    if not forced:
        session.apply({"action": "setting", "key": "offline", "value": True})
    studio_app.load_dictionary(session)
    assert state(session)["offline"] is True
    assert session.hub.offline
    full_cycle(session)
    session.apply({"action": "dictionary_update"})
    assert "Офлайн" in session.dictionary_message
    assert not session.dictionary_busy
    assert no_network == []


def test_nothing_is_downloaded_without_being_asked(no_network, tmp_path):
    """Even online, starting the studio without a dictionary must not fetch one."""
    session = studio_app.Session(studio_app.Paths.under(tmp_path), Hub("t"))
    studio_app.load_dictionary(session)
    assert not session.offline
    assert session.hub.dictionary is None
    assert not state(session)["dictionary"]["busy"]
    assert no_network == []


def test_offline_flag_cannot_be_turned_off_from_the_page(tmp_path):
    session = studio_app.Session(studio_app.Paths.under(tmp_path), Hub("t"), forced_offline=True)
    session.apply({"action": "setting", "key": "offline", "value": False})
    assert session.offline
    assert "--offline" in session.settings_message
    session.apply({"action": "reset_settings"})
    assert mnsl.is_offline()
    mnsl.set_offline(False)


def test_offline_setting_survives_a_restart(tmp_path):
    paths = studio_app.Paths.under(tmp_path)
    session = studio_app.Session(paths, Hub("t"))
    session.apply({"action": "setting", "key": "offline", "value": True})
    mnsl.set_offline(False)
    again = studio_app.Session(paths, Hub("t"), studio_app.StudioSettings.load(paths.settings))
    assert again.offline
    assert mnsl.is_offline()
    again.apply({"action": "setting", "key": "offline", "value": False})
    assert not mnsl.is_offline()


def test_download_is_refused_offline(no_network, monkeypatch):
    mnsl.set_offline(True)
    with pytest.raises(mnsl.OfflineError, match="Offline"):
        mnsl.http_get_json("https://mnsl.mn/x")
    mnsl.set_offline(False)
    monkeypatch.setenv(mnsl.OFFLINE_ENV, "1")
    with pytest.raises(OSError, match="Offline"):
        mnsl.fetch_index(delay=0, progress=lambda _m: None)
    monkeypatch.setenv(mnsl.OFFLINE_ENV, "0")
    assert not mnsl.is_offline()
    assert no_network == []
