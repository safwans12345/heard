import re
from pathlib import Path

import numpy as np
import pytest

from heard import keys
from heard.commands import Spotter, choose, distances, trim
from tests.test_app import client, new, wav  # noqa: F401


def far(*each):
    """Distances from a new sound to three recordings of each command, the same for every clue."""
    whisper = [np.array([0.002 * e] * 3) for e in each]
    return [whisper, [np.array([0.3 * e] * 3) for e in each], [np.array([0.3 * e] * 3) for e in each]]


def test_the_closest_command_wins_only_if_it_is_clearly_closer():
    assert choose(far(0.1, 1, 1))[0] == 0
    assert choose(far(1, 1, 1))[0] is None
    assert choose(far(1, 0.1, 0.1))[0] is None  # two alike: ask again, don't guess


def test_the_written_word_counts_when_there_is_one():
    apart = far(0.8, 0.8, 1)
    assert choose(apart, [0, -40, -40])[1] > choose(apart)[1]
    assert choose(apart, [None, -40, None])[0] != 1


def test_time_stretching_does_not_matter_much():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(12, 8)), rng.normal(size=(12, 8))
    near, other = distances([a], [np.repeat(a, 2, axis=0), b])[0]
    assert near < 0.01 < other


def test_quiet_ends_are_cut():
    x = np.concatenate([np.zeros(16000), np.sin(np.arange(8000) / 5), np.zeros(16000)]).astype("float32")
    assert 8000 <= len(trim(x)) <= 8000 + 2 * 1600 + 640


def test_long_speech_is_never_a_command():
    class Deaf:
        def hear(self, *a):
            raise AssertionError("should not be asked")
    long = np.sin(np.arange(16000 * 7) / 5).astype("float32")
    assert Spotter(Deaf(), [], None, {}).spot(long) == (None, 0.0)


def add(client, vid, **over):
    return client.post(f"/api/voices/{vid}/commands", json={**dict(name="Send", said="send", does="press", value="return"), **over})


def test_make_record_and_delete_a_command(client):
    vid = new(client)
    c = add(client, vid).json()
    at = f"/api/voices/{vid}/commands/{c['id']}"
    ids = [client.post(f"{at}/samples", content=wav()).json()["id"] for _ in range(2)]
    assert client.post(f"{at}/samples", content=wav(6)).status_code == 400
    client.delete(f"{at}/samples/{ids[0]}")
    assert client.get(f"/api/voices/{vid}/commands").json()[0]["samples"] == ids[1:]
    assert client.delete(f"{at}/samples/..%2fcommand").status_code == 404
    client.delete(at)
    assert client.get(f"/api/voices/{vid}/commands").json() == [] and client.delete(at).status_code == 404


@pytest.mark.parametrize("bad", [dict(does="press", value="quit everything"), dict(does="shell", value="ls"), dict(name=" "), dict(does="type", value=" ")])
def test_commands_can_only_do_the_listed_things(client, bad):
    assert add(client, new(client), **bad).status_code in (400, 422)


def test_a_command_or_the_words(client, monkeypatch):
    from heard import server
    vid = new(client)
    client.patch(f"/api/voices/{vid}/settings", json={"pause": 4})

    class Ears:
        def __init__(self, found):
            self.found = found

        def spot(self, x, sure):
            return self.found, sure

        def transcribe(self, clips):
            return ["Hello there."]
    monkeypatch.setattr(server, "recognizer", lambda v: Ears(None))
    act = lambda: client.post(f"/api/voices/{vid}/act", content=wav()).json()
    monkeypatch.setattr(server, "spotter", lambda v: None)
    assert act() == dict(text="Hello there.")
    monkeypatch.setattr(server, "spotter", lambda v: Ears(dict(id="1", name="Send", does="press", value="return")))
    assert act() == dict(command=dict(name="Send", does="press", value="return"), sure=0.5)
    monkeypatch.setattr(server, "spotter", lambda v: Ears(None))
    assert act()["text"]
    client.patch(f"/api/voices/{vid}/settings", json={"only": True})
    assert "text" not in act() and act()["detail"]
    assert client.get("/api/state").json()["voices"][0]["settings"] == dict(handsFree=False, pause=4, only=True)


def test_the_typing_helper_only_works_while_it_is_on(client, monkeypatch):
    from heard import server
    vid, opened = new(client), []
    monkeypatch.setattr(keys, "launch", opened.append)
    hello = lambda: client.post("/api/keys/check", json=dict(mic=True, typing=False, listening=False)).json()
    client.delete("/api/keys")
    assert hello()["on"] is False and client.post("/api/keys/act", content=wav()).status_code == 409
    client.post(f"/api/voices/{vid}/keys")
    assert opened == [server.PORT] and hello()["on"] is True
    assert client.get("/api/state").json()["keys"] == dict(voice=vid, mic=True, typing=False, listening=False, open=True)
    assert client.post("/api/keys/check", json={}, headers={"origin": "https://evil.example"}).status_code == 403
    client.delete("/api/keys")
    assert hello()["on"] is False and client.get("/api/state").json()["keys"]["open"] is False


def test_the_page_offers_only_keys_the_helper_knows():
    code = Path(keys.SOURCE / "HeardKeys.swift").read_text()
    table = code[code.index("static let keys") : code.index("private static func read")]
    assert set(re.findall(r'"([a-z ]+)": \(', table)) == set(keys.PRESS)
