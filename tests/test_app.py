import io
import json

import numpy as np
import pytest
import soundfile as sf


@pytest.fixture
def client(tmp_path, monkeypatch):
    from heard import server, store
    monkeypatch.setattr(store, "HOME", tmp_path)
    server.job.clear()
    server.job.update(state="idle")
    monkeypatch.setitem(server.model, "state", "ready")
    from fastapi.testclient import TestClient
    return TestClient(server.app)


def wav(seconds=1.0, level=0.2):
    b = io.BytesIO()
    sf.write(b, level * np.sin(np.arange(int(48000 * seconds)) / 20), 48000, format="WAV")
    return b.getvalue()


def new(client):
    return client.post("/api/voices", json={"name": "Test"}).json()["id"]


def fill(client, vid, n=60):
    for i in range(n):
        assert client.post(f"/api/voices/{vid}/clips", params={"text": f"Sentence number {i}"}, content=wav()).status_code == 200


def test_record_fix_delete(client):
    vid = new(client)
    c = client.post(f"/api/voices/{vid}/clips", params={"text": "Hello there"}, content=wav()).json()
    assert c["checked"] and c["seconds"] == 1.0
    assert client.patch(f"/api/voices/{vid}/clips/{c['id']}", json={"text": "Hello you"}).json()["text"] == "Hello you"
    assert client.patch(f"/api/voices/{vid}/clips/{c['id']}", json={"text": " ?! "}).status_code == 400
    assert client.get(f"/api/voices/{vid}/clips/{c['id']}.wav").content[:4] == b"RIFF"
    client.delete(f"/api/voices/{vid}/clips/{c['id']}")
    assert client.get(f"/api/voices/{vid}/clips").json() == []


def test_unusable_recordings_are_refused(client):
    vid = new(client)
    for bad in (b"not audio", wav(0.1), wav(level=0), wav(31)):
        assert client.post(f"/api/voices/{vid}/clips", params={"text": "x"}, content=bad).status_code == 400
    assert client.get("/api/voices/..%2f..%2fetc/clips").status_code == 404


def test_other_websites_are_refused(client):
    assert client.get("/api/state", headers={"host": "evil.example"}).status_code == 403
    assert client.post("/api/voices", json={"name": "x"}, headers={"origin": "https://evil.example"}).status_code == 403


def test_unchecked_text_is_not_used_and_repeats_stay_on_one_side(client):
    from heard.score import key
    from heard.store import Voice
    vid = new(client)
    fill(client, vid, 40)
    fill(client, vid, 40)
    client.post(f"/api/voices/{vid}/clips", params={"text": "draft", "checked": False}, content=wav())
    teach, check = Voice(vid).sets()
    assert len(teach) + len(check) == 80 and check
    assert not {key(c["text"]) for c in teach} & {key(c["text"]) for c in check}


class Fake:
    """Stands in for both models."""

    def normalize(self, t):
        return t.lower()

    def transcribe(self, clips):
        return ["Sentence number x"] * len(clips)

    def train(self, clips, texts, out, progress, stop):
        if stop():
            return None
        out.mkdir()
        (out / "adapter.bin").write_text("x")
        progress(1, 1, 0.1)
        return dict(seconds=1)


class FakePair:
    def __init__(self, first, second):
        assert first.exists() and second.exists() and first != second

    def transcribe(self, clips):
        return list(self.answers)


@pytest.fixture
def fakes(monkeypatch):
    from heard import model, pair, second, server
    monkeypatch.setattr(model, "Recognizer", Fake)
    monkeypatch.setattr(second, "Second", Fake)
    monkeypatch.setattr(pair, "Pair", FakePair)
    server.stop_asked.clear()


@pytest.mark.parametrize("right", [True, False])
def test_personal_model_is_only_kept_if_better(client, monkeypatch, fakes, right):
    from heard import server
    from heard.store import Voice
    vid = new(client)
    assert client.post(f"/api/voices/{vid}/train").status_code == 400
    fill(client, vid)
    v = Voice(vid)
    monkeypatch.setattr(FakePair, "answers", [c["text"] if right else "nothing alike" for c in v.sets()[1]], raising=False)
    server.learn(v)
    assert server.job["state"] == "done", server.job
    assert v.info["result"]["better"] is right and bool(v.adapter) is right
    assert len(list(v.dir.glob("model-*"))) == int(right)


@pytest.mark.parametrize("when", ["first", "second"])
def test_stopping_changes_nothing(client, monkeypatch, fakes, when):
    from heard import second, server
    from heard.store import Voice
    vid = new(client)
    fill(client, vid)
    if when == "first":
        server.stop_asked.set()
    else:
        monkeypatch.setattr(second, "Second", lambda: server.stop_asked.set() or Fake())
    v = Voice(vid)
    server.learn(v)
    server.stop_asked.clear()
    assert server.job["state"] == "stopped" and v.info["result"] is None and not list(v.dir.glob("model-*"))


def test_a_crash_leaves_no_half_trained_model(client, monkeypatch, fakes):
    from heard import second, server
    from heard.store import Voice
    vid = new(client)
    fill(client, vid)
    monkeypatch.setattr(second, "Second", lambda: 1 / 0)
    v = Voice(vid)
    server.learn(v)
    assert server.job["state"] == "failed" and not v.adapter and not list(v.dir.glob("model-*"))


def test_a_voice_trained_by_the_first_version_still_opens(client, monkeypatch, fakes, tmp_path):
    from heard import model, server
    from heard.store import Voice
    v = Voice(new(client))
    (v.dir / "model-1").mkdir()
    v.update(adapter="model-1")
    monkeypatch.setattr(model, "Recognizer", lambda adapter=None: ("one model", adapter))
    server.loaded.clear()
    assert server.recognizer(v) == ("one model", v.dir / "model-1")
    server.loaded.clear()


def test_the_vote_needs_both_models_to_agree():
    from heard.model import tidy
    from heard.pair import best
    guesses = [dict(text="a", first=-1, second=-9), dict(text="b", first=-3, second=-2), dict(text="c", first=-9, second=-1)]
    assert best(guesses)["text"] == "b"
    assert tidy("Yes!") == "yes" and tidy("don't  STOP") == "Don't stop."


def test_erase_removes_everything(client, tmp_path):
    vid = new(client)
    fill(client, vid, 2)
    client.delete(f"/api/voices/{vid}")
    assert not (tmp_path / "voices" / vid).exists() and json.loads(client.get("/api/state").text)["voices"] == []


def test_recording_works_before_the_model_arrives(client):
    from heard import server
    vid = new(client)
    server.model["state"] = "getting"
    assert client.post(f"/api/voices/{vid}/listen", content=wav()).status_code == 503
    fill(client, vid, 1)
