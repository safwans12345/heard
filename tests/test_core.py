import numpy as np

from bench.torgo import split, spoken, twin
from heard.audio import problem
from heard.score import key, wer

low = str.lower


def test_wer_counts_wrong_missing_and_extra_words():
    assert wer([("a b c d", "a x c d")], low) == 0.25
    assert wer([("a b c d", "a b")], low) == 0.5
    assert wer([("a b", "a b c d")], low) == 1.0
    assert wer([("a b", ""), ("c d", "c d")], low) == 0.5
    assert wer([], low) is None


def test_no_test_sentence_is_ever_trained_on():
    items = [dict(text=t) for w in range(40) for t in (f"word{w}", f"Say word{w} now.", f"say word{w} now")]
    train, test = split(items)
    assert len(train) + len(test) == len(items)
    assert not {key(i["text"]) for i in train} & {key(i["text"]) for i in test}
    assert any(" " not in i["text"] for i in test) and any(" " in i["text"] for i in test)


def test_unreadable_prompts_are_dropped():
    assert spoken("input/images/x.jpg") is None
    assert spoken("[say Ah-P-Eee repeatedly]") is None
    assert spoken("  The quick  brown fox. ") == "The quick brown fox."


def test_bad_clips_are_explained():
    assert "too short" in problem(np.zeros(100))
    assert "couldn't hear" in problem(np.zeros(16000))
    assert "30 seconds" in problem(np.ones(16000 * 31))
    assert problem(np.ones(16000) * 0.1) is None


def test_near_twins_are_spotted():
    assert twin("upon our little organ today", "Upon our small organ today.")
    assert not twin("sip", "sip it") and not twin("Turn the lights off", "I was conscious all the time")


def test_every_clip_is_used_once_and_memory_stays_bounded():
    from heard.model import MICRO, listen_for, portions
    clips = [np.zeros(int(16000 * s)) for s in (1, 29, 2, 3, 12, 0.5, 9, 2)]
    parts = list(portions(range(8), clips))
    assert sorted(k for p in parts for k in p) == list(range(8))
    assert all(len(p) == 1 or len(p) * listen_for([clips[k] for k in p]) <= MICRO for p in parts)
