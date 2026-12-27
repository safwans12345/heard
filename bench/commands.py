"""How well are voice commands spotted? Uses words each TORGO speaker happened to record more than once.

Each round picks some words as commands, gives Heard one or two recordings of each, then plays another recording
of each command, other single words and whole sentences. The settings came from M02 and F03 only.
    bench/commands.py score M01,M04     bench/commands.py table"""
import json
import random
import sys

import numpy as np

from bench.torgo import DATA
from heard import audio
from heard.commands import SURE, Listener, choose, distances, trim
from heard.score import key

HOLD = DATA.parent.parent / "bench" / "commands"
TUNING, TESTS = ("M02", "F03"), ("F01", "F04", "M01", "M03", "M04", "M05")


def mfcc(x):
    """The usual small-program method, for comparison: 13 MFCCs and their changes, normalized per clip."""
    import torch
    import torchaudio
    c = torchaudio.transforms.MFCC(16000, 13, melkwargs=dict(n_fft=400, hop_length=640, n_mels=26))(torch.tensor(trim(x)))
    d = torchaudio.functional.compute_deltas
    v = torch.cat([c, d(c), d(d(c))]).T.numpy()
    return (v - v.mean(0)) / (v.std(0) + 1e-6)


def measure(who, listener):
    """Every distance and word score the rounds will need."""
    m, rng = json.loads((DATA / "manifest.json").read_text())[who], random.Random(5)
    clips = [dict(i, k=key(i["text"])) for i in sorted(m["train"] + m["test"], key=lambda i: i["id"]) if i["seconds"] < 12]
    all_ = [i["k"] for i in clips]
    short = [i for i in clips if len(i["k"].split()) <= 2]
    rep = [i for i in short if all_.count(i["k"]) > 1]
    once, long = [i for i in short if all_.count(i["k"]) == 1], [i for i in clips if len(i["k"].split()) > 3]
    items = rep + rng.sample(once, min(100, len(once))) + rng.sample(long, min(40, len(long)))
    words, xs = sorted({i["k"] for i in rep}), [audio.load(i["wav"]) for i in items]
    heard = [listener.hear(x, words) for x in xs]
    apart = [distances([h[0][c] for h in heard[: len(rep)]], [h[0][c] for h in heard]) for c in range(3)]
    old = [mfcc(x) for x in xs]
    return dict(text=[i["k"] for i in items], reps=len(rep), words=words, apart=apart, fits=np.array([h[1] for h in heard]),
                mfcc=distances(old[: len(rep)], old))


def rounds(d, many=10, recordings=1, worded=True, sure=SURE["both"], n=150, least=1):
    rng, T = random.Random(2), d["text"]
    has = {w: [i for i in range(d["reps"]) if T[i] == w] for w in d["words"]}
    words = [w for w in d["words"] if len(has[w]) > max(least, recordings)]
    if len(words) < many:
        return None
    short, long = [i for i, t in enumerate(T) if len(t.split()) <= 2], [i for i, t in enumerate(T) if len(t.split()) > 3]
    out = dict(right=[], wrong=[], word=[], sentence=[], pick=[], old=[])
    for _ in range(n):
        names = rng.sample(words, many)
        draw = [rng.sample(has[w], recordings + 1) for w in names]
        cols = [d["words"].index(w) for w in names]

        def spot(t, sure):
            apart = [[c[g[:-1], t] for g in draw] for c in d["apart"]]
            return choose(apart, list(d["fits"][t][cols]) if worded else None, sure)[0]
        for k, g in enumerate(draw):
            got = spot(g[-1], sure)
            out["right"].append(got == k)
            out["wrong"].append(got not in (None, k))
            out["pick"].append(spot(g[-1], -1) == k)
            out["old"].append(int(np.argmin([d["mfcc"][h[:-1], g[-1]].mean() for h in draw])) == k)
        out["word"] += [spot(t, sure) is not None for t in [i for i in rng.sample(short, 40) if T[i] not in names][:20]]
        out["sentence"] += [spot(t, sure) is not None for t in rng.sample(long, min(10, len(long)))]
    return {k: float(np.mean(v)) for k, v in out.items()}


TESTED = {"10 commands": {}, "10 commands, commands only": dict(sure=SURE["only"]), "10 commands, no written word": dict(worded=False),
          "5 commands": dict(many=5), "20 commands": dict(many=20),
          "10 commands with 3+ recordings, 1 used": dict(least=2), "10 commands with 3+ recordings, 2 used": dict(least=2, recordings=2)}


def score(people):
    from heard.model import Recognizer
    from heard.second import Second
    listener = Listener(Recognizer(), Second())
    HOLD.mkdir(parents=True, exist_ok=True)
    for who in people.split(","):
        d = measure(who, listener)
        got = {name: rounds(d, **kw) for name, kw in TESTED.items()}
        (HOLD / f"{who}.json").write_text(json.dumps(dict(words=len(d["words"]), **got), indent=1))
        print(who, len(d["words"]), "repeated words;", {k: round(v, 3) for k, v in (got["10 commands"] or {}).items()}, flush=True)


def table():
    for name in TESTED:
        print(f"\n{name}\n{'':10s}{'best of all':>12s}{'old method':>12s}{'done':>8s}{'wrong one':>11s}{'other word':>12s}{'sentence':>10s}")
        for group in (TUNING, TESTS):
            rows = {w: json.loads(p.read_text())[name] for w in group if (p := HOLD / f"{w}.json").exists()}
            rows = {w: r for w, r in rows.items() if r}
            if rows:
                rows["average"] = {k: np.mean([r[k] for r in rows.values()]) for k in next(iter(rows.values()))}
            for w, r in rows.items():
                print(f"{w:10s}{r['pick']:12.1%}{r['old']:12.1%}{r['right']:8.1%}{r['wrong']:11.1%}{r['word']:12.1%}{r['sentence']:10.1%}")


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
