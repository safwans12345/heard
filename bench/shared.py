"""Does learning from other people first help? Train Whisper on a pool of other voices, then on one person.

python bench/shared.py M02,F03 NAME pool=torgo|normal|josh|torgo+josh... [inner=1] [epochs=1] [lr=1e-4] [limit=1750] [direct=1]
No clip in the pool shares wording with the person's test sentences, and none is from that person.
direct=1 also trains on the person alone, for comparison on the same split.
"""
import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.run import RUNS, summarize
from bench.torgo import DATA, inner_split, twin
from heard.audio import load
from heard.model import Recognizer
from heard.score import key
from heard.store import HOME

TAG = "whisper-large-v3-turbo"


def josh():
    root = HOME / "datasets/josh/data/train"
    for r in csv.DictReader(open(root / "metadata.csv")):
        if r["redacted"] != "yes":  # silenced words would teach it to skip speech
            yield dict(id=f"josh/{r['file_name']}", text=r["transcription"], wav=str(root / r["file_name"]))


def pool(kinds, who, held):
    """Other people's clips, minus anything worded like the sentences this person is tested on."""
    data, out = json.loads((DATA / "manifest.json").read_text()), []
    for kind in kinds:
        if kind == "torgo":
            out += [i for w, d in data.items() if w != who for i in d["train"] + d["test"]]
        elif kind == "normal":
            out += json.loads((DATA / "controls.json").read_text())
        elif kind == "josh":
            out += list(josh())
    texts = {i["text"] for i in held}
    keys, safe = {key(t) for t in texts}, {}
    for t in {i["text"] for i in out}:
        safe[t] = key(t) not in keys and not any(twin(t, h) for h in texts)
    return [i for i in out if safe[i["text"]]]


def save(name, who, items, said, info):
    r = dict(speaker=who, model=TAG, run=name, **info, **summarize(rec, items, said))
    (RUNS / "results" / f"{TAG}--{name}--{who}.json").write_text(json.dumps(r, indent=1))
    print(who, name, {k: (r[k]["clips"], r[k]["wer"] and round(r[k]["wer"], 3)) for k in ("all", "words", "sentences")},
          info.get("seconds"), flush=True)


def main():
    global rec
    name, o = sys.argv[2], dict(a.split("=", 1) for a in sys.argv[3:])
    inner, end = int(o.get("inner", 0)), "-inner" if int(o.get("inner", 0)) else ""
    data = json.loads((DATA / "manifest.json").read_text())
    for who in sys.argv[1].split(","):
        train, test = data[who]["train"], data[who]["test"]
        others = pool(o["pool"].split("+"), who, data[who]["test"] + (inner_split(train)[1] if inner else []))
        if n := int(o.get("limit", 0)):
            others = random.Random(3).sample(others, min(n, len(others)))
        if inner:
            train, test = inner_split(train)
        sounds, own, texts = [load(i["wav"]) for i in test], [load(i["wav"]) for i in train], [i["text"] for i in train]
        if int(o.get("direct", 0)):
            rec = Recognizer()
            save("standard" + end, who, test, rec.transcribe(sounds), {})
            save("v1" + end, who, test, *reversed((rec.train(own, texts, RUNS / "adapters" / TAG / ("v1" + end) / who), rec.transcribe(sounds))))
        say = lambda d, t, l: d % 50 == 0 and print(f"{who} {d}/{t} loss {l:.3f}", flush=True)
        rec, place = Recognizer(), RUNS / "adapters" / TAG / (name + end)
        info = rec.train([load(i["wav"]) for i in others], [i["text"] for i in others], place / f"{who}-pool", say,
                         epochs=int(o.get("epochs", 1)), lr=float(o.get("lr", 1e-4)))
        save(name + "-pool" + end, who, test, rec.transcribe(sounds), info)
        info = rec.train(own, texts, place / who)
        save(name + end, who, test, rec.transcribe(sounds), info)


if __name__ == "__main__":
    main()
