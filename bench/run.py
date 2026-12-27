"""Measure standard Whisper against a personal model for one TORGO speaker.

python bench/run.py base M01,M02      standard model only
python bench/run.py train M01 [name] [key=value ...]   train on this speaker, then score. limit=50 uses 50 clips.
"""
import json
import random
import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from bench.torgo import DATA
from heard.audio import load
from heard.fetch import BASE
from heard.model import Recognizer
from heard.score import key, wer
from heard.store import HOME

RUNS = HOME / "bench"


def summarize(rec, items, said):
    rows = [dict(id=i["id"], text=i["text"], heard=h) for i, h in zip(items, said)]
    def rate(pick):
        got = [(r["text"], r["heard"]) for r in rows if pick(len(key(r["text"]).split()))]
        return dict(clips=len(got), wer=wer(got, rec.normalize))
    return dict(all=rate(lambda n: True), words=rate(lambda n: n == 1), sentences=rate(lambda n: n > 1), rows=rows)


def main():
    for who in sys.argv[2].split(","):
        one(sys.argv[1], who)


def one(mode, who):
    rest = sys.argv[3:]
    name = rest[0] if rest and "=" not in rest[0] else "default"
    opts = dict(a.split("=", 1) for a in rest if "=" in a)
    base, limit = opts.pop("base", BASE), int(opts.pop("limit", 0))
    opts = {k: float(v) if k in ("lr", "warmup") else int(v) for k, v in opts.items()}
    data = json.loads((DATA / "manifest.json").read_text())[who]
    test = [load(i["wav"]) for i in data["test"]]
    rec, info = Recognizer(base), {}
    tag = base.split("/")[-1]
    if mode == "train":
        train = data["train"]
        if limit:
            train = random.Random(3).sample(train, min(limit, len(train)))
        out = RUNS / "adapters" / tag / name / who
        info = rec.train([load(i["wav"]) for i in train], [i["text"] for i in train], out,
                         lambda d, t, l: d % 40 == 0 and print(f"{who} {d}/{t} loss {l:.3f}", flush=True), **opts)
    else:
        name = "standard"
    result = dict(speaker=who, model=tag, run=name, **info, **summarize(rec, data["test"], rec.transcribe(test)))
    path = RUNS / "results" / f"{tag}--{name}--{who}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1))
    print(who, tag, name, {k: (v["clips"], v["wer"] and round(v["wer"], 3)) for k, v in result.items() if k in ("all", "words", "sentences")},
          info.get("seconds"), "s training")


if __name__ == "__main__":
    main()
