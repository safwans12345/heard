"""The second model, and both models together, on TORGO.

python bench/parakeet.py zero M01,M02 [base=MODEL]                 untrained
python bench/parakeet.py train M01 NAME [lr=1e-3 epochs=8 rank=16 limit=0 inner=1]
python bench/parakeet.py pair M01 NAME first=WHISPER_RUN second=RUN    the vote, exactly as the app does it
inner=1 scores on sentences held out of the training clips, never on the test clips. Use it to choose settings.
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.run import RUNS
from bench.torgo import DATA, inner_split
from heard.audio import load
from heard.fetch import SECOND
from heard.model import forget
from heard.score import key, wer

TAG, WHISPER = "parakeet-sap", "whisper-large-v3-turbo"


def save(name, tag, who, items, heard, info=None):
    rows = [dict(id=i["id"], text=i["text"], heard=h) for i, h in zip(items, heard)]
    def rate(pick):
        got = [(r["text"], r["heard"]) for r in rows if pick(len(key(r["text"]).split()))]
        return dict(clips=len(got), wer=wer(got, key))
    result = dict(speaker=who, model=tag, run=name, **(info or {}), all=rate(lambda n: True), words=rate(lambda n: n == 1),
                  sentences=rate(lambda n: n > 1), rows=rows)
    (RUNS / "results" / f"{tag}--{name}--{who}.json").write_text(json.dumps(result, indent=1))
    print(who, tag, name, {k: (result[k]["clips"], result[k]["wer"] and round(result[k]["wer"], 3)) for k in ("all", "words", "sentences")},
          (info or {}).get("seconds"), flush=True)


def main():
    from heard.pair import Pair
    from heard.second import Second
    mode, speakers, rest = sys.argv[1], sys.argv[2].split(","), sys.argv[3:]
    name = rest[0] if rest and "=" not in rest[0] else "zero"
    o = dict(a.split("=", 1) for a in rest if "=" in a)
    inner, limit, base = int(o.pop("inner", 0)), int(o.pop("limit", 0)), o.pop("base", SECOND)
    first, second = o.pop("first", None), o.pop("second", None)
    own = TAG if "all-syn" in base else base.split("/")[1]
    tag = "both" if mode == "pair" else own
    o = {k: float(v) if k in ("lr", "warmup") else int(v) for k, v in o.items()}
    data, end = json.loads((DATA / "manifest.json").read_text()), "-inner" if inner else ""
    rec = Second(base) if mode == "zero" else None
    for who in speakers:
        train, test = data[who]["train"], data[who]["test"]
        if inner:
            train, test = inner_split(train)
        info = None
        if mode == "train":
            if limit:
                train = random.Random(3).sample(train, min(limit, len(train)))
            rec = None
            forget()
            rec = Second(base)
            info = rec.train([load(i["wav"]) for i in train], [i["text"] for i in train], RUNS / "adapters" / tag / (name + end) / who,
                             lambda d, t, l: d % 20 == 0 and print(f"{who} {d}/{t} loss {l:.3f}", flush=True), **o)
        elif mode == "pair":
            rec = None
            forget()
            rec = Pair(RUNS / "adapters" / WHISPER / (first + end) / who, RUNS / "adapters" / own / (second + end) / who, base)
        save(name + end, tag, who, test, rec.transcribe([load(i["wav"]) for i in test]), info)


if __name__ == "__main__":
    main()
