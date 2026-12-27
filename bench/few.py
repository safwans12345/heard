"""How few recordings are enough, with and without learning from other people first?

python bench/few.py M02,F03 POOLRUN,POOLRUN 25,50 [inner=1]      POOLRUN is a run made by bench/shared.py
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import shared
from bench.run import RUNS
from bench.torgo import DATA, inner_split
from heard.audio import load
from heard.model import Recognizer

speakers, runs, sizes = sys.argv[1].split(","), sys.argv[2].split(","), [int(n) for n in sys.argv[3].split(",")]
end = "-inner" if "inner=1" in sys.argv else ""
data = json.loads((DATA / "manifest.json").read_text())
for who in speakers:
    train, test = data[who]["train"], data[who]["test"]
    if end:
        train, test = inner_split(train)
    sounds = [load(i["wav"]) for i in test]
    for n in sizes:
        own = random.Random(3).sample(train, min(n, len(train)))
        clips, texts = [load(i["wav"]) for i in own], [i["text"] for i in own]
        for run in ["direct", *runs]:
            start = None if run == "direct" else RUNS / "adapters" / shared.TAG / (run + end) / f"{who}-pool"
            shared.rec = Recognizer(adapter=start)
            name = f"{run}-n{n}{end}"
            info = shared.rec.train(clips, texts, RUNS / "adapters" / shared.TAG / name / who)
            shared.save(name, who, test, shared.rec.transcribe(sounds), info)
