"""Unpack TORGO and split each speaker's clips so no test sentence is ever trained on.

TORGO: Rudzicz, Namasivayam, Wolff (2012), Language Resources and Evaluation 46(4). Free for academic,
non-profit use. The audio stays in Application Support and must not be committed or redistributed.
"""
import json
import random
import re
import sys
import tarfile
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from heard.score import key
from heard.store import HOME

DATA = HOME / "datasets/torgo"
KEEP = re.compile(r"^[FM]C?\d\d/Session[^/]*/(prompts/[^/]+\.txt|wav_(head|array)Mic/[^/]+\.wav)$")
TEST_SHARE = 0.25


def unpack(name):
    out = DATA / ("controls" if "C" in name else "clips")  # FC and MC are TORGO's healthy speakers
    out.mkdir(exist_ok=True)
    n = 0
    with tarfile.open(DATA / f"{name}.tar.bz2", "r|bz2") as t:
        for m in t:
            if m.isfile() and KEEP.match(m.name) and not Path(m.name).name.startswith("._"):
                t.extract(m, out, filter="data")
                n += 1
    print(name, n, "files")


def spoken(prompt):
    """The words a prompt asks for, or None if it isn't readable text (pictures, noises, instructions)."""
    p = " ".join(prompt.split())
    if not p or ".jpg" in p.lower() or "xxx" in p.lower() or "/" in p or "[" in p or "]" in p:
        return None
    return p


def split(items, share=TEST_SHARE, seed=3):
    """Split by wording, not by clip. Single words and sentences are split separately."""
    groups = defaultdict(list)
    for it in items:
        groups[key(it["text"])].append(it)
    test = set()
    for single in (True, False):
        names = sorted(k for k in groups if (len(k.split()) == 1) == single)
        random.Random(seed).shuffle(names)
        test |= set(names[: round(len(names) * share)])
    train = [i for k, g in groups.items() if k not in test for i in g]
    held = [i for k, g in groups.items() if k in test for i in g]
    return train, held


def twin(a, b):
    """Nearly the same sentence, such as 'our little organ' and 'our small organ'."""
    a, b = key(a).split(), key(b).split()
    return min(len(a), len(b)) > 1 and SequenceMatcher(None, a, b).ratio() >= 0.6


def inner_split(items):
    """Hold back a fifth of the training wording to choose settings with. The real test stays unseen."""
    train, held = split(items, share=0.2, seed=11)
    return [i for i in train if not any(twin(i["text"], h["text"]) for h in held)], held


def gather(folder):
    import soundfile as sf
    speakers, skipped = defaultdict(list), defaultdict(int)
    for p in sorted((DATA / folder).glob("*/Session*/prompts/*.txt")):
        who, session = p.parts[-4], p.parts[-3]
        text = spoken(p.read_text(errors="ignore"))
        if text is None:
            skipped["not readable text"] += 1
            continue
        for mic in ("headMic", "arrayMic"):  # one recording per utterance
            wav = p.parents[1] / f"wav_{mic}" / f"{p.stem}.wav"
            try:
                info = sf.info(wav)
            except Exception:
                continue
            if 0.4 <= info.duration <= 30:
                speakers[who].append(dict(id=f"{who}/{session}/{p.stem}", text=text, wav=str(wav), mic=mic,
                                          seconds=round(info.duration, 2)))
                break
        else:
            skipped["no usable audio"] += 1
    print("skipped:", dict(skipped))
    return speakers


def controls():
    items = [i for group in gather("controls").values() for i in group]
    print(len(items), "healthy clips,", round(sum(i["seconds"] for i in items) / 60), "min")
    (DATA / "controls.json").write_text(json.dumps(items, indent=1))


def manifest():
    result = {}
    speakers = gather("clips")
    for who, items in sorted(speakers.items()):
        train, test = split(items)
        tests = {i["text"] for i in test}
        train = [i for i in train if not any(twin(i["text"], t) for t in tests)]
        assert not {key(i["text"]) for i in train} & {key(i["text"]) for i in test}
        result[who] = dict(train=train, test=test)
        one = sum(len(key(i["text"]).split()) == 1 for i in test)
        print(f"{who}: train {len(train)} ({sum(i['seconds'] for i in train)/60:.0f} min), test {len(test)}"
              f" ({one} single words, {len(test)-one} longer), head mic {sum(i['mic']=='headMic' for i in items)}/{len(items)}")
    (DATA / "manifest.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    {"unpack": lambda: unpack(sys.argv[2]), "manifest": manifest, "controls": controls}[sys.argv[1]]()
