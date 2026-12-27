"""One table for any set of systems, all scored the same way.

python bench/compare.py "whisper-large-v3-turbo--standard" "parakeet-sap--zero" [...] [speakers=M01,M02] [vs=NAME]
Words wrong are capped at the length of each sentence, so invented text can't dominate. Prints each system's
averages and its change from the first system (or vs=), with a 95% range that resamples sentences within speakers.
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformers import WhisperTokenizer

from heard.fetch import BASE, REVISIONS
from heard.score import edits, key
from heard.store import HOME

norm = WhisperTokenizer.from_pretrained(BASE, revision=REVISIONS[BASE], local_files_only=True).normalize
SIX = "F01,F04,M01,M03,M04,M05"


def rows(system, who):
    out = {}
    for r in json.loads((HOME / f"bench/results/{system}--{who}.json").read_text())["rows"]:
        ref, hyp = norm(r["text"]).split(), norm(r["heard"]).split()
        wrong = edits(ref, hyp)
        out[r["id"]] = dict(key=key(r["text"]), capped=min(wrong, len(ref)), wrong=wrong, said=len(ref),
                            single=len(key(r["text"]).split()) == 1)
    return out


def score(rs):
    s, w = [r for r in rs if not r["single"]], [r for r in rs if r["single"]]
    return (100 * sum(r["capped"] for r in s) / max(1, sum(r["said"] for r in s)),
            100 * sum(r["wrong"] == 0 for r in w) / max(1, len(w)),
            100 * sum(r["wrong"] == 0 for r in s) / max(1, len(s)))


def main():
    systems = [a for a in sys.argv[1:] if "=" not in a]
    o = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    who = o.get("speakers", SIX).split(",")
    got = {s: {w: rows(s, w) for w in who} for s in systems}
    for w in who:  # same clips for everyone
        assert len({frozenset(got[s][w]) for s in systems}) == 1, w
    print("| System | " + " | ".join(who) + " | Sentence words wrong | Sentences fully right | Single words fully right |\n" + "|---" * (len(who) + 4) + "|")

    def mean(system, pick=None):
        each = [score([got[system][w][i] for i in pick[w]] if pick else got[system][w].values()) for w in who]
        return [sum(c) / len(c) for c in zip(*each)]

    for s in systems:
        a = mean(s)
        cells = [f"{x[0]:.0f}% / {x[1]:.0f}%" for x in (score(got[s][w].values()) for w in who)]
        print(f"| {s} | " + " | ".join(cells) + f" | {a[0]:.1f}% | {a[2]:.1f}% | {a[1]:.1f}% |")
    print("(speaker cells: sentence words wrong / single words fully right)\n")
    ref = o.get("vs", systems[0])
    groups = {}
    for w in who:
        g = defaultdict(list)
        for i, r in got[ref][w].items():
            g[(r["single"], r["key"])].append(i)
        groups[w] = [[v for k, v in g.items() if k[0] == single] for single in (True, False)]
    rng, draws = random.Random(3), []
    for _ in range(1000):
        draws.append({w: [i for part in groups[w] for grp in rng.choices(part, k=len(part)) for i in grp] for w in who})
    for s in systems:
        if s == ref:
            continue
        d = [[y - x for x, y in zip(*(mean(t, dr) for t in (ref, s)))] for dr in draws]
        real = [y - x for x, y in zip(mean(ref), mean(s))]
        out = []
        for k, name in ((0, "sentence words wrong"), (1, "single words right")):
            v = sorted(x[k] for x in d)
            out.append(f"{name} {real[k]:+.1f} ({v[25]:+.1f} to {v[974]:+.1f})")
        print(f"{s} vs {ref}: " + "; ".join(out))


if __name__ == "__main__":
    main()
