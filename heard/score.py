"""Word error rate: words wrong, missing or added, divided by words actually said."""
import re


def key(text):
    """Same wording gives the same key, whatever the capitals or punctuation."""
    return " ".join(re.sub(r"[^a-z0-9' ]", " ", text.lower().replace("’", "'")).split())


def edits(ref, hyp):
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1]


def wer(pairs, normalize):
    """pairs: [(what was said, what the computer wrote)]. Pooled over all clips."""
    wrong = said = 0
    for ref, hyp in pairs:
        ref, hyp = normalize(ref).split(), normalize(hyp).split()
        wrong += edits(ref, hyp)
        said += len(ref)
    return wrong / said if said else None
