"""Ask both personal models. If their best guesses differ, each scores both guesses and the best joint score wins."""
import re

from .fetch import SECOND
from .model import Recognizer
from .second import Second

WEIGHT = 1.0  # say of the second model. 0.7 to 2 were about equal on TORGO M02 and F03


def best(guesses, weight=WEIGHT):
    return max(guesses, key=lambda g: g["first"] + weight * g["second"])


class Pair:
    def __init__(self, first, second, base=SECOND):
        self.first, self.second = Recognizer(adapter=first), Second(base, adapter=second)

    def transcribe(self, clips):
        out = []
        for clip, other in zip(clips, self.second.transcribe(clips)):
            guesses = self.first.suggest(clip, [other])
            for g, score in zip(guesses, self.second.score(clip, [g["text"] for g in guesses]) if guesses else []):
                g["second"] = score
            out.append(re.sub(r"\bi\b", "I", best(guesses)["shown"]) if guesses else "")
        return out
