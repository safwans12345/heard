"""Voice commands: a person records any word or sound a few times, and Heard spots it again.

Each new sound is compared with the recordings themselves, so it works for sounds no recognizer can write
down. If the command has a written word, how well that word fits the sound counts too."""
from contextlib import nullcontext

import numpy as np
import torch
import torchaudio

from .audio import RATE
from .model import DEVICE, GPU, PeftModel
from .score import key

LAYERS = (20, 32)  # the parts of Whisper that are compared
LONGEST = 5  # seconds. Anything longer is dictation
MIN_COMMANDS, MIN_SAMPLES = 3, 3
# How much each clue counts: two Whisper layers, Parakeet, and the written word. The last number is what
# "none of these" scores. Fitted on TORGO M02 and F03 only.
WORD = (np.array([-1524.84, -4.86, -8.58, 0.22]), 3.23)
SOUND = (np.array([-1810.47, -5.85, -11.47]), 6.02)
SURE = dict(both=0.5, only=0.2)  # with dictation on, a doubtful command is typed. With commands only, it's worth a guess


def trim(x, keep=0.1):
    """Cut the quiet before and after the sound."""
    n = RATE // 50
    level = np.sqrt((x[: len(x) // n * n].reshape(-1, n) ** 2).mean(1))
    floor, top = np.percentile(level, 10), level.max()
    loud = np.flatnonzero(level > max(floor * 2, floor + 0.12 * (top - floor)))
    if not len(loud):
        return x
    pad = int(keep * RATE)
    return x[max(0, loud[0] * n - pad) : (loud[-1] + 1) * n + pad]


def distances(a, b):
    """Every clip in a against every clip in b, lined up in time (dynamic time warping, cosine distance)."""
    unit = lambda m: m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-9)
    a, b = [unit(m) for m in a], [unit(m) for m in b]
    out = np.zeros((len(a), len(b)))
    lb, wide = np.array([len(m) for m in b]), max(map(len, b))
    stack = np.zeros((len(b), wide, b[0].shape[1]), "float32")
    for i, m in enumerate(b):
        stack[i, : len(m)] = m
    for i, m in enumerate(a):
        cost = 1 - np.einsum("td,bsd->tbs", m, stack, optimize=True)
        prev = np.full((len(b), wide + 1), np.inf)
        prev[:, 0] = 0
        for row in cost:
            now = np.full((len(b), wide + 1), np.inf)
            reach = np.minimum(prev[:, 1:], prev[:, :-1] + row)  # diagonal steps count twice
            for s in range(wide):
                now[:, s + 1] = row[:, s] + np.minimum(reach[:, s], now[:, s])
            prev = now
        out[i] = prev[np.arange(len(b)), lb] / (len(m) + lb)
    return out


def choose(apart, fits=None, sure=SURE["both"]):
    """apart: for each clue, a list with one array per command of the new sound's distance to its recordings.
    fits: how well each command's written word fits, or None where it has none. Returns (command or None, certainty)."""
    n = len(apart[0])
    rows = []
    for clue in apart:
        # Close compared with this person's other commands, so a quiet or shaky voice isn't marked down.
        rows.append([clue[k].mean() - np.median(np.concatenate([clue[j] for j in range(n) if j != k])) for k in range(n)])
    rows, odds = np.array(rows), np.zeros(n)
    for k in range(n):
        worded = fits is not None and fits[k] is not None
        weights, none = WORD if worded else SOUND
        odds[k] = weights @ (np.append(rows[:, k], fits[k]) if worded else rows[:, k]) - none
    p = np.exp(odds - max(0, odds.max()))
    p /= p.sum() + np.exp(-max(0, odds.max()))
    best = int(p.argmax())
    return (best if p[best] > sure else None), float(p[best])


class Listener:
    """What the two standard models make of a sound. A personal add-on is switched off here: retraining it
    must not change how commands behave."""

    def __init__(self, first, second):
        self.first, self.second = first, second

    @torch.no_grad()
    def hear(self, clip, words=()):
        """(three sets of features, how well each word fits compared with the best free guess)."""
        x = trim(clip)[: LONGEST * RATE]
        r, s = self.first, self.second
        off = lambda net: net.disable_adapter() if isinstance(net, PeftModel) else nullcontext()
        with GPU, off(r.net), off(s.net):
            whisper = r.net.get_base_model() if isinstance(r.net, PeftModel) else r.net
            seconds = LONGEST + 1
            with r.window(seconds):
                h = whisper.model.encoder(r.features([x])[..., : seconds * 100].to(DEVICE), output_hidden_states=True).hidden_states
            rows = max(4, int(np.ceil(len(x) / RATE * 50))) // 2 * 2
            found = [h[l][0, :rows].float().reshape(-1, 2, h[l].shape[-1]).mean(1).cpu().numpy() for l in LAYERS]
            f, net = s.features([np.pad(x, (RATE // 10, RATE // 10))]), s.core()
            enc = net.get_audio_features(input_features=f["input_features"], attention_mask=f["attention_mask"])
            found.append(enc.last_hidden_state[0].float().cpu().numpy())
            fits = None
            if words:
                got = net.generate(**f, max_length=200)
                free = s.processor.batch_decode(getattr(got, "sequences", got), skip_special_tokens=True)[0]
                ids = [s.tokens(w) for w in words] + ([s.tokens(free)] if key(free) else [])
                each = self._fit(enc.pooler_output.float(), ids)
                fits = each[: len(words)] - (each[-1] if key(free) else 0)
        return found, fits

    def _fit(self, enc, ids):
        s, net, wide = self.second, self.second.core(), max(map(len, ids))
        want = torch.tensor([q + [s.blank] * (wide - len(q)) for q in ids])
        fed = torch.cat([torch.full((len(ids), 1), s.blank), want], 1).to(DEVICE)
        logits = net.joint(encoder_hidden_states=enc[:, :, None, :].expand(len(ids), -1, -1, -1),
                           decoder_hidden_states=net.decoder(fed)[:, None, :, :]).float().cpu().contiguous()
        return -torchaudio.functional.rnnt_loss(
            logits, want.int(), torch.full((len(ids),), logits.shape[1]).int(), torch.tensor([len(q) for q in ids]).int(),
            blank=s.blank, reduction="none").numpy()


class Spotter:
    """One person's commands, ready to compare. known: features already worked out, by recording."""

    def __init__(self, listener, commands, load, known):
        """commands: [dict(id, said, samples)]; load(command id, sample name) returns the sound."""
        self.listener, self.commands = listener, commands
        self.sets = []
        for c in commands:
            for n in c["samples"]:
                if (c["id"], n) not in known:
                    known[c["id"], n] = listener.hear(load(c["id"], n))[0]
            self.sets.append([known[c["id"], n] for n in c["samples"]])

    def spot(self, clip, sure=SURE["both"]):
        if len(trim(clip)) > LONGEST * RATE:
            return None, 0.0
        worded = [k for k, c in enumerate(self.commands) if key(c["said"])]
        found, scores = self.listener.hear(clip, [self.commands[k]["said"] for k in worded])
        fits = [None] * len(self.commands)
        for k, v in zip(worded, scores if worded else []):
            fits[k] = v
        apart = [[distances([m[clue] for m in group], [found[clue]])[:, 0] for group in self.sets] for clue in range(len(found))]
        best, p = choose(apart, fits, sure)
        return (None if best is None else self.commands[best]), p
