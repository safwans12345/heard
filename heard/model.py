"""Load Whisper, train a small personal add-on (LoRA) and transcribe."""
import gc
import math
import random
import threading
import time
import warnings
from contextlib import contextmanager

warnings.filterwarnings("ignore", message="Support for Transformers")

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from transformers.modeling_outputs import BaseModelOutput

from .audio import RATE
from .fetch import BASE, fetch
from .score import key

SETTINGS = dict(rank=16, lr=3e-4, epochs=4, batch=8, warmup=0.1, seed=3)  # chosen on TORGO M02 and F03 only
MICRO = 24  # seconds of sound on the graphics chip at once. A batch is built up from these to save memory
DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float32 if DEVICE == "cpu" else torch.bfloat16
GPU = threading.Lock()  # one job on the graphics chip at a time


def tidy(text):
    """One way of writing every guess, so neither model is marked down for capitals or full stops."""
    k = key(text)
    return k if len(k.split()) < 2 else k[0].upper() + k[1:] + "."


def forget():
    """Hand memory back after a model is dropped. Two of them at once is a squeeze on a small Mac."""
    gc.collect()
    if DEVICE == "mps":
        torch.mps.empty_cache()


def listen_for(clips):
    """Seconds to listen: the longest clip plus a second, in 2-second steps so the chip can reuse its work."""
    return min(30, 2 * math.ceil((max(map(len, clips)) / RATE + 1) / 2))


def portions(pick, clips):
    """Group clips of similar length so little time is spent on padding."""
    part = []
    for k in sorted(pick, key=lambda k: len(clips[k])):
        if part and listen_for([clips[k]]) * (len(part) + 1) > MICRO:
            yield part
            part = []
        part.append(k)
    yield part


class Recognizer:
    def __init__(self, base=BASE, adapter=None):
        folder = fetch(base)
        self.base, self.multilingual = base, not base.endswith(".en")
        self.processor = WhisperProcessor.from_pretrained(folder)
        self.net = WhisperForConditionalGeneration.from_pretrained(folder, dtype=DTYPE)
        if adapter:
            self.net = PeftModel.from_pretrained(self.net, str(adapter), is_trainable=True)
        self.net.to(DEVICE).eval()
        if self.multilingual:
            self.processor.tokenizer.set_prefix_tokens(language="en", task="transcribe")

    def normalize(self, text):
        return self.processor.tokenizer.normalize(text)

    def features(self, clips):
        return self.processor.feature_extractor(clips, sampling_rate=RATE, return_tensors="pt").input_features.to(DTYPE)

    @contextmanager
    def window(self, seconds):
        """Whisper always listens to 30 seconds, mostly silence for a short clip. Listening to less makes
        training several times faster and lets it fit on an ordinary Mac."""
        enc = (self.net.get_base_model() if isinstance(self.net, PeftModel) else self.net).model.encoder
        full, size = enc.embed_positions, enc.config.max_source_positions
        if seconds < 30:
            enc.embed_positions = torch.nn.Embedding.from_pretrained(full.weight[: seconds * 50], freeze=True)
            enc.config.max_source_positions = seconds * 50
        try:
            yield
        finally:
            enc.embed_positions, enc.config.max_source_positions = full, size

    @torch.no_grad()
    def transcribe(self, clips, batch=16):
        self.net.eval()
        kw = dict(language="en", task="transcribe") if self.multilingual else {}
        out = []
        for i in range(0, len(clips), batch):
            part = clips[i : i + batch]
            # Speech is at most ~6 tokens a second. The cap stops runaway repetition on short clips.
            cap = min(440, 12 + int(8 * max(map(len, part)) / RATE))
            with GPU:
                ids = self.net.generate(self.features(part).to(DEVICE), max_new_tokens=cap, num_beams=1, do_sample=False, **kw)
            out += [t.strip() for t in self.processor.batch_decode(ids, skip_special_tokens=True)]
        return out

    @torch.no_grad()
    def suggest(self, clip, extra=(), beams=5):
        """Its best guess, plus any extra texts, each with how likely Whisper finds it (log probability)."""
        self.net.eval()
        tok, start = self.processor.tokenizer, self.net.config.decoder_start_token_id
        kw = dict(language="en", task="transcribe") if self.multilingual else {}
        whisper = self.net.get_base_model() if isinstance(self.net, PeftModel) else self.net
        with GPU:
            f = self.features([clip]).to(DEVICE)
            heard = whisper.model.encoder(f).last_hidden_state  # listen once, use it for guessing and scoring
            ids = self.net.generate(f, encoder_outputs=BaseModelOutput(last_hidden_state=heard.clone()), num_beams=beams,
                                    do_sample=False, max_new_tokens=min(440, 12 + int(8 * len(clip) / RATE)), **kw)
            shown, out = {}, []
            for t in [*self.processor.batch_decode(ids, skip_special_tokens=True), *map(tidy, extra)]:
                if key(t):
                    shown.setdefault(tidy(t), t.strip())
            for t, nice in shown.items():
                q = tok(t).input_ids
                q = q if q[0] == start else [start] + q
                logits = self.net(encoder_outputs=BaseModelOutput(last_hidden_state=heard),
                                  decoder_input_ids=torch.tensor([q[:-1]]).to(DEVICE)).logits.float()
                each = logits.log_softmax(-1)[0, torch.arange(len(q) - 1), torch.tensor(q[1:])]
                out.append(dict(text=t, shown=nice, first=each[3 if self.multilingual else 1 :].sum().item()))  # skip the fixed markers
        return out

    def _learn_from(self, net, sounds, seconds, labels, words):
        start, pad = self.net.config.decoder_start_token_id, self.processor.tokenizer.pad_token_id
        seqs = [q if q[0] == start else [start] + q for q in labels]
        width = max(map(len, seqs))
        ids = torch.full((len(seqs), width), pad)
        want = torch.full((len(seqs), width), -100)
        for r, q in enumerate(seqs):
            ids[r, : len(q)] = torch.tensor(q)
            want[r, : len(q)] = torch.tensor(q)
        with self.window(seconds), torch.autocast(DEVICE, DTYPE, enabled=DEVICE != "cpu"):
            sound = torch.stack(sounds)[..., : seconds * 100].to(DEVICE)
            logits = net(input_features=sound, decoder_input_ids=ids[:, :-1].to(DEVICE)).logits
        loss = torch.nn.functional.cross_entropy(logits.float().flatten(0, 1), want[:, 1:].to(DEVICE).flatten(),
                                                 ignore_index=-100, reduction="sum") / words
        loss.backward()
        return loss.item()

    def train(self, clips, texts, out_dir, progress=lambda done, total, loss: None, stop=lambda: False, **over):
        """Learn from one person's clips. Saves only the add-on (a few MB) to out_dir."""
        s = {**SETTINGS, **over}
        random.seed(s["seed"])
        torch.manual_seed(s["seed"])
        self.net.config.use_cache = False
        if not isinstance(self.net, PeftModel):  # otherwise carry on from the add-on already loaded
            self.net = get_peft_model(self.net, LoraConfig(
                r=s["rank"], lora_alpha=2 * s["rank"], lora_dropout=0.05, target_modules=["q_proj", "v_proj"]))
        net = self.net
        tok = self.processor.tokenizer
        labels = [tok(t).input_ids for t in texts]
        sounds = [self.features([c])[0] for c in clips]  # under 1 MB each
        params = [p for p in net.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=s["lr"], weight_decay=0.01)
        per_epoch = -(-len(clips) // s["batch"])
        total = per_epoch * s["epochs"]
        warm = max(1, int(total * s["warmup"]))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda n: min((n + 1) / warm, max(0.0, (total - n) / max(1, total - warm))))
        net.train()
        began, done = time.time(), 0
        for _ in range(s["epochs"]):
            order = random.sample(range(len(clips)), len(clips))
            for i in range(0, len(order), s["batch"]):
                if stop():
                    return None
                pick = order[i : i + s["batch"]]
                words = sum(len(labels[k]) for k in pick)
                value = 0.0
                for part in portions(pick, clips):
                    with GPU:
                        value += self._learn_from(net, [sounds[k] for k in part], listen_for([clips[k] for k in part]),
                                                  [labels[k] for k in part], words)
                with GPU:
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad()
                if value != value:
                    raise RuntimeError("Training became unstable. Nothing was changed.")
                done += 1
                progress(done, total, value)
        net.save_pretrained(str(out_dir))
        net.eval()
        net.config.use_cache = True
        if DEVICE == "mps":
            torch.mps.empty_cache()
        return dict(settings=s, clips=len(clips), seconds=round(time.time() - began), steps=done, base=self.base)
