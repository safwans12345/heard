"""Parakeet: a second open model, already trained on about 1,000 people with impaired speech.

It learns single words much better than Whisper and makes different mistakes, so asking both beat asking either one."""
import math
import random
import time

import numpy as np
import torch
import torchaudio
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoProcessor, ParakeetForRNNT

from .audio import RATE
from .fetch import SECOND, fetch
from .model import DEVICE, GPU
from .score import key

SETTINGS = dict(rank=16, lr=1e-3, epochs=8, batch=8, warmup=0.1, seed=3)  # chosen on TORGO M02 and F03 only
MICRO = 4  # clips on the graphics chip at once


class Second:
    def __init__(self, base=SECOND, adapter=None):
        folder = fetch(base)
        self.base, self.processor = base, AutoProcessor.from_pretrained(folder)
        self.net = ParakeetForRNNT.from_pretrained(folder, dtype=torch.float32)
        if adapter:
            self.net = PeftModel.from_pretrained(self.net, str(adapter), is_trainable=True)
        self.net.to(DEVICE).eval()
        self.blank = self.net.config.blank_token_id

    def core(self):
        return self.net.get_base_model() if isinstance(self.net, PeftModel) else self.net

    def features(self, clips):
        return self.processor(clips, sampling_rate=RATE, return_tensors="pt").to(DEVICE)

    def tokens(self, text):
        return self.processor.tokenizer(key(text), add_special_tokens=False).input_ids

    @torch.no_grad()
    def transcribe(self, clips, batch=8):
        self.net.eval()
        order, out = sorted(range(len(clips)), key=lambda i: len(clips[i])), {}
        for i in range(0, len(order), batch):
            part = order[i : i + batch]
            with GPU:
                got = self.net.generate(**self.features([clips[k] for k in part]))
            text = self.processor.batch_decode(getattr(got, "sequences", got), skip_special_tokens=True)
            out.update(zip(part, (t.strip() for t in text)))
        return [out[i] for i in range(len(clips))]

    def _losses(self, clips, ids, reduced=False):
        """How surprised the model is by each text, given its sound (negative log probability)."""
        net, width = self.core(), max(map(len, ids))
        x = self.features(clips)
        want = torch.tensor([q + [self.blank] * (width - len(q)) for q in ids])
        fed = torch.cat([torch.full((len(ids), 1), self.blank), want], 1).to(DEVICE)
        with torch.autocast(DEVICE, torch.bfloat16, enabled=reduced and DEVICE != "cpu"):
            enc = net.get_audio_features(input_features=x["input_features"], attention_mask=x["attention_mask"])
        size = enc.attention_mask.sum(-1)
        logits = net.joint(encoder_hidden_states=enc.pooler_output.float()[:, :, None, :],
                           decoder_hidden_states=net.decoder(fed)[:, None, :, :])[:, : int(size.max())]
        # This loss has no graphics-chip version, so its last step runs on the processor.
        return torchaudio.functional.rnnt_loss(logits.float().cpu().contiguous(), want.int(), size.cpu().int(),
                                               torch.tensor(list(map(len, ids))).int(), blank=self.blank, reduction="none")

    @torch.no_grad()
    def score(self, clip, texts):
        self.net.eval()
        with GPU:
            return [-self._losses([clip], [self.tokens(t)]).item() for t in texts]

    def train(self, clips, texts, out_dir, progress=lambda done, total, loss: None, stop=lambda: False, **over):
        """Learn from one person's clips. Saves only the add-on to out_dir."""
        s = {**SETTINGS, **over}
        random.seed(s["seed"])
        torch.manual_seed(s["seed"])
        if not isinstance(self.net, PeftModel):
            self.net = get_peft_model(self.net, LoraConfig(
                r=s["rank"], lora_alpha=2 * s["rank"], lora_dropout=0.05,
                target_modules=r".*encoder.*\.(q_proj|k_proj|v_proj|o_proj)"))
        net, ids = self.net, [self.tokens(t) for t in texts]
        params = [p for p in net.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=s["lr"], weight_decay=0.01)
        total = math.ceil(len(clips) / s["batch"]) * s["epochs"]
        warm = max(1, int(total * s["warmup"]))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda n: min((n + 1) / warm, max(0.0, (total - n) / max(1, total - warm))))
        net.train()
        for m in net.modules():  # tiny batches must not disturb the model's running averages
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                m.eval()
        began, done = time.time(), 0
        for _ in range(s["epochs"]):
            order = random.sample(range(len(clips)), len(clips))
            for i in range(0, len(order), s["batch"]):
                if stop():
                    return None
                pick, value = sorted(order[i : i + s["batch"]], key=lambda k: len(clips[k])), 0.0
                for j in range(0, len(pick), MICRO):
                    part = pick[j : j + MICRO]
                    with GPU:
                        value += self._learn_from([clips[k] for k in part], [ids[k] for k in part], len(part) / len(pick))
                with GPU:
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad()
                    if DEVICE == "mps" and torch.mps.driver_allocated_memory() > 7e9:
                        torch.mps.empty_cache()
                if value != value:
                    raise RuntimeError("Training became unstable. Nothing was changed.")
                done += 1
                progress(done, total, value)
        net.save_pretrained(str(out_dir))
        net.eval()
        return dict(settings=s, clips=len(clips), seconds=round(time.time() - began), steps=done, base=self.base)

    def _learn_from(self, clips, ids, share):
        step = 2 * RATE  # whole 2-second steps, so the chip sees few distinct shapes
        size = step * math.ceil(max(map(len, clips)) / step)
        clips = [*clips[:-1], np.pad(clips[-1], (0, size - len(clips[-1])))]  # the last is the longest
        loss = (self._losses(clips, ids, reduced=True) / torch.tensor([max(1, len(q)) for q in ids])).mean() * share
        loss.backward()
        return loss.item()
