"""Where a person's recordings live: plain files in one private folder on this computer."""
import hashlib
import json
import os
import re
import shutil
import threading
import time
import uuid
from pathlib import Path

import soundfile as sf

from . import audio
from .score import key

HOME = Path(os.environ.get("HEARD_HOME", Path.home() / "Library/Application Support/heard"))
LOCK = threading.RLock()
MIN_TEACH, MIN_CHECK = 20, 5
SETTINGS = dict(handsFree=False, pause=2.5, only=False)  # only: run commands, type nothing else


def is_check(text):
    """About 1 in 5 sentences is kept aside to test the model. The wording decides, so a repeat always
    lands on the same side and a test sentence is never trained on."""
    return int(hashlib.sha256(key(text).encode()).hexdigest(), 16) % 5 == 0


class Voice:
    def __init__(self, vid):
        if not re.fullmatch(r"[0-9a-f]{12}", vid):
            raise KeyError(vid)
        self.id, self.dir = vid, HOME / "voices" / vid
        if not (self.dir / "voice.json").exists():
            raise KeyError(vid)

    @classmethod
    def create(cls, name):
        vid = uuid.uuid4().hex[:12]
        (HOME / "voices" / vid / "clips").mkdir(parents=True)
        os.chmod(HOME / "voices", 0o700)
        _write(HOME / "voices" / vid / "voice.json", dict(name=name, made=time.time(), result=None, adapter=None))
        return cls(vid)

    @staticmethod
    def all():
        found = [Voice(p.parent.name) for p in (HOME / "voices").glob("*/voice.json")]
        return sorted(found, key=lambda v: v.info["made"])

    @property
    def info(self):
        return json.loads((self.dir / "voice.json").read_text())

    def update(self, **changes):
        with LOCK:
            _write(self.dir / "voice.json", {**self.info, **changes})

    @property
    def adapter(self):
        a = self.info["adapter"]
        return self.dir / a if a else None

    def clips(self):
        with LOCK:
            return [json.loads(p.read_text()) for p in sorted((self.dir / "clips").glob("*.json"))]

    def add(self, samples, text, checked=True):
        cid = f"{time.time_ns():020d}"
        clip = dict(id=cid, text=text.strip(), seconds=round(len(samples) / audio.RATE, 1), checked=checked)
        with LOCK:
            sf.write(self.dir / "clips" / f"{cid}.wav", samples, audio.RATE, subtype="PCM_16")
            _write(self.dir / "clips" / f"{cid}.json", clip)
        return clip

    def wav(self, cid):
        if not re.fullmatch(r"\d{20}", cid) or not (self.dir / "clips" / f"{cid}.json").exists():
            raise KeyError(cid)
        return self.dir / "clips" / f"{cid}.wav"

    def fix(self, cid, text):
        p = self.wav(cid).with_suffix(".json")
        with LOCK:
            clip = {**json.loads(p.read_text()), "text": text.strip(), "checked": True}
            _write(p, clip)
        return clip

    def remove(self, cid):
        p = self.wav(cid)
        with LOCK:
            p.with_suffix(".json").unlink()
            p.unlink(missing_ok=True)

    # Voice commands: commands/<id>/command.json with its recordings beside it.
    def commands(self):
        with LOCK:
            found = [json.loads(p.read_text()) for p in sorted((self.dir / "commands").glob("*/command.json"))]
            return [{**c, "samples": sorted(p.stem for p in (self.dir / "commands" / c["id"]).glob("*.wav"))} for c in found]

    def command(self, cid):
        folder = self.dir / "commands" / cid
        if not re.fullmatch(r"\d{20}", cid) or not (folder / "command.json").exists():
            raise KeyError(cid)
        return folder

    def add_command(self, **what):
        cid = f"{time.time_ns():020d}"
        with LOCK:
            (self.dir / "commands" / cid).mkdir(parents=True)
            _write(self.dir / "commands" / cid / "command.json", dict(id=cid, **what))
        return dict(id=cid, **what, samples=[])

    def remove_command(self, cid):
        with LOCK:
            shutil.rmtree(self.command(cid))

    def add_sample(self, cid, samples):
        name = f"{time.time_ns():020d}"
        with LOCK:
            sf.write(self.command(cid) / f"{name}.wav", samples, audio.RATE, subtype="PCM_16")
        return name

    def remove_sample(self, cid, name):
        p = self.command(cid) / f"{name}.wav"
        if not re.fullmatch(r"\d{20}", name) or not p.exists():
            raise KeyError(name)
        with LOCK:
            p.unlink()

    def erase(self):
        with LOCK:
            shutil.rmtree(self.dir)

    def sets(self):
        """(clips to learn from, clips kept aside for the test). Unchecked text is never used."""
        good = [c for c in self.clips() if c["checked"] and key(c["text"])]
        return [c for c in good if not is_check(c["text"])], [c for c in good if is_check(c["text"])]

    def summary(self):
        teach, check = self.sets()
        i = self.info
        return dict(id=self.id, name=i["name"], result=i["result"], personal=bool(i["adapter"]), teach=len(teach),
                    check=len(check), unchecked=sum(not c["checked"] for c in self.clips()),
                    minutes=round(sum(c["seconds"] for c in teach + check) / 60, 1),
                    settings={**SETTINGS, **i.get("settings", {})},
                    ready=len(teach) >= MIN_TEACH and len({key(c["text"]) for c in check}) >= MIN_CHECK)


def _write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    tmp.replace(path)
