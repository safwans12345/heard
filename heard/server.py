"""Heard: a private web page on this computer. Nothing is sent anywhere else."""
import os
import shutil
import subprocess
import threading
import time
import traceback
import webbrowser
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

import uvicorn
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from . import audio, keys
from .fetch import BASE, SECOND, fetch
from .score import key, wer
from .store import MIN_CHECK, MIN_TEACH, SETTINGS, Voice

STATIC = Path(__file__).parent / "static"
PORT = int(os.environ.get("HEARD_PORT", 8765))
MAX_BYTES = 20_000_000
app = FastAPI(title="Heard", docs_url=None, redoc_url=None, openapi_url=None)
job = dict(state="idle")
stop_asked = threading.Event()
job_lock = threading.Lock()
loaded, load_lock = {}, threading.Lock()
model = dict(state="starting")
helper = dict(voice=None, seen=0.0, mic=False, typing=False, listening=False)  # Heard Keys, the typing helper


@app.middleware("http")
async def this_computer_only(request: Request, call_next):
    """Other websites open in the same browser must not be able to read recordings or change anything."""
    ok = {"localhost", "127.0.0.1", "testserver"}
    host = urlparse("//" + request.headers.get("host", "")).hostname
    origin = request.headers.get("origin")
    if host not in ok or (origin and urlparse(origin).netloc != request.headers["host"]):
        return JSONResponse({"detail": "Heard only answers this computer."}, 403)
    if int(request.headers.get("content-length") or 0) > MAX_BYTES:
        return JSONResponse({"detail": "That file is too big."}, 413)
    return await call_next(request)


@app.exception_handler(KeyError)
async def missing(request, exc):
    return JSONResponse({"detail": "That no longer exists."}, 404)


def get_model():
    try:
        for base in (BASE, SECOND):
            fetch(base, downloading=lambda: model.update(state="getting"))
        model["state"] = "ready"
    except Exception:
        traceback.print_exc()
        model["state"] = "failed"


def recognizer(voice=None):
    """Keep one set of models in memory: this person's if it earned its place, otherwise the standard one."""
    from . import model as m, pair
    folder = voice and voice.adapter
    want = str(folder or "standard")
    with load_lock:
        if want not in loaded:
            loaded.clear()
            m.forget()
            both = folder and (folder / "second").exists()  # version 0.1 trained only one model
            loaded[want] = pair.Pair(folder / "first", folder / "second") if both else m.Recognizer(adapter=folder)
        return loaded[want]


def spotter(voice):
    """This person's commands, ready to compare, or None while there are too few."""
    from . import commands as c, model as m, second
    ready = [x for x in voice.commands() if len(x["samples"]) >= c.MIN_SAMPLES]
    if len(ready) < c.MIN_COMMANDS:
        return None
    both = recognizer(voice)
    with load_lock:
        if "listener" not in loaded:
            pair = hasattr(both, "second")
            loaded["listener"] = c.Listener(both.first if pair else both, both.second if pair else second.Second())
        known = loaded.setdefault("known", {})
        return c.Spotter(loaded["listener"], ready, lambda cid, n: audio.load(voice.command(cid) / f"{n}.wav"), known)


def understand(voice, x):
    """A command if it's clearly one of theirs, otherwise the words."""
    from .commands import SURE
    only = voice.summary()["settings"]["only"]
    found = spotter(voice)
    if found:
        command, sure = found.spot(x, SURE["only" if only else "both"])
        if command:
            return dict(command={k: command[k] for k in ("name", "does", "value")}, sure=round(sure, 2))
    if only:
        return dict(detail="I didn't recognize that command." if found else "Record at least 3 commands first.")
    return dict(text=recognizer(voice).transcribe([x])[0])


async def clip_from(request):
    try:
        x = audio.load(await request.body())
    except Exception:
        raise HTTPException(400, "I couldn't read that recording.")
    if why := audio.problem(x):
        raise HTTPException(400, why)
    return x


def training():
    return job["state"] == "running"


def needs_model():
    why = dict(starting="Heard is still starting. Try again in a moment.",
               getting="The speech model is still downloading. You can record sentences meanwhile.",
               failed="The speech model didn't download. Connect to the internet and restart Heard.")
    if model["state"] in why:
        raise HTTPException(503, why[model["state"]])


@app.get("/")
def page():
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/api/state")
def state():
    return dict(voices=[v.summary() for v in Voice.all()], job=job, model=model["state"], need=dict(teach=MIN_TEACH, check=MIN_CHECK, commands=3, samples=3),
                keys={k: helper[k] for k in ("voice", "mic", "typing", "listening")} | dict(open=time.time() - helper["seen"] < 5))


@app.post("/api/voices")
def new_voice(name: str = Body(embed=True, min_length=1, max_length=60)):
    return Voice.create(name.strip() or "My voice").summary()


@app.delete("/api/voices/{vid}")
def erase_voice(vid: str):
    if training() and job.get("voice") == vid:
        raise HTTPException(409, "Stop the training first.")
    Voice(vid).erase()
    return {}


@app.get("/api/voices/{vid}/clips")
def clips(vid: str):
    return Voice(vid).clips()


@app.get("/api/voices/{vid}/clips/{cid}.wav")
def clip_audio(vid: str, cid: str):
    return FileResponse(Voice(vid).wav(cid), media_type="audio/wav")


@app.post("/api/voices/{vid}/clips")
async def add_clip(vid: str, request: Request, text: str = "", checked: bool = True):
    voice, x = Voice(vid), await clip_from(request)
    return voice.add(x, text[:500], checked and bool(key(text)))


@app.patch("/api/voices/{vid}/clips/{cid}")
def fix_clip(vid: str, cid: str, text: str = Body(embed=True, max_length=500)):
    if not key(text):
        raise HTTPException(400, "Type what was said, or delete the recording.")
    return Voice(vid).fix(cid, text)


@app.delete("/api/voices/{vid}/clips/{cid}")
def drop_clip(vid: str, cid: str):
    Voice(vid).remove(cid)
    return {}


@app.post("/api/voices/{vid}/listen")
async def listen(vid: str, request: Request):
    voice, x = Voice(vid), await clip_from(request)
    needs_model()
    if training():
        raise HTTPException(409, "I'm still learning. Dictation comes back when training ends.")
    text = await run_in_threadpool(lambda: recognizer(voice).transcribe([x])[0])
    return dict(text=text, personal=bool(voice.adapter))


@app.get("/api/apps")
def apps():
    return dict(press=keys.PRESS, open=keys.apps())


@app.get("/api/voices/{vid}/commands")
def commands(vid: str):
    return Voice(vid).commands()


@app.post("/api/voices/{vid}/commands")
def add_command(vid: str, name: str = Body(min_length=1, max_length=60), said: str = Body("", max_length=60),
                does: Literal["press", "type", "say", "open", "stop"] = Body(), value: str = Body("", max_length=500)):
    voice = Voice(vid)
    if not name.strip() or (does != "stop" and not value.strip()) or (does == "press" and value not in keys.PRESS):
        raise HTTPException(400, "Give the command a name and choose what it does.")
    return voice.add_command(name=name.strip(), said=said.strip(), does=does, value=value.strip())


@app.delete("/api/voices/{vid}/commands/{cid}")
def drop_command(vid: str, cid: str):
    Voice(vid).remove_command(cid)
    return {}


@app.post("/api/voices/{vid}/commands/{cid}/samples")
async def add_sample(vid: str, cid: str, request: Request):
    from .commands import LONGEST, trim
    voice, x = Voice(vid), await clip_from(request)
    if len(trim(x)) > LONGEST * audio.RATE:
        raise HTTPException(400, "Commands need to be under 5 seconds.")
    return dict(id=voice.add_sample(cid, x))


@app.delete("/api/voices/{vid}/commands/{cid}/samples/{name}")
def drop_sample(vid: str, cid: str, name: str):
    Voice(vid).remove_sample(cid, name)
    return {}


@app.patch("/api/voices/{vid}/settings")
def change_settings(vid: str, handsFree: bool = Body(None), pause: float = Body(None, ge=0.5, le=10), only: bool = Body(None)):
    voice, new = Voice(vid), dict(handsFree=handsFree, pause=pause, only=only)
    voice.update(settings={**voice.summary()["settings"], **{k: v for k, v in new.items() if v is not None}})
    return voice.summary()["settings"]


async def act_on(voice, request):
    x = await clip_from(request)
    needs_model()
    if training():
        raise HTTPException(409, "I'm still learning. Try again when training ends.")
    return await run_in_threadpool(understand, voice, x)


@app.post("/api/voices/{vid}/act")
async def act(vid: str, request: Request):
    """What Heard would do with this sound. Nothing is pressed or typed from here: only Heard Keys does that."""
    return await act_on(Voice(vid), request)


@app.post("/api/voices/{vid}/keys")
def open_keys(vid: str):
    helper["voice"] = Voice(vid).id
    try:
        keys.launch(PORT)
    except (RuntimeError, OSError, subprocess.SubprocessError) as e:
        helper["voice"] = None
        raise HTTPException(500, str(e) if isinstance(e, RuntimeError) else "The typing helper didn't open.")
    return {}


@app.delete("/api/keys")
def close_keys():
    helper["voice"] = None
    return {}


def helped_voice():
    try:
        return Voice(helper["voice"] or "")
    except KeyError:
        return None


@app.post("/api/keys/check")
def check_keys(mic: bool = Body(), typing: bool = Body(), listening: bool = Body()):
    """Heard Keys calls this every two seconds. It closes when told it's off, or when nobody answers."""
    voice = helped_voice()
    helper.update(seen=time.time() if voice else 0.0, mic=mic, typing=typing, listening=listening)
    return dict(on=bool(voice), **{k: v for k, v in (voice.summary()["settings"] if voice else SETTINGS).items()})


@app.post("/api/keys/act")
async def keys_act(request: Request):
    if not (voice := helped_voice()):
        raise HTTPException(409, "Turn typing on in Heard first.")
    return await act_on(voice, request)


@app.post("/api/voices/{vid}/train")
def train(vid: str):
    voice = Voice(vid)
    if not voice.summary()["ready"]:
        raise HTTPException(400, "A few more sentences are needed first.")
    needs_model()
    with job_lock:
        if training():
            raise HTTPException(409, "Training is already running.")
        job.clear()
        job.update(state="running", voice=vid, step="Getting ready", done=0, total=0, began=time.time())
        stop_asked.clear()
    threading.Thread(target=learn, args=(voice,), daemon=True).start()
    return job


@app.post("/api/job/stop")
def stop():
    stop_asked.set()
    return {}


def learn(voice):
    """Test the standard model, teach both models this voice, test them together, and keep them only if they did better."""
    from . import model as m, pair, second
    new, kept = None, False
    try:
        teach, check = voice.sets()
        assert not {key(c["text"]) for c in teach} & {key(c["text"]) for c in check}
        said, texts = [c["text"] for c in check], [c["text"] for c in teach]
        tests, clips = ([audio.load(voice.wav(c["id"])) for c in group] for group in (check, teach))
        with load_lock:
            loaded.clear()
        job.update(step="Testing the standard model")
        rec = m.Recognizer()
        before, normalize = rec.transcribe(tests), rec.normalize
        new = voice.dir / f"model-{int(time.time())}"
        new.mkdir()
        job.update(step="Learning your voice, part 1 of 2", learning=time.time(), total=2)
        half = lambda first: lambda d, t, loss: job.update(done=first + d / t)
        info = [rec.train(clips, texts, new / "first", half(0), stop_asked.is_set)]
        rec = None  # drop it before loading the next one
        m.forget()
        if info[0]:
            job.update(step="Learning your voice, part 2 of 2")
            rec = second.Second()
            info.append(rec.train(clips, texts, new / "second", half(1), stop_asked.is_set))
            rec = None
            m.forget()
        if None in info:
            job.update(state="stopped")
            return
        job.update(step="Testing your model")
        after = pair.Pair(new / "first", new / "second").transcribe(tests)
        b, a = (wer(list(zip(said, h)), normalize) for h in (before, after))
        old, kept = voice.adapter, a < b
        voice.update(adapter=new.name if kept else None, result=dict(
            before=b, after=a, better=kept, taught=len(teach), when=time.time(), minutes=round(sum(i["seconds"] for i in info) / 60, 1),
            rows=[dict(said=s, before=x, after=y) for s, x, y in zip(said, before, after)]))
        if old:
            shutil.rmtree(old, ignore_errors=True)
        job.update(state="done")
    except Exception as e:
        traceback.print_exc()
        job.update(state="failed", error=f"Training stopped: {e}. Your recordings are safe.")
    finally:
        if new and not kept:
            shutil.rmtree(new, ignore_errors=True)


app.mount("/static", StaticFiles(directory=STATIC), name="static")


def main():
    threading.Thread(target=get_model, daemon=True).start()
    if not os.environ.get("HEARD_NO_BROWSER"):
        threading.Timer(1.5, webbrowser.open, [f"http://localhost:{PORT}"]).start()
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")


if __name__ == "__main__":
    main()
