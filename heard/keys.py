"""Builds and opens Heard Keys, the small Mac helper that types into other apps (mac/HeardKeys.swift)."""
import hashlib
import plistlib
import shutil
import subprocess
import tempfile
from pathlib import Path

from . import store

SOURCE = Path(__file__).parent / "mac"
PRESS = ["return", "tab", "space", "escape", "delete", "delete word", "undo", "copy", "paste", "select all",
         "up", "down", "left", "right", "page up", "page down", "next app"]


def build():
    """Compile it on this Mac, once per version. macOS ties the permissions to the exact build."""
    app = store.HOME / "Heard Keys.app"
    code, info = SOURCE / "HeardKeys.swift", SOURCE / "Info.plist"
    mark = hashlib.sha256(code.read_bytes() + info.read_bytes()).hexdigest()
    note = app / "Contents/Resources/source.txt"
    if note.exists() and note.read_text() == mark:
        return app
    if subprocess.run(["xcode-select", "-p"], capture_output=True).returncode:
        raise RuntimeError("Heard needs Apple's free command line tools for this. Run xcode-select --install in Terminal, then try again.")
    store.HOME.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=store.HOME) as tmp:
        new = Path(tmp) / app.name
        (new / "Contents/MacOS").mkdir(parents=True)
        (new / "Contents/Resources").mkdir()
        shutil.copy(info, new / "Contents/Info.plist")
        (new / "Contents/Resources/source.txt").write_text(mark)
        for step in (["swiftc", "-O", "-swift-version", "5", str(code), "-o", str(new / "Contents/MacOS/HeardKeys")],
                     ["codesign", "--force", "--sign", "-", str(new)]):
            done = subprocess.run(step, capture_output=True, text=True)
            if done.returncode:
                print(done.stderr)
                raise RuntimeError("The typing helper couldn't be built. The details are in Terminal.")
        shutil.rmtree(app, ignore_errors=True)
        new.rename(app)
    return app


def launch(port):
    # Opened as its own app, so macOS asks about Heard Keys and not about Terminal.
    subprocess.run(["open", "-g", str(build()), "--args", str(port)], check=True)


def apps():
    """Apps a command can open."""
    found = {}
    for folder in ("/System/Applications", "/System/Applications/Utilities", "/Applications", Path.home() / "Applications"):
        for p in Path(folder).glob("*.app"):
            try:
                found[plistlib.loads((p / "Contents/Info.plist").read_bytes())["CFBundleIdentifier"]] = p.stem
            except Exception:
                continue
    return [dict(id=i, name=n) for i, n in sorted(found.items(), key=lambda x: x[1].lower())]
