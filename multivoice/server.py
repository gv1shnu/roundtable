"""Find and start the local Ollama server, so nobody has to run `ollama serve`."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
RUNTIME = ROOT / "runtime"  # filled by the installer; absent when run from source
BROWSERS = RUNTIME / "browsers"  # the installer's copy of Chromium
IS_WIN = sys.platform.startswith("win")

# Never send localhost traffic through a system proxy.
_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def is_up(host: str) -> bool:
    try:
        with _opener.open(host.rstrip("/") + "/api/version", timeout=3) as r:
            return r.status == 200
    except (OSError, urllib.error.URLError):
        return False


def find_binary() -> str | None:
    """Ollama from the installer, PATH, or the usual place for the desktop app."""
    exe = "ollama.exe" if IS_WIN else "ollama"
    bundled = RUNTIME / "ollama" / exe
    if bundled.exists():
        return str(bundled)
    if found := shutil.which("ollama"):
        return found
    if IS_WIN:
        app = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / exe
    else:
        app = Path("/Applications/Ollama.app/Contents/Resources/ollama")
    return str(app) if app.exists() else None


def ensure_running(host: str, wait: int = 60) -> bool:
    """Return True once Ollama answers, starting it first if it is local and stopped."""
    if is_up(host):
        return True
    url = urlparse(host)
    binary = find_binary()
    if url.hostname not in ("localhost", "127.0.0.1", "::1") or not binary:
        return False

    env = dict(os.environ, OLLAMA_HOST=f"127.0.0.1:{url.port or 11434}")
    flags: dict = {"start_new_session": True}
    if IS_WIN:
        flags = {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP}
    log_dir = RUNTIME if RUNTIME.exists() else Path.home() / ".ollama"
    log_dir.mkdir(parents=True, exist_ok=True)
    with open(log_dir / "ollama-server.log", "ab") as log:
        proc = subprocess.Popen([binary, "serve"], env=env, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=log, **flags)
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        if is_up(host):
            return True
        if proc.poll() is not None:
            return False
        time.sleep(0.5)
    return False
