"""Launch the Roundtable FastAPI server inside a desktop app window."""
from __future__ import annotations

import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

import uvicorn

from ..config import Config
from .server import create_app


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_for_server(url: str, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url + "/api/state", timeout=1) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.15)


def _find_chrome_app_binary() -> str | None:
    if sys.platform == "darwin":
        mac_chrome = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
        if mac_chrome.exists():
            return str(mac_chrome)
    elif sys.platform.startswith("win"):
        for candidate in (
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        ):
            if Path(candidate).exists():
                return candidate
    for name in ("google-chrome", "chromium", "chromium-browser"):
        if found := shutil.which(name):
            return found
    return None


def launch_desktop(cfg: Config, say=None, port: int | None = None) -> int:
    """Start the local server and open the desktop app window."""
    chosen_port = port or _find_free_port()
    url = f"http://127.0.0.1:{chosen_port}"
    app = create_app(cfg, say=say, data_dir=Path.home() / ".roundtable" / "desktop")

    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=chosen_port, log_level="warning")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    _wait_for_server(url)

    print(f"Roundtable Desktop running at {url}")

    try:
        import webview  # type: ignore

        webview.create_window("Roundtable", url, width=1160, height=780, min_size=(860, 600))
        webview.start()
        return 0
    except ImportError:
        pass

    chrome_bin = _find_chrome_app_binary()
    if chrome_bin:
        app_profile = Path.home() / ".roundtable" / "desktop_shell"
        app_profile.mkdir(parents=True, exist_ok=True)
        proc = subprocess.Popen(
            [
                chrome_bin,
                f"--app={url}",
                f"--user-data-dir={app_profile}",
                "--window-size=1160,780",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
        return 0

    webbrowser.open(url)
    try:
        while thread.is_alive():
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    return 0
