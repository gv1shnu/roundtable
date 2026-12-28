"""Setup steps shared by macOS and Windows: Ollama itself and its AI models.

Run by the installers with the Python they downloaded. Every step can be repeated:
finished work is skipped and interrupted model downloads continue where they stopped.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
RUNTIME = ROOT / "runtime"
IS_WIN = sys.platform.startswith("win")

OLLAMA_URL = "https://github.com/ollama/ollama/releases/download/v0.40.26/"
OLLAMA_FILES = {
    "macos": ("ollama-darwin.tgz", "9398294c675959cbe0e01aa87682dc01efd36a38d307eaa7ce1ba4bae040ab3c"),
    "windows": ("ollama-windows-amd64.zip", "29af00634c3e9122d0c48bc4973b96b5a1fd62ce359b0a25043c36c522bfc891"),
}


class SetupError(RuntimeError):
    pass


def progress(label: str, done: int, total: int) -> None:
    """One updating line in a terminal, a line per 25% in a log."""
    pct = int(done * 100 / total) if total else 0
    text = f"  {label}: {pct}% of {total / 1e9:.1f} GB"
    if sys.stdout.isatty():
        print(f"\r{text}   ", end="\n" if done >= total else "", flush=True)
    elif pct // 25 != progress.last.get(label):
        progress.last[label] = pct // 25
        print(text, flush=True)


progress.last = {}


def download(url: str, sha256: str, dest: Path) -> None:
    for attempt in range(3):
        try:
            digest, done = hashlib.sha256(), 0
            with requests.get(url, stream=True, timeout=60) as r, open(dest, "wb") as f:
                r.raise_for_status()
                total = int(r.headers.get("content-length", 0))
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
                    digest.update(chunk)
                    done += len(chunk)
                    progress(dest.name, done, total)
            if digest.hexdigest() == sha256:
                return
            error = "the file arrived damaged"
        except requests.RequestException as e:
            error = str(e)
        dest.unlink(missing_ok=True)
        time.sleep(3 * (attempt + 1))
    raise SetupError(f"could not download {url} ({error})")


def install_ollama(server) -> None:
    """Fetch Ollama into this folder, unless the computer already has it."""
    if server.find_binary():
        print("- Ollama: already here")
        return
    name, sha = OLLAMA_FILES["windows" if IS_WIN else "macos"]
    print("- Downloading Ollama, which runs the AI models...")
    archive, part = RUNTIME / name, RUNTIME / "ollama.part"
    download(OLLAMA_URL + name, sha, archive)
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir()
    if IS_WIN:
        with zipfile.ZipFile(archive) as z:
            z.extractall(part)
    else:
        with tarfile.open(archive) as t:
            t.extractall(part, filter="tar")
    archive.unlink()
    part.rename(RUNTIME / "ollama")


def memory_gb() -> tuple[int, str]:
    """Memory the models can use: all of it on a Mac, the graphics card's on Windows."""
    if not IS_WIN:
        out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout
        return round(int(out) / 2**30), "memory"
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout
        return round(max(int(x) for x in out.split()) / 1024), "NVIDIA graphics memory"
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0, "NVIDIA graphics memory"


def pick_tier(tiers: list[dict]) -> dict:
    """The largest set of models that suits this computer. `tiers` runs from large to small."""
    have, kind = memory_gb()
    key = "min_vram" if IS_WIN else "min_ram"
    free = shutil.disk_usage(Path.home()).free / 1e9
    for tier in tiers:
        if have >= tier[key] and free >= tier["size_gb"] + 5:
            print(f"- This computer has {have} GB of {kind}: using the {tier['name']} models "
                  f"(about {tier['size_gb']} GB to download)")
            return tier
    raise SetupError(f"only {free:.0f} GB free. The smallest models need about {tiers[-1]['size_gb'] + 5} GB.")


def pull_models(host: str, models: list[str]) -> None:
    session = requests.Session()
    session.trust_env = False  # localhost: no proxy
    have = {m["name"] for m in session.get(f"{host}/api/tags", timeout=30).json().get("models", [])}
    for model in dict.fromkeys(models):
        if model in have or f"{model}:latest" in have:
            print(f"- {model}: already here")
            continue
        print(f"- Downloading {model}...", flush=True)
        for attempt in range(4):
            error = _pull(session, host, model)
            if not error:
                break
            time.sleep(5 * (attempt + 1))
        else:
            raise SetupError(f"could not download the model {model} ({error})")


def _pull(session, host: str, model: str) -> str | None:
    try:
        with session.post(f"{host}/api/pull", json={"model": model}, stream=True, timeout=(10, 600)) as r:
            for line in r.iter_lines():
                msg = json.loads(line)
                if "error" in msg:
                    return msg["error"]
                if msg.get("total", 0) > 1e8:
                    progress(model, msg.get("completed", 0), msg["total"])
                if msg.get("status") == "success":
                    return None
        return "the download stopped early"
    except (requests.RequestException, ValueError) as e:
        return str(e)
