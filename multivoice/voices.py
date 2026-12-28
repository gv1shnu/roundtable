"""Where the voice and speech-recognition files live when the installer fetched them.

The installer downloads them once into runtime/voices. After that the app only reads
that folder and never contacts the internet. Run from source, nothing changes: the
libraries download what they need the first time.
"""
from __future__ import annotations

import os

from .server import RUNTIME

FOLDER = RUNTIME / "voices"
READY = FOLDER / ".ready"


def use_installed() -> None:
    """Call before kokoro or faster-whisper is imported."""
    if READY.exists():
        os.environ["HF_HOME"] = str(FOLDER)
        os.environ["HF_HUB_OFFLINE"] = "1"


def fetch(cfg) -> None:
    """Download every voice, the pronunciation data and the Whisper model (installer only)."""
    os.environ["HF_HOME"] = str(FOLDER)
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ.pop("HF_HUB_OFFLINE", None)
    from faster_whisper import WhisperModel

    from .tts import TTS, VOICES

    tts = TTS()
    for voice in {*VOICES, *(p.voice for p in cfg.participants if p.voice)}:
        tts.synthesize("Ready.", voice)
    WhisperModel(cfg.voice.whisper_model, device="cpu")
    READY.touch()
