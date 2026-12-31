"""Stand in an installed Ollama model when a configured one isn't downloaded."""
from __future__ import annotations

import re

from .config import Config

# Models that aren't general chat partners.
_SPECIAL = ("embed", "coder", "vl", "fiction", "vision")


def chat_models(installed: list[str]) -> list[str]:
    return [m for m in installed if "embed" not in m.lower()]


def _describe(model: str) -> tuple[str, float, float | None]:
    """(family, version, billions of parameters) read from a name like "gemma3:12b"."""
    name = model.lower().split("/")[-1]
    family = re.match(r"[a-z]*", name).group()
    version = re.match(r"[a-z]*-?(\d+(?:\.\d+)?)", name)
    size = re.search(r"[:\-]e?(\d+(?:\.\d+)?)b\b", name)
    return family, float(version[1]) if version else 0.0, float(size[1]) if size else None


def closest(wanted: str, installed: list[str]) -> str | None:
    """The configured model if installed, else the nearest one of the same family, else None."""
    for name in (wanted, f"{wanted}:latest"):
        if name in installed:
            return name
    family, _, size = _describe(wanted)
    matches = [
        m for m in installed
        if _describe(m)[0] == family and not any(word in m.lower() for word in _SPECIAL)
    ]

    def rank(model: str):
        _, version, params = _describe(model)
        near = -abs(params - size) if size and params else float("-inf") if size else 0.0
        # Ollama's own library before files pulled from elsewhere, then size, then newest.
        return ("/" not in model, near, version, params or 0.0)

    return max(matches, key=rank, default=None)


def use_downloaded_models(cfg: Config, installed: list[str]) -> list[str]:
    """Swap missing models for installed ones, for this run only. Returns what changed."""
    notes = []
    for p in cfg.participants:
        if p.backend != "ollama":
            continue
        found = closest(p.model, installed)
        if found and found != p.model:
            if found != f"{p.model}:latest":
                notes.append(f"{p.name}: {p.model} isn't downloaded, using {found}")
            p.model = found
    return notes
