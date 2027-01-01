"""Load and validate config.yaml into typed dataclasses."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class Participant:
    name: str
    model: str
    persona: str
    voice: str | None = None
    backend: str = "ollama"        # "ollama" | "browser"
    provider: str | None = None    # "gemini" | "chatgpt" | "claude" (when backend == "browser")
    enabled: bool = True
    key: str = ""  # the name in config.yaml, which stays put when the app renames it


@dataclass
class BrowserSettings:
    profile_dir: str = "~/.roundtable/browser_profile"
    headless: bool = True
    channel: str | None = "chrome"  # "chrome" uses installed Google Chrome; None uses Playwright Chromium
    timeout_seconds: int = 120
    poll_interval_ms: int = 500


@dataclass
class ConversationSettings:
    # "conversation": each agent sees earlier agents' replies within the same
    #                 round (real-time debate).
    # "query":        all agents answer the same frozen state independently;
    #                 their replies are only revealed to everyone next round.
    context_mode: str = "conversation"
    random_order: bool = True  # conversation mode: shuffle who speaks when, each round
    auto_rounds: int = 1
    context_turns: int = 20
    max_reply_sentences: int = 4
    temperature: float = 0.8
    local_timeout_seconds: int = 120  # skip a local model that takes longer; 0 = no limit


@dataclass
class VoiceSettings:
    tts_enabled: bool = False
    stt_enabled: bool = False
    whisper_model: str = "base"


@dataclass
class Config:
    ollama_host: str = "http://localhost:11434"
    participants: list[Participant] = field(default_factory=list)
    conversation: ConversationSettings = field(default_factory=ConversationSettings)
    voice: VoiceSettings = field(default_factory=VoiceSettings)
    browser: BrowserSettings = field(default_factory=BrowserSettings)


def load_config(path: str | Path) -> Config:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}

    participants = [
        Participant(
            name=p["name"],
            model=p.get("model", p.get("provider", "")),
            persona=" ".join(p.get("persona", "").split()),
            voice=p.get("voice"),
            backend=p.get("backend", "ollama"),
            provider=p.get("provider"),
            enabled=p.get("enabled", True),
            key=p["name"],
        )
        for p in data.get("participants", [])
    ]
    if not participants:
        raise ValueError("config.yaml must define at least one participant")

    return Config(
        ollama_host=data.get("ollama_host", "http://localhost:11434"),
        participants=participants,
        conversation=ConversationSettings(**(data.get("conversation") or {})),
        voice=VoiceSettings(**(data.get("voice") or {})),
        browser=BrowserSettings(**(data.get("browser") or {})),
    )
