"""Registry of supported browser-automated LLM providers."""
from __future__ import annotations

from .base import SiteAdapter
from .chatgpt import ChatGPTAdapter
from .claude import ClaudeAdapter
from .gemini import GeminiAdapter

ADAPTERS: dict[str, type[SiteAdapter]] = {
    "chatgpt": ChatGPTAdapter,
    "gemini": GeminiAdapter,
    "claude": ClaudeAdapter,
}


def get_adapter(provider: str) -> SiteAdapter:
    key = (provider or "").strip().lower()
    cls = ADAPTERS.get(key)
    if not cls:
        supported = ", ".join(sorted(ADAPTERS))
        raise ValueError(f"Unknown browser provider {provider!r}. Supported: {supported}")
    return cls()
