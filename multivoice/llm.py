"""LLM backends: local Ollama server and optional browser-automated providers."""
from __future__ import annotations

from typing import TYPE_CHECKING

import ollama

if TYPE_CHECKING:
    from .config import Participant


class LLM:
    def __init__(self, host: str = "http://localhost:11434"):
        self._client = ollama.Client(host=host)

    def available_models(self) -> list[str]:
        try:
            resp = self._client.list()
            return [m.get("model") or m.get("name") for m in resp.get("models", [])]
        except Exception:
            return []

    def generate(
        self,
        model: str,
        system: str,
        prompt: str,
        temperature: float = 0.8,
    ) -> str:
        resp = self._client.chat(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            options={"temperature": temperature},
        )
        return resp["message"]["content"].strip()


class LLMRouter:
    """Dispatches participant generation to Ollama or BrowserLLM."""

    def __init__(self, ollama_llm: LLM, browser_llm=None):
        self.ollama = ollama_llm
        self.browser = browser_llm

    def available_models(self) -> list[str]:
        return self.ollama.available_models()

    def generate_for_participant(
        self,
        participant: Participant,
        system: str,
        prompt: str,
        temperature: float = 0.8,
        delta_prompt: str | None = None,
    ) -> str:
        if participant.backend == "browser":
            if self.browser is None:
                raise RuntimeError(
                    f"Participant {participant.name!r} uses backend='browser', "
                    "but BrowserLLM is not initialized."
                )
            return self.browser.generate(
                participant=participant,
                system=system,
                prompt=prompt,
                delta_prompt=delta_prompt,
            )
        return self.ollama.generate(
            model=participant.model,
            system=system,
            prompt=prompt,
            temperature=temperature,
        )

    def reply_info(self, participant: Participant) -> tuple[str | None, str | None]:
        """(chat label, model id) for the participant's last reply; Nones if unknown."""
        if participant.backend == "browser" and hasattr(self.browser, "reply_info"):
            return self.browser.reply_info(participant.name)
        return None, None

    def reset_session(self) -> None:
        if self.browser is not None:
            self.browser.reset_session()

    def close(self) -> None:
        if self.browser is not None:
            self.browser.close()
