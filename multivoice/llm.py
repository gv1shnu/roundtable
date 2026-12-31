"""LLM backends: local Ollama server and optional browser-automated providers."""
from __future__ import annotations

import threading
from typing import TYPE_CHECKING

import httpx
import ollama

if TYPE_CHECKING:
    from .config import Participant


class SlowReplyError(RuntimeError):
    """A local model took too long, so its turn is skipped."""


class LLM:
    def __init__(self, host: str = "http://localhost:11434", timeout: float | None = None):
        # Nothing arrives until the reply is complete, so this limits the whole turn.
        # Dropping the connection also makes Ollama stop generating.
        self.timeout = timeout or None  # 0 means no limit
        self._client = ollama.Client(host=host, timeout=self.timeout)
        # One request at a time, so a model waiting behind another isn't timed out.
        self._turn = threading.Lock()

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
        try:
            with self._turn:
                resp = self._client.chat(
                    model=model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": prompt},
                    ],
                    options={"temperature": temperature},
                )
        except httpx.TimeoutException as e:
            raise SlowReplyError(f"took longer than {self.timeout:g} seconds, so it was skipped.") from e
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
