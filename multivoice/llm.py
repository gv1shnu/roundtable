"""LLM backends: local Ollama server and optional browser-automated providers."""
from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING, Callable

import httpx
import ollama

if TYPE_CHECKING:
    from .config import Participant


class SlowReplyError(RuntimeError):
    """A local model took too long, so its turn is skipped."""


class LLM:
    def __init__(self, host: str = "http://localhost:11434", timeout: float | None = None):
        # Limits the whole turn, whether or not the reply is being streamed.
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
        on_delta: Callable[[str], None] | None = None,
    ) -> str:
        """The whole reply. With on_delta, it also gets the text so far as it grows."""
        request = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "options": {"temperature": temperature},
        }
        try:
            with self._turn:
                if on_delta is None:
                    return self._client.chat(**request)["message"]["content"].strip()
                return self._stream(request, on_delta)
        except httpx.TimeoutException as e:
            raise self._too_slow() from e

    def _stream(self, request: dict, on_delta: Callable[[str], None]) -> str:
        deadline = time.monotonic() + self.timeout if self.timeout else None
        stream = self._client.chat(**request, stream=True)
        text = ""
        try:
            for chunk in stream:
                piece = chunk["message"]["content"]
                if piece:  # a model that is still thinking sends empty ones
                    text += piece
                    on_delta(text.lstrip())
                if deadline and time.monotonic() > deadline:
                    raise self._too_slow()
        finally:
            if hasattr(stream, "close"):
                stream.close()
        return text.strip()

    def _too_slow(self) -> SlowReplyError:
        return SlowReplyError(f"took longer than {self.timeout:g} seconds, so it was skipped.")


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
        on_partial: Callable[[str], None] | None = None,
    ) -> str:
        # Passed on only when wanted, so simpler backends needn't accept it.
        streaming = {"on_partial": on_partial} if on_partial else {}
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
                **streaming,
            )
        return self.ollama.generate(
            model=participant.model,
            system=system,
            prompt=prompt,
            temperature=temperature,
            **({"on_delta": on_partial} if on_partial else {}),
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
