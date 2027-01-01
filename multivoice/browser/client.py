"""Browser-backed LLM client supporting sequential and parallel query turns."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass

from ..config import BrowserSettings, Participant
from .adapters import get_adapter
from .adapters.base import BrowserAutomationError, ChallengeRequiredError, LoginRequiredError
from .session import BrowserSession


@dataclass
class _TabState:
    initialized: bool = False
    url: str | None = None  # the chat's own address, to come back to it


class BrowserLLM:
    """Drives Gemini, ChatGPT, and Claude web UIs via a persistent Playwright session."""

    def __init__(self, settings: BrowserSettings):
        self.settings = settings
        self.session = BrowserSession(settings)
        self._tabs: dict[str, _TabState] = {}
        self._reply_info: dict[str, tuple[str | None, str | None]] = {}
        # Remembered between runs, so knowing it never needs a browser window.
        self._signed_in_file = self.session.profile_dir / "signed_in.json"
        try:
            self.signed_in = set(json.loads(self._signed_in_file.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError):
            self.signed_in = set()

    def set_signed_in(self, provider: str, signed_in: bool) -> None:
        before = set(self.signed_in)
        (self.signed_in.add if signed_in else self.signed_in.discard)(provider)
        if self.signed_in != before:
            try:
                self._signed_in_file.write_text(json.dumps(sorted(self.signed_in)), encoding="utf-8")
            except OSError:
                pass

    def _tab_key(self, participant: Participant) -> str:
        provider = participant.provider or participant.model
        return f"{participant.name}:{provider}"

    def _build_turn_prompt(
        self,
        state: _TabState,
        system: str,
        prompt: str,
        delta_prompt: str | None,
    ) -> str:
        if not state.initialized:
            return f"{system}\n\n{prompt}"
        return delta_prompt if delta_prompt else prompt

    def _open_chat(self, page, adapter, state: _TabState) -> None:
        """Keep using one chat per participant, even if its tab or browser was closed."""
        if state.initialized and page.url == "about:blank":
            # A chat without its own address (signed out) can't be reopened.
            saved = state.url and state.url.rstrip("/") != adapter.url.rstrip("/")
            try:
                state.initialized = bool(saved) and adapter.reopen_chat(page, state.url)
            except LoginRequiredError:
                state.initialized = False
        if not state.initialized:
            adapter.start_new_chat(page)

    def _complete(self, item: dict) -> None:
        item["state"].initialized, item["state"].url = True, item["page"].url
        self._note_model(item["name"], item["adapter"], item["page"])

    def reply_info(self, name: str) -> tuple[str | None, str | None]:
        """(chat label, model id) for the last reply from participant `name`."""
        return self._reply_info.get(name, (None, None))

    def _note_model(self, name: str, adapter, page) -> None:
        try:
            model = adapter.reply_model(page)
        except Exception:  # noqa: BLE001  (a missing name must not lose the reply)
            model = None
        self._reply_info[name] = (adapter.reply_label(model), model)
        try:
            self.set_signed_in(adapter.name, adapter.is_signed_in(page))
        except Exception:  # noqa: BLE001
            pass

    def generate(
        self,
        participant: Participant,
        system: str,
        prompt: str,
        delta_prompt: str | None = None,
        on_partial=None,
    ) -> str:
        provider = participant.provider or participant.model
        adapter = get_adapter(provider)
        key = self._tab_key(participant)

        def _run() -> str:
            state = self._tabs.setdefault(key, _TabState())
            page = self.session.get_page(key)
            self._open_chat(page, adapter, state)
            turn_prompt = self._build_turn_prompt(state, system, prompt, delta_prompt)
            prev_count = adapter.submit_prompt(page, turn_prompt)
            reply = adapter.wait_for_reply(
                page,
                prev_count=prev_count,
                timeout_seconds=self.settings.timeout_seconds,
                poll_interval_ms=self.settings.poll_interval_ms,
                on_partial=on_partial,
            )
            state.initialized, state.url = True, page.url
            self._note_model(participant.name, adapter, page)
            return reply

        return self.session.run(_run)

    def generate_batch(
        self,
        requests: list[tuple[Participant, str, str, str | None]],
        on_result=None,
        on_partial=None,
    ) -> dict[str, str | Exception]:
        """Submit prompts to multiple browser participants and poll them together.

        Each name maps to its reply, or to the exception that stopped that one.
        on_result(name, reply_or_exception) is called as soon as each one is known,
        from the browser's thread. on_partial(name, text) gets a reply as it grows.
        """
        if not requests:
            return {}

        def _run_batch() -> dict[str, str | Exception]:
            pending = []
            results: dict[str, str | Exception] = {}

            def finish(name: str, result: str | Exception) -> None:
                results[name] = result
                if on_result:
                    on_result(name, result)

            for participant, system, prompt, delta_prompt in requests:
                try:
                    provider = participant.provider or participant.model
                    adapter = get_adapter(provider)
                    key = self._tab_key(participant)
                    state = self._tabs.setdefault(key, _TabState())
                    page = self.session.get_page(key)
                    self._open_chat(page, adapter, state)
                    turn_prompt = self._build_turn_prompt(state, system, prompt, delta_prompt)
                    prev_count = adapter.submit_prompt(page, turn_prompt)
                except Exception as e:  # noqa: BLE001
                    finish(participant.name, e)
                    continue
                pending.append(
                    {
                        "name": participant.name,
                        "adapter": adapter,
                        "page": page,
                        "state": state,
                        "prev_count": prev_count,
                        "last_text": "",
                        "stable_ticks": 0,
                        "done": False,
                    }
                )

            deadline = time.monotonic() + self.settings.timeout_seconds
            poll_ms = max(150, self.settings.poll_interval_ms)

            while time.monotonic() < deadline and any(not item["done"] for item in pending):
                for item in pending:
                    if item["done"]:
                        continue
                    adapter = item["adapter"]
                    page = item["page"]
                    try:
                        adapter.check_ready(page)
                        generating = adapter.is_generating(page)
                        text = adapter.extract_latest_reply(page, item["prev_count"]).strip()
                    except Exception as e:  # noqa: BLE001
                        finish(item["name"], e)
                        item["done"] = True
                        continue
                    if on_partial and text and text != item["last_text"]:
                        on_partial(item["name"], text)
                    if text and not generating:
                        if text == item["last_text"]:
                            item["stable_ticks"] += 1
                            if item["stable_ticks"] >= 2:
                                item["done"] = True
                                self._complete(item)
                                finish(item["name"], text)
                        else:
                            item["last_text"] = text
                            item["stable_ticks"] = 0
                    else:
                        if text != item["last_text"]:
                            item["last_text"] = text
                        item["stable_ticks"] = 0

                waiting = [item for item in pending if not item["done"]]
                if waiting:
                    waiting[0]["page"].wait_for_timeout(poll_ms)

            # Out of time: keep whatever text there is.
            for item in pending:
                if item["name"] in results:
                    continue
                if item["last_text"]:
                    self._complete(item)
                    finish(item["name"], item["last_text"])
                else:
                    finish(item["name"], BrowserAutomationError(
                        item["adapter"].timeout_message(self.settings.timeout_seconds)
                    ))
            return results

        return self.session.run(_run_batch)

    def sign_in_status(self, provider: str) -> str:
        """"ready", "signed_out", or "challenge" (the site wants a human check)."""
        adapter = get_adapter(provider)

        def _check() -> str:
            page = self.session.get_page(f"__auth_check__:{provider}")
            try:
                adapter.start_new_chat(page)
                return "ready" if adapter.is_signed_in(page) else "signed_out"
            except ChallengeRequiredError:
                return "challenge"
            except BrowserAutomationError:
                return "signed_out"
            finally:
                try:
                    if not page.is_closed():
                        page.close()
                except Exception:
                    pass

        status = self.session.run(_check)
        if status != "challenge":
            self.set_signed_in(adapter.name, status == "ready")
        return status

    def open_login_window(self, provider: str | None = None) -> None:
        for name, signed_in in self.session.open_login_window(provider).items():
            self.set_signed_in(name, signed_in)

    def reset_session(self) -> None:
        self._tabs.clear()
        try:
            self.session.run(self.session.close_pages)
        except Exception:
            pass

    def close(self) -> None:
        self.session.close()
