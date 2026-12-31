"""Site adapter for Anthropic Claude (claude.ai)."""
from __future__ import annotations

from typing import TYPE_CHECKING

from .base import (
    ChallengeRequiredError,
    LoginRequiredError,
    SiteAdapter,
    fill_composer,
    first_visible,
    named_model,
)

if TYPE_CHECKING:
    from playwright.sync_api import Page


class ClaudeAdapter(SiteAdapter):
    name = "claude"
    url = "https://claude.ai/new"

    _COMPOSER = [
        "div.ProseMirror[contenteditable='true']",
        "div[contenteditable='true'][role='textbox']",
        "fieldset div[contenteditable='true']",
    ]
    _SEND_BTN = [
        "button[aria-label='Send message']",
        "button[aria-label='Send Message']",
    ]
    _STOP_BTN = [
        "button[aria-label='Stop response']",
        "button[aria-label='Stop Response']",
    ]
    _ASSISTANT_MSGS = "[data-is-streaming], .font-claude-response, .font-claude-message"
    _MODEL_PICKER = [
        "button[data-testid='model-selector-dropdown']",
    ]
    _MODEL_NAMES = ("Opus", "Sonnet", "Haiku", "Fable", "Mythos")
    _LOGIN_MARKERS = [
        "button:has-text('Continue with Google')",
        "input[type='email']",
    ]

    _SIGNED_OUT = _LOGIN_MARKERS

    def check_ready(self, page: Page) -> None:
        url = page.url.lower()
        if "/login" in url:
            raise LoginRequiredError(self.name)
        if first_visible(page, ["iframe[src*='challenges.cloudflare.com']", "#challenge-running"]):
            raise ChallengeRequiredError(self.name)
        if first_visible(page, self._LOGIN_MARKERS) and not first_visible(page, self._COMPOSER):
            raise LoginRequiredError(self.name)

    def start_new_chat(self, page: Page) -> None:
        page.goto(self.url, wait_until="domcontentloaded")
        page.wait_for_timeout(1500)
        self.check_ready(page)
        for _ in range(20):
            if first_visible(page, self._COMPOSER):
                return
            self.check_ready(page)
            page.wait_for_timeout(500)
        self.check_ready(page)
        raise LoginRequiredError(self.name, self.no_composer_message())

    def submit_prompt(self, page: Page, prompt: str) -> int:
        self.check_ready(page)
        prev_count = page.locator(self._ASSISTANT_MSGS).count()
        composer = first_visible(page, self._COMPOSER)
        if not composer:
            raise LoginRequiredError(self.name, self.no_composer_message())
        fill_composer(composer, prompt)
        page.wait_for_timeout(200)
        send_btn = first_visible(page, self._SEND_BTN)
        if send_btn and send_btn.is_enabled():
            send_btn.click()
        else:
            composer.press("Enter")
        return prev_count

    def is_generating(self, page: Page) -> bool:
        if first_visible(page, self._STOP_BTN) is not None:
            return True
        try:
            streaming = page.locator("[data-is-streaming='true']")
            return streaming.count() > 0
        except Exception:
            return False

    def reply_model(self, page: Page) -> str | None:
        # The selected entry in the model picker (e.g. "Sonnet 5.6").
        picker = first_visible(page, self._MODEL_PICKER)
        return " ".join(picker.inner_text().split()) if picker else None

    def reply_label(self, model: str | None) -> str | None:
        return named_model(model, self._MODEL_NAMES)

    def extract_latest_reply(self, page: Page, prev_count: int) -> str:
        msgs = page.locator(self._ASSISTANT_MSGS)
        count = msgs.count()
        if count <= prev_count:
            return ""
        return msgs.nth(count - 1).inner_text()
