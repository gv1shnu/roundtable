"""Site adapter for Google Gemini (gemini.google.com)."""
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


class GeminiAdapter(SiteAdapter):
    name = "gemini"
    allows_guest = True
    url = "https://gemini.google.com/app"

    _COMPOSER = [
        "rich-textarea div[contenteditable='true']",
        "div.ql-editor[contenteditable='true']",
        "div[role='textbox'][contenteditable='true']",
    ]
    _SEND_BTN = [
        "button[aria-label='Send message']",
        "button.send-button",
    ]
    _STOP_BTN = [
        "button[aria-label='Stop response']",
        "button[aria-label*='Stop']",
    ]
    _ASSISTANT_MSGS = "model-response, message-content.model-response-text, .model-response-text"
    _MODEL_PICKER = [
        "button[data-test-id='bard-mode-menu-button']",
        "button[aria-label*='mode picker']",
    ]
    _MODEL_NAMES = ("Hydrogen", "Helium", "Carbon", "Neon", "Argon", "Flash-Lite", "Flash", "Pro")
    _LOGIN_MARKERS = [
        "a[href*='accounts.google.com']",
        "button:has-text('Sign in')",
    ]

    # Narrower than _LOGIN_MARKERS: a signed-in page also links to accounts.google.com.
    _SIGNED_OUT = [
        "a[href*='ServiceLogin']",
        "a:has-text('Sign in')",
        "button:has-text('Sign in')",
    ]

    def check_ready(self, page: Page) -> None:
        url = page.url.lower()
        if "accounts.google.com" in url:
            raise LoginRequiredError(self.name)
        if first_visible(page, ["iframe[src*='recaptcha']"]):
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
        return first_visible(page, self._STOP_BTN) is not None

    def reply_model(self, page: Page) -> str | None:
        # The selected entry in the model picker ("Auto" names no model).
        picker = first_visible(page, self._MODEL_PICKER)
        return " ".join(picker.inner_text().split()) if picker else None

    def reply_label(self, model: str | None) -> str | None:
        return named_model(model, self._MODEL_NAMES)

    def extract_latest_reply(self, page: Page, prev_count: int) -> str:
        msgs = page.locator(self._ASSISTANT_MSGS)
        count = msgs.count()
        if count <= prev_count:
            return ""
        last = msgs.nth(count - 1)
        md = last.locator(".markdown, .response-content").first
        if md.count() > 0:
            return md.inner_text()
        return last.inner_text()
