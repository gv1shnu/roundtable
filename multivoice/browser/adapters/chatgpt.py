"""Site adapter for ChatGPT (chatgpt.com)."""
from __future__ import annotations

from typing import TYPE_CHECKING

from .base import (
    ChallengeRequiredError,
    LoginRequiredError,
    SiteAdapter,
    fill_composer,
    first_visible,
)

if TYPE_CHECKING:
    from playwright.sync_api import Page


class ChatGPTAdapter(SiteAdapter):
    name = "chatgpt"
    allows_guest = True
    url = "https://chatgpt.com/"

    _COMPOSER = [
        "#prompt-textarea",
        "div[contenteditable='true'][id='prompt-textarea']",
        "textarea[name='prompt-textarea']",
        "div.ProseMirror[contenteditable='true']",
        "div[role='textbox'][contenteditable='true']",
        "form textarea",
    ]
    _SEND_BTN = [
        "button[data-testid='send-button']",
        "button[aria-label='Send prompt']",
    ]
    _STOP_BTN = [
        "button[data-testid='stop-button']",
        "button[aria-label='Stop streaming']",
        "button[aria-label='Stop generating']",
    ]
    _ASSISTANT_MSGS = "[data-message-author-role='assistant']"
    _LOGIN_MARKERS = [
        "button[data-testid='login-button']",
        "a[href*='/auth/login']",
    ]

    _SIGNED_OUT = _LOGIN_MARKERS

    def check_ready(self, page: Page) -> None:
        url = page.url.lower()
        title = ""
        try:
            title = page.title().lower()
        except Exception:
            pass
        if "auth.openai.com" in url or "/auth/login" in url:
            raise LoginRequiredError(self.name)
        if "just a moment" in title or first_visible(
            page, ["iframe[src*='challenges.cloudflare.com']", "#challenge-running", "#turnstile-wrapper"]
        ):
            raise ChallengeRequiredError(
                self.name,
                "ChatGPT is showing a Cloudflare check (often triggered in headless mode). "
                "Complete it in the browser window, then send your message again.",
            )
        if first_visible(page, self._LOGIN_MARKERS) and not first_visible(page, self._COMPOSER):
            raise LoginRequiredError(self.name)

    def start_new_chat(self, page: Page) -> None:
        page.goto(self.url, wait_until="domcontentloaded")
        page.wait_for_timeout(1500)
        self.check_ready(page)
        for _ in range(40):
            if first_visible(page, self._COMPOSER):
                return
            self.check_ready(page)
            page.wait_for_timeout(500)
        self.check_ready(page)
        raise LoginRequiredError(self.name, self.no_composer_message())

    def submit_prompt(self, page: Page, prompt: str) -> int:
        self.check_ready(page)
        prev_count = page.locator(self._ASSISTANT_MSGS).count()
        # Signed-out visitors are now and then asked to log in; decline and carry on.
        stay_out = first_visible(page, ["a:has-text('Stay logged out')", "button:has-text('Stay logged out')"])
        if stay_out:
            stay_out.click()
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
        msgs = page.locator(self._ASSISTANT_MSGS)
        count = msgs.count()
        return msgs.nth(count - 1).get_attribute("data-message-model-slug") if count else None

    def reply_label(self, model: str | None) -> str | None:
        parts = (model or "").lower().split("-")
        for name in ("sol", "terra", "luna"):
            if name in parts:
                return name.title()
        # GPT-5.6 ids usually omit the name; the small "mini" one is Luna.
        if parts[:3] == ["gpt", "5", "6"]:
            return "Luna" if "mini" in parts else "Sol"
        return None

    def extract_latest_reply(self, page: Page, prev_count: int) -> str:
        msgs = page.locator(self._ASSISTANT_MSGS)
        count = msgs.count()
        if count <= prev_count:
            return ""
        last = msgs.nth(count - 1)
        markdown = last.locator(".markdown, [data-message-content]").first
        if markdown.count() > 0:
            return markdown.inner_text()
        return last.inner_text()
