"""Base classes and shared helpers for browser-automated LLM site adapters."""
from __future__ import annotations

import re
import time
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from playwright.sync_api import Locator, Page


class BrowserAutomationError(RuntimeError):
    """Base error for browser-automated provider failures."""


class LoginRequiredError(BrowserAutomationError):
    """Raised when a provider requires the user to sign in manually."""

    def __init__(self, provider: str, message: str | None = None):
        self.provider = provider
        super().__init__(
            message
            or f"{provider} is not signed in. Open the login window via the Desktop UI or `python run.py --login {provider}`."
        )


class ChallengeRequiredError(BrowserAutomationError):
    """Raised when a provider presents a CAPTCHA or human-verification gate."""

    def __init__(self, provider: str, message: str | None = None):
        self.provider = provider
        super().__init__(
            message
            or f"{provider} presented a human-verification check. Please complete it manually via `python run.py --login {provider}`."
        )


class SiteAdapter(ABC):
    """Encapsulates DOM interaction for one web chat provider."""

    name: str
    url: str
    allows_guest = False  # the site lets signed-out visitors chat

    @abstractmethod
    def check_ready(self, page: Page) -> None:
        """Raise LoginRequiredError or ChallengeRequiredError if not ready to chat."""

    @abstractmethod
    def start_new_chat(self, page: Page) -> None:
        """Navigate to a fresh chat thread and wait for the composer."""

    @abstractmethod
    def submit_prompt(self, page: Page, prompt: str) -> int:
        """Insert prompt into the composer and submit it.

        Returns the previous assistant message count so response polling knows
        when a new reply has started.
        """

    @abstractmethod
    def is_generating(self, page: Page) -> bool:
        """Return True while the provider is still streaming a reply."""

    @abstractmethod
    def extract_latest_reply(self, page: Page, prev_count: int) -> str:
        """Return the latest assistant reply text if available, else ''."""

    def is_signed_in(self, page: Page) -> bool:
        """True once the chat box is there and nothing on the page still offers sign-in.

        Some sites show a chat box to signed-out visitors, so the box alone is not enough.
        """
        url = page.url.lower()
        if not url.startswith(self.url_origin) or "/login" in url or "/auth/" in url:
            return False
        return first_visible(page, self._COMPOSER) is not None and first_visible(page, self._SIGNED_OUT) is None

    def has_chat_box(self, page: Page) -> bool:
        return page.url.lower().startswith(self.url_origin) and first_visible(page, self._COMPOSER) is not None

    @property
    def url_origin(self) -> str:
        return "/".join(self.url.split("/")[:3]) + "/"

    def reopen_chat(self, page: Page, url: str) -> bool:
        """Go back to an earlier chat. False if it can't be shown again."""
        page.goto(url, wait_until="domcontentloaded")
        for _ in range(20):
            page.wait_for_timeout(500)
            self.check_ready(page)
            # Wait for the old replies too, or one of them would be read as the new one.
            if first_visible(page, self._COMPOSER) and page.locator(self._ASSISTANT_MSGS).count():
                page.wait_for_timeout(1000)
                return True
        return False

    def reply_model(self, page: Page) -> str | None:
        """The model id the site shows for its latest reply, if it shows one."""
        return None

    def reply_label(self, model: str | None) -> str | None:
        """The name to show in the chat for that model, or None for the participant's own."""
        return None

    def wait_for_reply(
        self,
        page: Page,
        prev_count: int,
        timeout_seconds: int = 120,
        poll_interval_ms: int = 500,
    ) -> str:
        """Poll until streaming stops and the extracted reply text stabilizes."""
        deadline = time.monotonic() + timeout_seconds
        poll_s = max(0.15, poll_interval_ms / 1000.0)
        last_text = ""
        stable_ticks = 0

        while time.monotonic() < deadline:
            self.check_ready(page)
            generating = self.is_generating(page)
            text = self.extract_latest_reply(page, prev_count).strip()

            if text and not generating:
                if text == last_text:
                    stable_ticks += 1
                    if stable_ticks >= 2:
                        return text
                else:
                    last_text = text
                    stable_ticks = 0
            else:
                if text != last_text:
                    last_text = text
                stable_ticks = 0

            page.wait_for_timeout(int(poll_s * 1000))

        if last_text:
            return last_text
        raise BrowserAutomationError(self.timeout_message(timeout_seconds))

    def timeout_message(self, seconds: int) -> str:
        return (
            f"{self.name} sent no reply within {seconds}s. You may be over your usage "
            "limit, or the site may have changed. Use Sign in on its card to check the account."
        )

    def no_composer_message(self) -> str:
        return (
            f"Couldn't find the message box on {self.name}. You may be signed out or over "
            "your usage limit, or the site may have changed. Use Sign in on its card."
        )


def first_visible(page: Page, selectors: list[str]) -> Locator | None:
    """Return the first locator matching any selector that is currently visible."""
    for sel in selectors:
        loc = page.locator(sel).first
        try:
            if loc.count() > 0 and loc.is_visible():
                return loc
        except Exception:
            continue
    return None


def named_model(text: str | None, names: tuple[str, ...]) -> str | None:
    """The first of `names` (longest first where they overlap) that appears as a word in `text`."""
    for name in names:
        if re.search(rf"(?<![\w-]){name}(?![\w-])", text or "", re.IGNORECASE):
            return name
    return None


def fill_composer(locator: Locator, text: str) -> None:
    """Fill either a <textarea> or a contenteditable composer reliably."""
    locator.click()
    tag = locator.evaluate("el => el.tagName.toLowerCase()")
    if tag in ("textarea", "input"):
        locator.fill(text)
    else:
        # contenteditable (ProseMirror / Quill): select all, clear, and insert text
        locator.press("Meta+a" if _is_mac(locator) else "Control+a")
        locator.press("Backspace")
        locator.page.keyboard.insert_text(text)


def _is_mac(locator: Locator) -> bool:
    try:
        return "mac" in locator.evaluate("() => navigator.platform.toLowerCase()")
    except Exception:
        return False
