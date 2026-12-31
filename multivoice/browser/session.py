"""Thread-safe Playwright persistent browser session manager."""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Callable, TypeVar

from ..config import BrowserSettings
from ..server import BROWSERS
from .adapters import get_adapter

if TYPE_CHECKING:
    from playwright.sync_api import BrowserContext, Page, Playwright

T = TypeVar("T")


def wait_for_sign_in(ctx, tabs, poll_ms: int = 500, settle: int = 6) -> list[bool]:
    """Return once every (adapter, page) is signed in or closed.

    The result says which pages looked signed in when last seen.

    A page must look signed in `settle` polls in a row, because a site can draw its
    chat box before its sign-in button.
    """
    streak = [0] * len(tabs)
    while True:
        waiting = False
        for i, (adapter, page) in enumerate(tabs):
            if page.is_closed() or streak[i] >= settle:
                continue
            try:
                streak[i] = streak[i] + 1 if adapter.is_signed_in(page) else 0
            except Exception:  # the page is between two addresses
                streak[i] = 0
            waiting = waiting or streak[i] < settle
        open_pages = [p for p in ctx.pages if not p.is_closed()]
        if not waiting or not open_pages:
            return [count > 0 for count in streak]
        open_pages[0].wait_for_timeout(poll_ms)


class BrowserSession:
    """Runs Playwright sync_api on a dedicated actor thread with a persistent profile."""

    def __init__(self, settings: BrowserSettings):
        self.settings = settings
        self.profile_dir = Path(settings.profile_dir).expanduser().resolve()
        self.profile_dir.mkdir(parents=True, exist_ok=True)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="playwright")
        self._pw: Playwright | None = None
        self._context: BrowserContext | None = None
        self._pages: dict[str, Page] = {}

    def run(self, fn: Callable[[], T]) -> T:
        """Execute a callable on the Playwright thread."""
        return self._executor.submit(fn).result()

    def _ensure_context(self, headless: bool | None = None) -> BrowserContext:
        if self._context is not None:
            return self._context
        from playwright.sync_api import sync_playwright

        if BROWSERS.exists():
            os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(BROWSERS)
        if self._pw is None:
            self._pw = sync_playwright().start()
        use_headless = self.settings.headless if headless is None else headless
        launch_kwargs: dict = {
            "user_data_dir": str(self.profile_dir),
            "headless": use_headless,
            "viewport": {"width": 1280, "height": 800},
            "args": ["--disable-blink-features=AutomationControlled"],
        }
        if self.settings.channel:
            try:
                return self._keep(self._pw.chromium.launch_persistent_context(
                    channel=self.settings.channel, **launch_kwargs
                ))
            except Exception:
                # Fall back to Playwright's bundled Chromium if Chrome isn't installed.
                pass

        return self._keep(self._pw.chromium.launch_persistent_context(**launch_kwargs))

    def _keep(self, context: BrowserContext) -> BrowserContext:
        # If the person closes the browser window, open a fresh one next time.
        def _closed(_) -> None:
            if self._context is context:
                self._context = None
                self._pages.clear()

        context.on("close", _closed)
        self._context = context
        return context

    def get_page(self, key: str) -> Page:
        """Return an existing tab for `key` or open a new one."""
        ctx = self._ensure_context()
        page = self._pages.get(key)
        if page is not None and not page.is_closed():
            return page
        page = ctx.new_page()
        self._pages[key] = page
        return page

    def close_pages(self) -> None:
        for page in self._pages.values():
            try:
                if not page.is_closed():
                    page.close()
            except Exception:
                pass
        self._pages.clear()

    def close(self) -> None:
        def _close():
            self.close_pages()
            if self._context is not None:
                try:
                    self._context.close()
                except Exception:
                    pass
                self._context = None
            if self._pw is not None:
                try:
                    self._pw.stop()
                except Exception:
                    pass
                self._pw = None

        try:
            self.run(_close)
        except Exception:
            pass

    def open_login_window(self, provider: str | None = None) -> dict[str, bool]:
        """Open a visible browser window for manual sign-in; it closes itself once signed in."""
        adapters = [get_adapter(p) for p in ([provider] if provider else ("gemini", "chatgpt", "claude"))]

        def _login():
            # Close any headless context first so user_data_dir is unlocked.
            if self._context is not None:
                self.close_pages()
                self._context.close()
                self._context = None
            if self._pw is not None:
                self._pw.stop()
                self._pw = None

            ctx = self._ensure_context(headless=False)
            tabs = []
            for i, adapter in enumerate(adapters):
                page = ctx.pages[0] if i == 0 and ctx.pages else ctx.new_page()
                page.goto(adapter.url, wait_until="domcontentloaded")
                tabs.append((adapter, page))

            # Wait until every site is signed in, or the user closes the window.
            seen: list[bool] = []
            try:
                seen = wait_for_sign_in(ctx, tabs)
            except Exception:
                pass
            finally:
                try:
                    ctx.close()
                except Exception:
                    pass
                self._context = None
                if self._pw is not None:
                    try:
                        self._pw.stop()
                    except Exception:
                        pass
                    self._pw = None
            return {adapter.name: ok for adapter, ok in zip(adapters, seen)}

        return self.run(_login)
