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
                self._context = self._pw.chromium.launch_persistent_context(
                    channel=self.settings.channel, **launch_kwargs
                )
                return self._context
            except Exception:
                # Fall back to Playwright's bundled Chromium if Chrome isn't installed.
                pass

        self._context = self._pw.chromium.launch_persistent_context(**launch_kwargs)
        return self._context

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

    def open_login_window(self, provider: str | None = None) -> None:
        """Open a visible browser window for manual sign-in and wait until closed."""
        urls = (
            [get_adapter(provider).url]
            if provider
            else [get_adapter(p).url for p in ("gemini", "chatgpt", "claude")]
        )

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
            first_page = ctx.pages[0] if ctx.pages else ctx.new_page()
            first_page.goto(urls[0], wait_until="domcontentloaded")
            for extra_url in urls[1:]:
                p = ctx.new_page()
                p.goto(extra_url, wait_until="domcontentloaded")

            # Block until the user closes the browser window after signing in.
            try:
                while ctx.pages and any(not p.is_closed() for p in ctx.pages):
                    ctx.pages[0].wait_for_timeout(500)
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

        self.run(_login)
