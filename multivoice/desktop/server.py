"""FastAPI backend for the Roundtable desktop app."""
from __future__ import annotations

import asyncio
import json
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

from ..browser import BrowserAutomationError, BrowserLLM, ChallengeRequiredError, LoginRequiredError
from ..config import Config
from ..llm import LLM, LLMRouter
from ..local_models import chat_models, name_after_models
from ..orchestrator import Orchestrator
from ..transcript import Transcript

STATIC_DIR = Path(__file__).resolve().parent / "static"


class SettingsUpdate(BaseModel):
    context_mode: str | None = None
    random_order: bool | None = None
    auto_rounds: int | None = None
    max_reply_sentences: int | None = None
    temperature: float | None = None
    headless: bool | None = None
    participants: dict[str, bool] | None = None
    models: dict[str, str] | None = None


class MessageRequest(BaseModel):
    message: str = ""


class LoginRequest(BaseModel):
    provider: str | None = None


class RoundtableController:
    """Thread-safe controller bridging FastAPI, Orchestrator, and SSE clients."""

    def __init__(self, cfg: Config, say=None):
        self.cfg = cfg
        self.say = say
        self._speech = ThreadPoolExecutor(max_workers=1, thread_name_prefix="speech")
        self.ollama = LLM(cfg.ollama_host, cfg.conversation.local_timeout_seconds)
        self.browser = BrowserLLM(cfg.browser)
        self.router = LLMRouter(self.ollama, self.browser)
        self.transcript = Transcript()
        self.orch = Orchestrator(cfg, self.router, self.transcript)

        self._lock = threading.Lock()
        self.running = False
        self.login_active = False
        self.thinking: list[str] = []
        self._subscribers: list[queue.Queue[str]] = []

    def _emit(self, event: str, data: dict[str, Any]) -> None:
        payload = f"event: {event}\ndata: {json.dumps(data)}\n\n"
        dead: list[queue.Queue[str]] = []
        for q in self._subscribers:
            try:
                q.put_nowait(payload)
            except Exception:
                dead.append(q)
        for q in dead:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def snapshot(self) -> dict[str, Any]:
        return {
            "participants": [
                {
                    "name": p.name,
                    "backend": p.backend,
                    "provider": p.provider,
                    "model": p.model,
                    "persona": p.persona,
                    "enabled": p.enabled,
                    "signed_in": p.backend == "browser"
                    and (p.provider or p.model) in getattr(self.browser, "signed_in", ()),
                }
                for p in self.cfg.participants
            ],
            "conversation": asdict(self.cfg.conversation),
            "browser": {
                "headless": self.cfg.browser.headless,
                "timeout_seconds": self.cfg.browser.timeout_seconds,
            },
            "turns": [
                {"speaker": t.speaker, "content": t.content, "label": t.label, "model": t.model}
                for t in self.transcript.turns
            ],
            "running": self.running,
            "login_active": self.login_active,
            "thinking": list(self.thinking),
            "ollama_models": sorted(chat_models(self.ollama.available_models())),
        }

    def update_settings(self, req: SettingsUpdate) -> dict[str, Any]:
        if req.context_mode in ("conversation", "query"):
            self.cfg.conversation.context_mode = req.context_mode
        if req.random_order is not None:
            self.cfg.conversation.random_order = req.random_order
        if req.auto_rounds is not None and req.auto_rounds >= 1:
            self.cfg.conversation.auto_rounds = req.auto_rounds
        if req.max_reply_sentences is not None and req.max_reply_sentences >= 1:
            self.cfg.conversation.max_reply_sentences = req.max_reply_sentences
        if req.temperature is not None:
            self.cfg.conversation.temperature = float(req.temperature)
        if req.headless is not None and req.headless != self.cfg.browser.headless:
            self.cfg.browser.headless = req.headless
            if not self.running:
                self.browser.close()
        if req.models:
            installed = self.ollama.available_models()
            for p in self.cfg.participants:
                if p.backend == "ollama" and req.models.get(p.name) in installed:
                    p.model = req.models[p.name]
            name_after_models(self.cfg)
        if req.participants:
            newly_enabled_browser = []
            for p in self.cfg.participants:
                if p.name in req.participants:
                    new_val = bool(req.participants[p.name])
                    was_enabled = p.enabled
                    p.enabled = new_val
                    if new_val and not was_enabled and p.backend == "browser":
                        newly_enabled_browser.append(p)
            for p in newly_enabled_browser:
                provider = p.provider or p.model
                threading.Thread(
                    target=self._check_sign_in,
                    args=(p.name, provider),
                    daemon=True,
                ).start()
        state = self.snapshot()
        self._emit("state", state)
        return state

    def _check_sign_in(self, name: str, provider: str) -> None:
        """After a participant is switched on: learn whether to offer Sign in.

        Never opens a window, so it only looks while the browser is hidden.
        """
        if not self.cfg.browser.headless or self.running or self.login_active:
            return
        self._emit("status", {"running": False, "thinking": [f"Checking {name} sign-in"]})
        try:
            self.browser.sign_in_status(provider)
        except Exception:  # noqa: BLE001  (the Sign in button just stays)
            pass
        finally:
            self._emit("status", {"running": self.running, "thinking": list(self.thinking)})
            self._emit("state", self.snapshot())

    def _show_browser_window(self) -> None:
        self.cfg.browser.headless = False
        self.browser.close()
        self._emit("state", self.snapshot())

    def start_or_continue(self, message: str = "") -> None:
        with self._lock:
            if self.running:
                raise HTTPException(status_code=409, detail="A round is already running.")
            if not any(p.enabled for p in self.cfg.participants):
                raise HTTPException(status_code=400, detail="Enable at least one participant.")
            text = message.strip()
            if not text and self.transcript.is_empty():
                raise HTTPException(status_code=400, detail="Enter an opening topic first.")
            self.running = True
            if text:
                self.transcript.add("User", text)
                self._emit("turn", {"speaker": "User", "content": text})

        self._emit("status", {"running": True, "thinking": []})
        threading.Thread(target=self._run_rounds, daemon=True).start()

    def _run_rounds(self) -> None:
        challenged = False
        try:
            def on_thinking(participant) -> None:
                if participant.name not in self.thinking:
                    self.thinking.append(participant.name)
                self._emit("status", {"running": True, "thinking": list(self.thinking)})

            def on_reply(participant, text: str) -> None:
                if participant.name in self.thinking:
                    self.thinking.remove(participant.name)
                label, model = self.orch.reply_info(participant)
                self._emit(
                    "turn",
                    {
                        "label": label,
                        "model": model,
                        "speaker": participant.name,
                        "content": text,
                        "backend": participant.backend,
                        "provider": participant.provider,
                    },
                )
                self._emit("status", {"running": True, "thinking": list(self.thinking)})
                if self.say and self.cfg.conversation.context_mode == "query":
                    # Speaking must not hold back the next reply from the screen.
                    self._speech.submit(self.say, participant.name, text)
                elif self.say:
                    try:
                        self.say(participant.name, text)
                    except Exception:
                        pass

            def on_error(participant, exc: Exception) -> None:
                nonlocal challenged
                challenged = challenged or isinstance(exc, ChallengeRequiredError)
                if participant.name in self.thinking:
                    self.thinking.remove(participant.name)
                browser = isinstance(exc, BrowserAutomationError)
                if isinstance(exc, LoginRequiredError) and hasattr(self.browser, "set_signed_in"):
                    self.browser.set_signed_in(exc.provider, False)
                self._emit(
                    "error",
                    {
                        "message": f"{participant.name}: {exc}",
                        "provider": participant.provider if browser else None,
                        "needs_login": browser,
                    },
                )
                self._emit("status", {"running": True, "thinking": list(self.thinking)})

            for _ in range(self.cfg.conversation.auto_rounds):
                self.orch.round(on_reply=on_reply, on_thinking=on_thinking, on_error=on_error)
        except Exception as exc:  # noqa: BLE001
            self._emit("error", {"message": str(exc), "needs_login": False})
        finally:
            if challenged and self.cfg.browser.headless:
                self._show_browser_window()  # so the next message can be checked by hand
            self.thinking.clear()
            self.running = False
            self._emit("status", {"running": False, "thinking": []})
            self._emit("state", self.snapshot())  # who is signed in may have changed

    def open_login(self, provider: str | None = None) -> None:
        with self._lock:
            if self.running:
                raise HTTPException(status_code=409, detail="Wait for the active round to finish.")
            if self.login_active:
                raise HTTPException(status_code=409, detail="A login window is already open.")
            self.login_active = True

        self._emit("login", {"active": True, "provider": provider})

        def _worker() -> None:
            try:
                self.browser.open_login_window(provider)
            except Exception as exc:  # noqa: BLE001
                self._emit("error", {"message": f"Login window error: {exc}", "needs_login": False})
            finally:
                self.login_active = False
                self._emit("login", {"active": False, "provider": provider})
                self._emit("state", self.snapshot())

        threading.Thread(target=_worker, daemon=True).start()

    def reset(self) -> dict[str, Any]:
        with self._lock:
            if self.running:
                raise HTTPException(status_code=409, detail="Cannot reset while a round is running.")
            self.transcript.turns.clear()
            self.orch.reset_session()
            state = self.snapshot()
            self._emit("state", state)
            return state

    def subscribe(self) -> queue.Queue[str]:
        q: queue.Queue[str] = queue.Queue()
        self._subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue[str]) -> None:
        if q in self._subscribers:
            self._subscribers.remove(q)


def create_app(cfg: Config, say=None) -> FastAPI:
    app = FastAPI(title="Roundtable Desktop")
    ctrl = RoundtableController(cfg, say=say)
    app.state.controller = ctrl

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (STATIC_DIR / "index.html").read_text(encoding="utf-8")

    @app.get("/api/state")
    def get_state() -> dict[str, Any]:
        return ctrl.snapshot()

    @app.post("/api/settings")
    def post_settings(req: SettingsUpdate) -> dict[str, Any]:
        return ctrl.update_settings(req)

    @app.post("/api/round/start")
    def post_start(req: MessageRequest) -> dict[str, str]:
        ctrl.start_or_continue(req.message)
        return {"status": "started"}

    @app.post("/api/round/next")
    def post_next() -> dict[str, str]:
        ctrl.start_or_continue("")
        return {"status": "started"}

    @app.post("/api/login")
    def post_login(req: LoginRequest) -> dict[str, str]:
        ctrl.open_login(req.provider)
        return {"status": "login_opened"}

    @app.post("/api/reset")
    def post_reset() -> dict[str, Any]:
        return ctrl.reset()

    @app.get("/api/events")
    async def events():
        q = ctrl.subscribe()

        async def stream():
            try:
                yield f"event: state\ndata: {json.dumps(ctrl.snapshot())}\n\n"
                while True:
                    try:
                        msg = q.get_nowait()
                        yield msg
                    except queue.Empty:
                        await asyncio.sleep(0.15)
            finally:
                ctrl.unsubscribe(q)

        return StreamingResponse(stream(), media_type="text/event-stream")

    @app.on_event("shutdown")
    def on_shutdown() -> None:
        ctrl.router.close()

    return app
