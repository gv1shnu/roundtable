"""FastAPI backend for the Roundtable desktop app."""
from __future__ import annotations

import asyncio
import json
import queue
import threading
import time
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
from ..transcript import Transcript, Turn
from .store import Store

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
    join: bool = False  # once signed in, give that participant a seat


class RoundtableController:
    """Thread-safe controller bridging FastAPI, Orchestrator, and SSE clients."""

    def __init__(self, cfg: Config, say=None, data_dir: Path | None = None):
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

        self.partials: dict[str, str] = {}  # replies still being written, by name
        # Query mode shows replies before the transcript gets them.
        self._pending: list[Turn] = []
        # Without a data_dir nothing is read from or written to disk.
        self.store = Store(data_dir) if data_dir else None
        self.chat_id: str | None = None
        if self.store:
            self._restore()

    def _restore(self) -> None:
        """Put back the settings and the chat from the last run."""
        saved = self.store.settings()
        conv = saved.get("conversation", {})
        self._apply_conversation(SettingsUpdate.model_validate(conv))
        installed = self.ollama.available_models() if saved.get("participants") else []
        renamed = False
        for p in self.cfg.participants:
            mine = saved.get("participants", {}).get(p.key or p.name, {})
            if "enabled" in mine:
                p.enabled = bool(mine["enabled"])
            # A model that has since been deleted leaves the configured one in place.
            if p.backend == "ollama" and mine.get("model") in installed:
                p.model = mine["model"]
                renamed = True
        if renamed:
            name_after_models(self.cfg)
        if chat := self.store.load_chat(saved.get("current_chat") or ""):
            self._load_turns(chat)

    def _load_turns(self, chat: dict[str, Any]) -> None:
        self.chat_id = chat["id"]
        self.transcript.turns[:] = [
            Turn(t["speaker"], t["content"], t.get("label"), t.get("model")) for t in chat["turns"]
        ]

    def _turns(self) -> list[dict[str, Any]]:
        return [asdict(t) for t in [*self.transcript.turns, *self._pending]]

    def _save_chat(self) -> None:
        if not self.store or self.transcript.is_empty():
            return
        try:
            chat_id = self.store.save_chat(self.chat_id, self._turns())
            if chat_id != self.chat_id:
                self.chat_id = chat_id
                self._remember(current_chat=chat_id)
                self._emit("chats", {"chats": self.store.chats(), "chat_id": chat_id})
        except OSError as e:  # a full disk must not stop the discussion
            self._emit("error", {"message": f"Couldn't save this chat: {e}", "needs_login": False})

    def _remember(self, *, conversation=None, participants=None, **other) -> None:
        """Keep only what was changed in the app, so config.yaml still rules the rest."""
        if not self.store:
            return
        saved = self.store.settings()
        saved.setdefault("conversation", {}).update(conversation or {})
        for key, changes in (participants or {}).items():
            saved.setdefault("participants", {}).setdefault(key, {}).update(changes)
        saved.update(other)
        try:
            self.store.save_settings(saved)
        except OSError as e:
            self._emit("error", {"message": f"Couldn't save settings: {e}", "needs_login": False})

    def _apply_conversation(self, req: SettingsUpdate) -> dict[str, Any]:
        """Apply the round settings that are valid, and return them."""
        changed: dict[str, Any] = {}
        if req.context_mode in ("conversation", "query"):
            changed["context_mode"] = req.context_mode
        if req.random_order is not None:
            changed["random_order"] = req.random_order
        if req.auto_rounds is not None and req.auto_rounds >= 1:
            changed["auto_rounds"] = req.auto_rounds
        if req.max_reply_sentences is not None and req.max_reply_sentences >= 1:
            changed["max_reply_sentences"] = req.max_reply_sentences
        if req.temperature is not None:
            changed["temperature"] = float(req.temperature)
        for name, value in changed.items():
            setattr(self.cfg.conversation, name, value)
        return changed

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
            "turns": self._turns(),
            "partials": dict(self.partials),
            "chats": self.store.chats() if self.store else [],
            "chat_id": self.chat_id,
            "running": self.running,
            "login_active": self.login_active,
            "welcome": self._needs_welcome(),
            "thinking": list(self.thinking),
            "ollama_models": sorted(chat_models(self.ollama.available_models())),
        }

    def _needs_welcome(self) -> bool:
        """The first-run screen: until it is closed once, or a web account is connected."""
        web = [p for p in self.cfg.participants if p.backend == "browser"]
        if not self.store or not web or self.store.settings().get("welcomed"):
            return False
        signed_in = getattr(self.browser, "signed_in", ())
        return not any((p.provider or p.model) in signed_in for p in web)

    def finish_welcome(self) -> dict[str, Any]:
        self._remember(welcomed=True)
        state = self.snapshot()
        self._emit("state", state)
        return state

    def _seat(self, provider: str) -> None:
        """Switch on the participant whose account was just connected."""
        if provider not in getattr(self.browser, "signed_in", ()):
            return
        mine: dict[str, dict] = {}
        for p in self.cfg.participants:
            if p.backend == "browser" and (p.provider or p.model) == provider:
                p.enabled = True
                mine[p.key or p.name] = {"enabled": True}
        self._remember(participants=mine)

    def update_settings(self, req: SettingsUpdate) -> dict[str, Any]:
        changed = self._apply_conversation(req)
        mine: dict[str, dict] = {}
        if req.headless is not None and req.headless != self.cfg.browser.headless:
            self.cfg.browser.headless = req.headless
            if not self.running:
                self.browser.close()
        if req.models:
            installed = self.ollama.available_models()
            for p in self.cfg.participants:
                if p.backend == "ollama" and req.models.get(p.name) in installed:
                    p.model = req.models[p.name]
                    mine.setdefault(p.key or p.name, {})["model"] = p.model
            name_after_models(self.cfg)
        if req.participants:
            newly_enabled_browser = []
            for p in self.cfg.participants:
                if p.name in req.participants:
                    new_val = bool(req.participants[p.name])
                    was_enabled = p.enabled
                    p.enabled = new_val
                    mine.setdefault(p.key or p.name, {})["enabled"] = new_val
                    if new_val and not was_enabled and p.backend == "browser":
                        newly_enabled_browser.append(p)
            for p in newly_enabled_browser:
                provider = p.provider or p.model
                threading.Thread(
                    target=self._check_sign_in,
                    args=(p.name, provider),
                    daemon=True,
                ).start()
        self._remember(conversation=changed, participants=mine)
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
            self._save_chat()

        self._emit("status", {"running": True, "thinking": []})
        threading.Thread(target=self._run_rounds, daemon=True).start()

    def _run_rounds(self) -> None:
        challenged = False
        query = False
        try:
            def on_thinking(participant) -> None:
                if participant.name not in self.thinking:
                    self.thinking.append(participant.name)
                self._emit("status", {"running": True, "thinking": list(self.thinking)})

            shown: dict[str, float] = {}

            def on_partial(participant, text: str) -> None:
                self.partials[participant.name] = text
                # A model can send dozens of pieces a second; the screen needs fewer.
                now = time.monotonic()
                if now - shown.get(participant.name, 0) >= 0.05:
                    shown[participant.name] = now
                    self._emit("partial", {"speaker": participant.name, "content": text})

            def on_reply(participant, text: str) -> None:
                self.partials.pop(participant.name, None)
                if query:
                    label, model = self.orch.reply_info(participant)
                    self._pending.append(Turn(participant.name, text.strip(), label, model))
                self._save_chat()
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
                self.partials.pop(participant.name, None)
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
                # Read once per round: the switch can be flipped while one runs.
                query = self.cfg.conversation.context_mode == "query"
                self.orch.round(
                    on_reply=on_reply, on_thinking=on_thinking, on_error=on_error, on_partial=on_partial
                )
                self._pending.clear()  # the transcript has them now
        except Exception as exc:  # noqa: BLE001
            self._emit("error", {"message": str(exc), "needs_login": False})
        finally:
            if challenged and self.cfg.browser.headless:
                self._show_browser_window()  # so the next message can be checked by hand
            # If the round broke off, keep what was already shown.
            self.transcript.turns.extend(self._pending)
            self._pending.clear()
            self._save_chat()
            self.thinking.clear()
            self.partials.clear()
            self.running = False
            self._emit("status", {"running": False, "thinking": []})
            self._emit("state", self.snapshot())  # who is signed in may have changed

    def open_login(self, provider: str | None = None, join: bool = False) -> None:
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
                if join and provider:
                    self._seat(provider)
            except Exception as exc:  # noqa: BLE001
                self._emit("error", {"message": f"Login window error: {exc}", "needs_login": False})
            finally:
                self.login_active = False
                self._emit("login", {"active": False, "provider": provider})
                self._emit("state", self.snapshot())

        threading.Thread(target=_worker, daemon=True).start()

    def _require_idle(self) -> None:
        if self.running:
            raise HTTPException(status_code=409, detail="Wait for the active round to finish.")

    def _switched_chat(self) -> dict[str, Any]:
        self.orch.reset_session()  # web tabs start over and are sent the history
        self._remember(current_chat=self.chat_id)
        state = self.snapshot()
        self._emit("state", state)
        return state

    def reset(self) -> dict[str, Any]:
        """Start a new chat. The one on screen stays in the list."""
        with self._lock:
            self._require_idle()
            self.transcript.turns.clear()
            self.chat_id = None
            return self._switched_chat()

    def open_chat(self, chat_id: str) -> dict[str, Any]:
        with self._lock:
            self._require_idle()
            chat = self.store.load_chat(chat_id) if self.store else None
            if not chat:
                raise HTTPException(status_code=404, detail="That chat no longer exists.")
            self._load_turns(chat)
            return self._switched_chat()

    def delete_chat(self, chat_id: str) -> dict[str, Any]:
        with self._lock:
            self._require_idle()
            if not self.store or not self.store.delete_chat(chat_id):
                raise HTTPException(status_code=404, detail="That chat no longer exists.")
            if chat_id == self.chat_id:
                self.transcript.turns.clear()
                self.chat_id = None
                return self._switched_chat()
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


def create_app(cfg: Config, say=None, data_dir: Path | None = None) -> FastAPI:
    app = FastAPI(title="Roundtable Desktop")
    ctrl = RoundtableController(cfg, say=say, data_dir=data_dir)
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
        ctrl.open_login(req.provider, req.join)
        return {"status": "login_opened"}

    @app.post("/api/welcome/done")
    def post_welcome_done() -> dict[str, Any]:
        return ctrl.finish_welcome()

    @app.post("/api/reset")
    def post_reset() -> dict[str, Any]:
        return ctrl.reset()

    @app.post("/api/chats/{chat_id}/open")
    def post_open_chat(chat_id: str) -> dict[str, Any]:
        return ctrl.open_chat(chat_id)

    @app.delete("/api/chats/{chat_id}")
    def delete_chat(chat_id: str) -> dict[str, Any]:
        return ctrl.delete_chat(chat_id)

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
