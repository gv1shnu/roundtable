"""Verify hybrid Ollama/browser routing, delta prompting, and desktop API endpoints."""
from __future__ import annotations

import json
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from fastapi.testclient import TestClient

from multivoice.browser.adapters.chatgpt import ChatGPTAdapter
from multivoice.browser.adapters.claude import ClaudeAdapter
from multivoice.browser.adapters.gemini import GeminiAdapter
from multivoice.browser.session import wait_for_sign_in
from multivoice.browser.client import BrowserLLM, _TabState
from multivoice.config import BrowserSettings, Config, ConversationSettings, Participant, load_config
from multivoice.desktop.server import SettingsUpdate, create_app
from multivoice.llm import LLM, LLMRouter, SlowReplyError
from multivoice.local_models import name_after_models, use_downloaded_models
from multivoice.orchestrator import Orchestrator
from multivoice.transcript import Transcript


class FakeOllama:
    def __init__(self):
        self.calls: list[tuple[str, str]] = []

    def available_models(self) -> list[str]:
        return ["gemma3:12b"]

    def generate(self, model: str, system: str, prompt: str, temperature: float = 0.8) -> str:
        self.calls.append((model, prompt))
        return f"OLLAMA[{model}]"


class FakeBrowser:
    def __init__(self):
        self.calls: list[tuple[str, str | None]] = []
        self.batch_calls: list[list[str]] = []

    def generate(self, participant, system: str, prompt: str, delta_prompt: str | None = None) -> str:
        self.calls.append((participant.name, delta_prompt))
        return f"BROWSER[{participant.name}]"

    def generate_batch(self, requests, on_result=None) -> dict[str, str]:
        self.batch_calls.append([p.name for p, *_ in requests])
        for p, *_ in requests:
            if on_result:
                on_result(p.name, f"BATCH[{p.name}]")
        return {}

    def reset_session(self) -> None:
        pass

    def close(self) -> None:
        pass


def test_config_loads_browser_participants() -> None:
    cfg = load_config("config.yaml")
    browser_parts = [p for p in cfg.participants if p.backend == "browser"]
    assert {p.provider for p in browser_parts} == {"gemini", "chatgpt", "claude"}
    assert cfg.browser.timeout_seconds == 120


def test_hybrid_conversation_and_query_modes() -> None:
    cfg = Config(
        participants=[
            Participant(name="Local", model="gemma3:12b", persona="local", backend="ollama"),
            Participant(name="Gemini", model="gemini.google.com", persona="gem", backend="browser", provider="gemini"),
            Participant(name="Claude", model="claude.ai", persona="cld", backend="browser", provider="claude"),
        ],
        # The hand-off checks below depend on the listed order.
        conversation=ConversationSettings(context_mode="conversation", random_order=False),
    )
    ollama = FakeOllama()
    browser = FakeBrowser()
    router = LLMRouter(ollama, browser)  # type: ignore[arg-type]
    tr = Transcript()
    tr.add("User", "Topic A")
    orch = Orchestrator(cfg, router, tr)

    orch.round()
    assert [t.speaker for t in tr.turns] == ["User", "Local", "Gemini", "Claude"]
    # Gemini saw User + Local in its delta; Claude saw User + Local + Gemini
    assert "Local: OLLAMA[gemma3:12b]" in (browser.calls[0][1] or "")
    assert "Gemini: BROWSER[Gemini]" in (browser.calls[1][1] or "")

    # Switch to query mode: browser participants should batch together
    cfg.conversation.context_mode = "query"
    orch.round()
    assert browser.batch_calls == [["Gemini", "Claude"]]


def test_desktop_api() -> None:
    cfg = load_config("config.yaml")
    app = create_app(cfg)
    client = TestClient(app)

    home = client.get("/")
    assert home.status_code == 200
    assert "Roundtable" in home.text

    state = client.get("/api/state").json()
    assert len(state["participants"]) == 6
    assert state["conversation"]["context_mode"] == "conversation"

    updated = client.post(
        "/api/settings",
        json={"context_mode": "query", "participants": {"ChatGPT": False}},
    ).json()
    assert updated["conversation"]["context_mode"] == "query"
    sol = next(p for p in updated["participants"] if p["name"] == "ChatGPT")
    assert sol["enabled"] is False

    reset = client.post("/api/reset").json()
    assert reset["turns"] == []


def test_disabled_participants_receive_no_requests() -> None:
    cfg = Config(
        participants=[
            Participant(name="Local", model="gemma3:12b", persona="local", backend="ollama", enabled=True),
            Participant(name="Sol", model="chatgpt.com", persona="sol", backend="browser", provider="chatgpt", enabled=False),
        ],
    )
    ollama = FakeOllama()
    browser = FakeBrowser()
    router = LLMRouter(ollama, browser)  # type: ignore[arg-type]
    tr = Transcript()
    tr.add("User", "Topic")
    Orchestrator(cfg, router, tr).round()

    assert [t.speaker for t in tr.turns] == ["User", "Local"]
    assert browser.calls == []
    assert browser.batch_calls == []


def _web(*names: str, mode: str) -> Config:
    return Config(
        participants=[
            Participant(name=n, model=n, persona=n, backend="browser", provider="claude") for n in names
        ],
        conversation=ConversationSettings(context_mode=mode, random_order=False),
    )


def test_query_mode_tabs_receive_every_other_reply() -> None:
    class Recorder(FakeBrowser):
        def generate_batch(self, requests, on_result=None) -> dict[str, str]:
            self.sent = {p.name: delta for p, _, _, delta in requests}
            for p, *_ in requests:
                on_result(p.name, f"reply-{p.name}")
            return {}

    browser = Recorder()
    tr = Transcript()
    tr.add("User", "Topic")
    orch = Orchestrator(_web("A", "B", "C", mode="query"), LLMRouter(FakeOllama(), browser), tr)  # type: ignore[arg-type]
    orch.round()
    orch.round()
    for me in "ABC":
        for other in "ABC":
            assert (f"reply-{other}" in (browser.sent[me] or "")) == (me != other)


@pytest.mark.parametrize("mode", ["conversation", "query"])
def test_one_failure_does_not_stop_the_others(mode: str) -> None:
    class Flaky(FakeBrowser):
        def generate(self, participant, system, prompt, delta_prompt=None) -> str:
            if participant.name == "B":
                raise RuntimeError("signed out")
            return "ok"

        def generate_batch(self, requests, on_result=None) -> dict:
            for p, *_ in requests:
                on_result(p.name, RuntimeError("signed out") if p.name == "B" else "ok")
            return {}

    tr = Transcript()
    tr.add("User", "Topic")
    orch = Orchestrator(_web("A", "B", "C", mode=mode), LLMRouter(FakeOllama(), Flaky()), tr)  # type: ignore[arg-type]
    failed: list[str] = []
    orch.round(on_error=lambda p, e: failed.append(p.name))
    assert failed == ["B"]
    assert [t.speaker for t in tr.turns] == ["User", "A", "C"]


def test_chatgpt_reply_is_labelled_with_its_model() -> None:
    label = ChatGPTAdapter().reply_label
    assert label("gpt-5-6-thinking") == "Sol"
    assert label("gpt-5-6-t-mini") == "Luna"
    assert label("gpt-5-6-terra") == "Terra"
    assert label("something-else") is None and label(None) is None

    class Labelled(FakeBrowser):
        def reply_info(self, name: str):
            return "Luna", "gpt-5-6-t-mini"

    tr = Transcript()
    tr.add("User", "Topic")
    Orchestrator(_web("ChatGPT", mode="conversation"), LLMRouter(FakeOllama(), Labelled()), tr).round()  # type: ignore[arg-type]
    assert (tr.turns[-1].speaker, tr.turns[-1].label) == ("ChatGPT", "Luna")


def test_gemini_and_claude_labels_come_from_the_model_picker() -> None:
    gemini = GeminiAdapter().reply_label
    assert gemini("Hydrogen") == "Hydrogen"
    assert gemini("3.5 Flash-Lite") == "Flash-Lite"
    assert gemini("Auto") is None and gemini(None) is None

    claude = ClaudeAdapter().reply_label
    assert claude("Sonnet 5.6") == "Sonnet"
    assert claude("Claude Opus 5.6 Extended") == "Opus"
    assert claude("") is None


def test_sign_in_window_waits_until_every_site_is_signed_in() -> None:
    class Page:
        def __init__(self, signed_in_after: int):
            self.polls, self.after = 0, signed_in_after

        def is_closed(self) -> bool:
            return False

        def wait_for_timeout(self, ms: int) -> None:
            pass

    class Site:
        def is_signed_in(self, page) -> bool:
            page.polls += 1
            return page.polls > page.after

    pages = [Page(0), Page(10)]
    ctx = type("Ctx", (), {"pages": pages})()
    wait_for_sign_in(ctx, [(Site(), p) for p in pages], settle=3)
    assert [p.polls for p in pages] == [3, 13]


def test_missing_local_models_are_swapped_for_installed_ones() -> None:
    installed = [
        "hf.co/unsloth/gemma-4-12b-it-GGUF:Q4_K_M", "gemma4:e2b", "gemma4:12b", "gemma3:27b",
        "gemma3:27b-fiction", "qwen2.5vl:32b", "qwen2.5-coder:32b", "qwen3.5:9b", "qwen3.8:27b",
        "llama3.1:8b", "nomic-embed-text:latest",
    ]
    cfg = Config(participants=[
        Participant(name=n, model=m, persona=n)
        for n, m in (("A", "gemma3:12b"), ("B", "llama3.1:8b"), ("C", "qwen3.6:latest"), ("D", "mistral:7b"))
    ])
    assert len(use_downloaded_models(cfg, installed)) == 2
    assert [p.model for p in cfg.participants] == ["gemma4:12b", "llama3.1:8b", "qwen3.8:27b", "mistral:7b"]


@pytest.mark.parametrize("headless", [True, False])
@pytest.mark.parametrize("status", ["ready", "signed_out", "challenge"])
def test_switching_on_a_web_participant_never_opens_a_window(headless, status) -> None:
    ctrl = create_app(_web("A", mode="conversation")).state.controller
    ctrl.cfg.browser.headless = headless
    checked: list[str] = []

    class Site(FakeBrowser):
        def sign_in_status(self, provider: str) -> str:
            checked.append(provider)
            return status

        def open_login_window(self, provider: str) -> None:
            raise AssertionError("opened a window")

    ctrl.browser = Site()
    ctrl._check_sign_in("A", "claude")
    assert bool(checked) == headless  # a visible browser would pop up just to check
    assert not ctrl.login_active and ctrl.cfg.browser.headless == headless


def test_sign_in_is_remembered_and_hides_the_button() -> None:
    settings = BrowserSettings(profile_dir=tempfile.mkdtemp())
    llm = BrowserLLM(settings)
    llm.set_signed_in("claude", True)
    llm.close()

    ctrl = create_app(_web("A", mode="conversation")).state.controller
    ctrl.browser = BrowserLLM(settings)
    assert ctrl.snapshot()["participants"][0]["signed_in"] is True
    ctrl.browser.set_signed_in("claude", False)
    assert ctrl.snapshot()["participants"][0]["signed_in"] is False
    ctrl.browser.close()


def test_a_participant_keeps_one_chat() -> None:
    class Tab:
        url = "about:blank"

    class Site:
        url = "https://chatgpt.com/"
        calls: list[str] = []

        def start_new_chat(self, page) -> None:
            self.calls.append("new")

        def reopen_chat(self, page, url: str) -> bool:
            self.calls.append(url)
            return True

    llm = BrowserLLM(BrowserSettings(profile_dir=tempfile.mkdtemp()))
    for url, expected in (("https://chatgpt.com/c/abc", "https://chatgpt.com/c/abc"), (Site.url, "new")):
        Site.calls.clear()
        llm._open_chat(Tab(), Site(), _TabState(initialized=True, url=url))
        assert Site.calls == [expected]
    llm.close()


def test_query_mode_shows_each_reply_without_waiting_for_the_rest() -> None:
    first_shown = threading.Event()

    class Slow(FakeOllama):
        def generate(self, model, system, prompt, temperature=0.8) -> str:
            # Finishes only once the other two replies are already on screen.
            assert first_shown.wait(5), "the fast replies were held back"
            return "slow"

    class Web(FakeBrowser):
        def generate_batch(self, requests, on_result=None) -> dict:
            on_result("A", "fast")
            on_result("B", "fast too")
            return {}

    cfg = _web("A", "B", mode="query")
    cfg.participants.insert(0, Participant(name="Local", model="m", persona="local"))
    tr = Transcript()
    tr.add("User", "Topic")
    shown: list[str] = []

    def on_reply(participant, text) -> None:
        shown.append(participant.name)
        if len(shown) == 2:
            first_shown.set()

    Orchestrator(cfg, LLMRouter(Slow(), Web()), tr).round(on_reply=on_reply)  # type: ignore[arg-type]
    assert shown == ["A", "B", "Local"]
    assert [t.speaker for t in tr.turns] == ["User", "A", "B", "Local"]


def test_only_the_first_speaker_is_told_nobody_else_has_replied() -> None:
    class Recorder(FakeOllama):
        def generate(self, model, system, prompt, temperature=0.8) -> str:
            self.calls.append((model, prompt))
            return "ok"

    llm = Recorder()
    cfg = Config(participants=[Participant(name=n, model=n, persona="") for n in "AB"])
    transcript = Transcript()
    transcript.add("User", "Topic")
    Orchestrator(cfg, llm, transcript).round()

    assert ["first to reply" in prompt for _, prompt in llm.calls] == [True, False]


def test_a_slow_local_model_is_skipped_and_the_others_still_reply() -> None:
    class Ollama(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            model = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["model"]
            if model == "slow":
                time.sleep(1)
            body = json.dumps({"model": model, "message": {"role": "assistant", "content": "hi"}, "done": True})
            try:
                self.send_response(200)
                self.end_headers()
                self.wfile.write(body.encode())
            except OSError:  # the client has given up
                pass

        def log_message(self, *args) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Ollama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        cfg = Config(participants=[Participant(name=n, model=n, persona="") for n in ("slow", "fast")])
        transcript = Transcript()
        transcript.add("User", "Topic")
        llm = LLM(f"http://127.0.0.1:{server.server_port}", timeout=0.3)
        failed: list[str] = []
        Orchestrator(cfg, llm, transcript).round(on_error=lambda p, e: failed.append(f"{p.name}: {e}"))
    finally:
        server.shutdown()

    assert failed == ["slow: took longer than 0.3 seconds, so it was skipped."]
    assert [t.speaker for t in transcript.turns] == ["User", "fast"]


def test_conversation_order_is_shuffled_each_round_without_back_to_back_turns() -> None:
    cfg = Config(participants=[Participant(name=n, model=n, persona="") for n in "ABC"])
    transcript = Transcript()
    transcript.add("User", "Topic")
    orch = Orchestrator(cfg, FakeOllama(), transcript)
    orders = []
    for _ in range(30):
        orch.round()
        orders.append(tuple(t.speaker for t in transcript.turns[-3:]))

    assert all(sorted(o) == ["A", "B", "C"] for o in orders)
    assert len(set(orders)) > 1
    speakers = [t.speaker for t in transcript.turns]
    assert all(a != b for a, b in zip(speakers, speakers[1:]))

    cfg.conversation.random_order = False
    orch.round()
    assert [t.speaker for t in transcript.turns[-3:]] == ["A", "B", "C"]


def _finish_round(ctrl) -> None:
    for _ in range(500):
        if not ctrl.running:
            return
        time.sleep(0.01)
    raise AssertionError("the round never finished")


class StreamingOllama(FakeOllama):
    def generate(self, model, system, prompt, temperature=0.8, on_delta=None) -> str:
        on_delta("Hel")
        on_delta("Hello")
        return "Hello"


def _local_app(data_dir):
    cfg = Config(participants=[Participant(name=n, key=n, model="gemma3:12b", persona=f"You are {n}.") for n in "AB"])
    cfg.conversation.random_order = False
    app = create_app(cfg, data_dir=data_dir)
    ctrl = app.state.controller
    ctrl.ollama = StreamingOllama()
    ctrl.router.ollama = ctrl.ollama
    return ctrl, TestClient(app)


@pytest.mark.parametrize("mode", ["conversation", "query"])
def test_chats_and_settings_survive_a_restart(tmp_path, mode: str) -> None:
    ctrl, client = _local_app(tmp_path)
    client.post("/api/settings", json={"context_mode": mode, "auto_rounds": 2, "participants": {"B": False}})
    client.post("/api/round/start", json={"message": "Tea or coffee?"})
    _finish_round(ctrl)
    first = ctrl.snapshot()
    assert [t["speaker"] for t in first["turns"]] == ["User", "A", "A"]

    again, client = _local_app(tmp_path)  # as after quitting and reopening
    state = client.get("/api/state").json()
    assert state["turns"] == first["turns"]
    assert [c["title"] for c in state["chats"]] == ["Tea or coffee?"]
    assert state["conversation"]["context_mode"] == mode
    assert state["conversation"]["auto_rounds"] == 2
    assert [p["enabled"] for p in state["participants"]] == [True, False]
    # Settings never touched in the app still come from config.yaml.
    assert "temperature" not in again.store.settings()["conversation"]

    assert client.post("/api/reset").json()["turns"] == []
    client.post("/api/round/start", json={"message": "Cats or dogs?"})
    _finish_round(again)
    state = client.get("/api/state").json()
    assert [c["title"] for c in state["chats"]] == ["Cats or dogs?", "Tea or coffee?"]

    old = state["chats"][1]["id"]
    assert client.post(f"/api/chats/{old}/open").json()["turns"] == first["turns"]
    left = client.delete(f"/api/chats/{old}").json()
    assert left["turns"] == [] and [c["title"] for c in left["chats"]] == ["Cats or dogs?"]
    assert client.post(f"/api/chats/{old}/open").status_code == 404
    assert _local_app(tmp_path)[0].transcript.is_empty()


def test_damaged_or_foreign_files_are_ignored(tmp_path) -> None:
    (tmp_path / "chats").mkdir()
    (tmp_path / "chats" / ("a" * 32 + ".json")).write_text("{not json")
    (tmp_path / "settings.json").write_text("[]")
    (tmp_path / "secret.json").write_text('{"turns": []}')
    ctrl, client = _local_app(tmp_path)
    assert client.get("/api/state").json()["chats"] == []
    assert ctrl.store.load_chat("../secret") is None


def test_replies_are_streamed_to_the_page() -> None:
    ctrl, client = _local_app(None)
    events = ctrl.subscribe()
    client.post("/api/round/start", json={"message": "Hi"})
    _finish_round(ctrl)
    sent = []
    while not events.empty():
        kind, data = events.get().split("\n")[:2]
        sent.append((kind.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    first_partial = next(i for i, (kind, _) in enumerate(sent) if kind == "partial")
    first_reply = next(i for i, (kind, d) in enumerate(sent) if kind == "turn" and d["speaker"] == "A")
    assert first_partial < first_reply
    assert sent[first_partial][1] == {"speaker": "A", "content": "Hel"}
    assert ctrl.snapshot()["partials"] == {}


@pytest.mark.parametrize("delay", [0.0, 0.2])
def test_a_streamed_local_reply_grows_and_still_has_a_time_limit(delay: float) -> None:
    class Ollama(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            try:
                self.send_response(200)
                self.end_headers()
                for piece, done in (("", False), ("Hello", False), (" there", False), ("!", True)):
                    line = {"model": "m", "message": {"role": "assistant", "content": piece}, "done": done}
                    self.wfile.write((json.dumps(line) + "\n").encode())
                    self.wfile.flush()
                    time.sleep(delay)
            except OSError:  # the client has given up
                pass

        def log_message(self, *args) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Ollama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        llm = LLM(f"http://127.0.0.1:{server.server_port}", timeout=0.3)
        seen: list[str] = []
        if delay:  # each piece arrives in time, but the whole reply does not
            with pytest.raises(SlowReplyError):
                llm.generate("m", "s", "p", on_delta=seen.append)
            assert seen[0] == "Hello" and "Hello there!" not in seen
        else:
            assert llm.generate("m", "s", "p", on_delta=seen.append) == "Hello there!"
            assert seen == ["Hello", "Hello there", "Hello there!"]
    finally:
        server.shutdown()


if __name__ == "__main__":
    test_config_loads_browser_participants()
    test_hybrid_conversation_and_query_modes()
    test_desktop_api()
    test_disabled_participants_receive_no_requests()
    test_conversation_order_is_shuffled_each_round_without_back_to_back_turns()
    test_query_mode_tabs_receive_every_other_reply()
    test_chatgpt_reply_is_labelled_with_its_model()
    test_gemini_and_claude_labels_come_from_the_model_picker()
    test_sign_in_window_waits_until_every_site_is_signed_in()
    test_missing_local_models_are_swapped_for_installed_ones()
    for mode in ("conversation", "query"):
        test_one_failure_does_not_stop_the_others(mode)
    test_only_the_first_speaker_is_told_nobody_else_has_replied()


    test_a_slow_local_model_is_skipped_and_the_others_still_reply()
    print("[desktop & browser tests OK]")


def test_first_run_screen_shows_until_closed(tmp_path) -> None:
    app = create_app(_web("A", mode="conversation"), data_dir=tmp_path)
    app.state.controller.browser = FakeBrowser()
    client = TestClient(app)
    assert client.get("/api/state").json()["welcome"] is True
    assert client.post("/api/welcome/done").json()["welcome"] is False
    again = create_app(_web("A", mode="conversation"), data_dir=tmp_path)
    assert again.state.controller.snapshot()["welcome"] is False


@pytest.mark.parametrize("works", [True, False])
def test_connecting_an_account_seats_that_participant(tmp_path, works: bool) -> None:
    cfg = _web("A", mode="conversation")
    person = cfg.participants[0]
    person.enabled = False
    ctrl = create_app(cfg, data_dir=tmp_path).state.controller

    class Site(FakeBrowser):
        signed_in: set[str] = set()

        def open_login_window(self, provider: str) -> None:
            if works:
                self.signed_in = {provider}

    ctrl.browser = Site()
    ctrl.open_login(person.provider or person.model, join=True)
    for _ in range(500):
        if not ctrl.login_active:
            break
        time.sleep(0.01)
    assert not ctrl.login_active and person.enabled is works
    assert ctrl.snapshot()["welcome"] is not works
