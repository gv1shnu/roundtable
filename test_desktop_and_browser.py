"""Verify hybrid Ollama/browser routing, delta prompting, and desktop API endpoints."""
from __future__ import annotations

import tempfile

import pytest
from fastapi.testclient import TestClient

from multivoice.browser.adapters.chatgpt import ChatGPTAdapter
from multivoice.browser.adapters.claude import ClaudeAdapter
from multivoice.browser.adapters.gemini import GeminiAdapter
from multivoice.browser.session import wait_for_sign_in
from multivoice.browser.client import BrowserLLM, _TabState
from multivoice.config import BrowserSettings, Config, ConversationSettings, Participant, load_config
from multivoice.desktop.server import SettingsUpdate, create_app
from multivoice.llm import LLMRouter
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

    def generate_batch(self, requests) -> dict[str, str]:
        self.batch_calls.append([p.name for p, *_ in requests])
        return {p.name: f"BATCH[{p.name}]" for p, *_ in requests}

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
        conversation=ConversationSettings(context_mode="conversation"),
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
        conversation=ConversationSettings(context_mode=mode),
    )


def test_query_mode_tabs_receive_every_other_reply() -> None:
    class Recorder(FakeBrowser):
        def generate_batch(self, requests) -> dict[str, str]:
            self.sent = {p.name: delta for p, _, _, delta in requests}
            return {p.name: f"reply-{p.name}" for p, *_ in requests}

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

        def generate_batch(self, requests) -> dict:
            return {p.name: RuntimeError("signed out") if p.name == "B" else "ok" for p, *_ in requests}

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


@pytest.mark.parametrize(
    "statuses, opens_window, stays_hidden",
    [
        (["ready"], False, True),
        (["signed_out"], True, True),
        (["challenge", "ready"], False, False),
        (["challenge", "challenge"], True, False),
    ],
)
def test_switching_on_a_web_participant(statuses, opens_window, stays_hidden) -> None:
    ctrl = create_app(_web("A", mode="conversation")).state.controller
    opened: list[str] = []

    class Site(FakeBrowser):
        def sign_in_status(self, provider: str) -> str:
            return statuses.pop(0)

        def open_login_window(self, provider: str) -> None:
            opened.append(provider)

    ctrl.browser = Site()
    ctrl._verify_or_login("A", "claude")
    assert bool(opened) == opens_window
    assert ctrl.cfg.browser.headless == stays_hidden
    assert not statuses


@pytest.mark.parametrize("guest, opens_window", [(False, True), (True, False)])
def test_guest_chat_skips_the_sign_in_window_only_when_allowed(guest, opens_window) -> None:
    ctrl = create_app(_web("A", mode="conversation")).state.controller
    ctrl.cfg.browser.guest = guest
    opened: list[str] = []

    class Site(FakeBrowser):
        def sign_in_status(self, provider: str) -> str:
            return "guest"

        def open_login_window(self, provider: str) -> None:
            opened.append(provider)

    ctrl.browser = Site()
    ctrl._verify_or_login("A", "claude")
    assert bool(opened) == opens_window


def test_claude_has_no_guest_chat() -> None:
    assert [a.allows_guest for a in (ChatGPTAdapter(), GeminiAdapter(), ClaudeAdapter())] == [True, True, False]


def test_local_participants_are_named_after_their_model() -> None:
    cfg = Config(participants=[
        Participant(name=n, model=m, persona=f"You are {n}, careful.")
        for n, m in (("Gemmini", "gemma4:12b"), ("Claudia", "qwen3.5:9b"),
                     ("Chatsby", "hf.co/unsloth/Qwen3.5-4B-GGUF:Q4_K_M"), ("D", "phi4-mini:3.8b"))
    ])
    name_after_models(cfg)
    assert [p.name for p in cfg.participants] == ["Gemma", "Qwen", "Qwen 2", "Phi"]
    assert cfg.participants[2].persona == "You are Qwen 2, careful."
    name_after_models(cfg)  # naming again changes nothing
    assert cfg.participants[2].persona == "You are Qwen 2, careful."

    ctrl = create_app(cfg).state.controller
    ctrl.ollama.available_models = lambda: ["llama3.1:8b"]
    state = ctrl.update_settings(SettingsUpdate(models={"Gemma": "llama3.1:8b"}))
    assert state["participants"][0]["name"] == "Llama"
    assert cfg.participants[0].persona == "You are Llama, careful."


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


if __name__ == "__main__":
    test_config_loads_browser_participants()
    test_hybrid_conversation_and_query_modes()
    test_desktop_api()
    test_disabled_participants_receive_no_requests()
    test_query_mode_tabs_receive_every_other_reply()
    test_chatgpt_reply_is_labelled_with_its_model()
    test_gemini_and_claude_labels_come_from_the_model_picker()
    test_sign_in_window_waits_until_every_site_is_signed_in()
    test_missing_local_models_are_swapped_for_installed_ones()
    for mode in ("conversation", "query"):
        test_one_failure_does_not_stop_the_others(mode)
    print("[desktop & browser tests OK]")
