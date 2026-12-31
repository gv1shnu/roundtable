"""Verify hybrid Ollama/browser routing, delta prompting, and desktop API endpoints."""
from __future__ import annotations

from fastapi.testclient import TestClient

from multivoice.config import Config, ConversationSettings, Participant, load_config
from multivoice.desktop.server import create_app
from multivoice.llm import LLMRouter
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
        json={"context_mode": "query", "participants": {"Sol": False}},
    ).json()
    assert updated["conversation"]["context_mode"] == "query"
    sol = next(p for p in updated["participants"] if p["name"] == "Sol")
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


if __name__ == "__main__":
    test_config_loads_browser_participants()
    test_hybrid_conversation_and_query_modes()
    test_desktop_api()
    test_disabled_participants_receive_no_requests()
    print("[desktop & browser tests OK]")
