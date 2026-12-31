#!/usr/bin/env python3
"""multi-voice — local + browser multi-agent AI roundtable (desktop app + CLI).

Usage:
    python run.py                 # launch the Desktop App
    python run.py --cli           # run in terminal mode instead
    python run.py --login         # open a browser window to sign in to Gemini/ChatGPT/Claude
    python run.py --list-voices   # list available voices (for config.yaml)
    python run.py --config other.yaml
"""
from __future__ import annotations

import argparse
import sys

# Windows consoles default to cp1252 and mangle em-dashes/quotes from the models.
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stdin.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

from multivoice.config import load_config
from multivoice.llm import LLM, LLMRouter
from multivoice.local_models import name_after_models, use_downloaded_models
from multivoice.orchestrator import Orchestrator
from multivoice.server import ensure_running
from multivoice.transcript import Transcript
from multivoice.voices import use_installed


def build_speaker(cfg):
    """Return a say(speaker, text) callback, wiring TTS if enabled."""
    if not cfg.voice.tts_enabled:
        return None
    try:
        from multivoice.tts import TTS

        tts = TTS()

        def say(speaker: str, text: str) -> None:
            # Looked up each time: changing a participant's model renames it.
            tts.voice_map = {p.name: p.voice for p in cfg.participants}
            tts.say(speaker, text)

        return say
    except Exception as e:  # noqa: BLE001
        print(f"[warn] TTS unavailable ({e}). Continuing text-only.")
        return None


def build_listener(cfg):
    """Return an STT instance if voice input is enabled, else None."""
    if not cfg.voice.stt_enabled:
        return None
    try:
        from multivoice.stt import STT

        print("Loading Whisper model...")
        return STT(cfg.voice.whisper_model)
    except Exception as e:  # noqa: BLE001
        print(f"[warn] STT unavailable ({e}). Falling back to typed input.")
        return None


def get_user_input(prompt: str, listener) -> str:
    """Typed input, with /voice to switch to speaking (if STT is on)."""
    raw = input(prompt).strip()
    if raw == "/voice" and listener:
        text = listener.listen()
        print(f"   heard: {text!r}")
        return text
    if raw == "/voice" and not listener:
        print("   (voice input not enabled — set stt_enabled: true in config.yaml)")
        return ""
    return raw


def main() -> int:
    parser = argparse.ArgumentParser(description="Roundtable multi-agent AI desktop app & CLI")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--cli", action="store_true", help="Run in terminal mode instead of desktop UI")
    parser.add_argument("--port", type=int, default=None, help="Port for desktop UI server")
    parser.add_argument(
        "--login",
        nargs="?",
        const="all",
        default=None,
        metavar="PROVIDER",
        help="Open a visible browser window to sign in (gemini, chatgpt, claude, or all)",
    )
    parser.add_argument("--list-voices", action="store_true")
    args = parser.parse_args()

    if args.list_voices:
        from multivoice.tts import TTS

        print("Kokoro voices (set one per participant in config.yaml):")
        for name, desc in TTS.list_voices().items():
            print(f"  • {name:<14} {desc}")
        return 0

    use_installed()
    cfg = load_config(args.config)

    if args.login is not None:
        from multivoice.browser import BrowserLLM

        provider = None if args.login == "all" else args.login
        print("Web participants are automated on your own account. The providers' terms may")
        print("not allow this, and your account could be limited or banned.")
        print("Opening browser window for sign-in. It closes once you are signed in...")
        browser = BrowserLLM(cfg.browser)
        try:
            browser.open_login_window(provider)
        finally:
            browser.close()
        return 0

    uses_ollama = any(p.enabled and p.backend == "ollama" for p in cfg.participants)
    if uses_ollama:
        ensure_running(cfg.ollama_host)
        for note in use_downloaded_models(cfg, LLM(cfg.ollama_host).available_models()):
            print(f"[info] {note}")
    name_after_models(cfg)

    say = build_speaker(cfg)

    if not args.cli:
        from multivoice.desktop import launch_desktop

        return launch_desktop(cfg, say=say, port=args.port)

    ollama_llm = LLM(cfg.ollama_host, cfg.conversation.local_timeout_seconds)
    if uses_ollama:
        available = set(ollama_llm.available_models())
        if not available:
            print("[warn] Couldn't reach Ollama. Is it running?  (try: ollama serve)")
        else:
            missing = [
                p.model
                for p in cfg.participants
                if p.enabled and p.backend == "ollama" and p.model not in available
            ]
            if missing:
                print("[warn] These models aren't pulled yet:")
                for m in missing:
                    print(f"     ollama pull {m}")
                print()

    uses_browser = any(p.enabled and p.backend == "browser" for p in cfg.participants)
    browser_llm = None
    if uses_browser:
        from multivoice.browser import BrowserLLM

        browser_llm = BrowserLLM(cfg.browser)

    router = LLMRouter(ollama_llm, browser_llm)
    listener = build_listener(cfg)
    transcript = Transcript()
    orch = Orchestrator(cfg, router, transcript)

    names = ", ".join(p.name for p in orch.active_participants())
    print("\n" + "=" * 60)
    print(f"  roundtable  —  participants: {names}")
    print("  Type a topic to begin. During your turn:")
    print("    /voice  speak instead of type      /quit  exit")
    print("=" * 60 + "\n")

    def on_reply(participant, text):
        nonlocal say
        label = router.reply_info(participant)[0] or participant.name
        print(f"\n{label}: {text}")
        if say:
            try:
                say(participant.name, text)
            except Exception as e:  # noqa: BLE001  (e.g. no speakers connected)
                print(f"[warn] Can't play sound ({e}). Continuing text-only.")
                say = None

    seed = get_user_input("You (opening topic): ", listener)
    if seed.lower() in {"/quit", "quit", "exit", ""}:
        print("Nothing to discuss.")
        router.close()
        return 0
    transcript.add("User", seed)

    try:
        while True:
            for _ in range(cfg.conversation.auto_rounds):
                orch.round(
                    on_reply=on_reply,
                    on_error=lambda p, e: print(f"\n[warn] {p.name}: {e}"),
                )

            user = get_user_input(
                "\nYou (interject / Enter to continue / /quit): ", listener
            )
            if user.lower() in {"/quit", "quit", "exit"}:
                break
            if user:
                transcript.add("User", user)
    except KeyboardInterrupt:
        print()
    finally:
        router.close()

    print("\nConversation ended.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
