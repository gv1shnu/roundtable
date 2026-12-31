"""Last part of the Roundtable installer: Ollama, the AI models and the voices."""
from __future__ import annotations

import os
import re
import subprocess
import sys

import common
from common import ROOT, RUNTIME, SetupError

sys.path.insert(0, str(ROOT))
from multivoice import server, voices  # noqa: E402
from multivoice.config import load_config  # noqa: E402

CONFIG = ROOT / "config.yaml"
CONFIGURED = RUNTIME / ".models-chosen"

# The models in config.yaml, and what replaces them on computers with less memory.
TIERS = [
    {"name": "large", "min_ram": 36, "min_vram": 16, "size_gb": 36, "swap": {}},
    {"name": "medium", "min_ram": 16, "min_vram": 8, "size_gb": 13,
     "swap": {"gemma3:12b": "gemma3:4b", "qwen3.6:latest": "qwen2.5:7b"}},
    {"name": "small", "min_ram": 0, "min_vram": 0, "size_gb": 8,
     "swap": {"gemma3:12b": "gemma3:4b", "llama3.1:8b": "llama3.2:3b", "qwen3.6:latest": "qwen2.5:3b"}},
]


def configure():
    """On the first run, pick models that suit this computer. Later runs keep your edits."""
    if not CONFIGURED.exists():
        tier = common.pick_tier(TIERS)
        text = CONFIG.read_text(encoding="utf-8")
        for old, new in tier["swap"].items():
            text = re.sub(rf'(model:\s*")({re.escape(old)})"', rf'\g<1>{new}"', text)
        CONFIG.write_text(text, encoding="utf-8")
        CONFIGURED.touch()
    else:
        print("- Keeping the models chosen in config.yaml")
    return load_config(CONFIG)


def install_browser() -> None:
    """Fetch the browser used for web sign-in, for computers without Google Chrome."""
    print("- Downloading the browser used for web sign-in...", flush=True)
    env = dict(os.environ, PLAYWRIGHT_BROWSERS_PATH=str(server.BROWSERS))
    if subprocess.run([sys.executable, "-m", "playwright", "install", "chromium"], env=env).returncode:
        raise SetupError("could not download the browser used for web sign-in")


def main() -> int:
    try:
        common.install_ollama(server)
        cfg = configure()
        if not server.ensure_running(cfg.ollama_host):
            raise SetupError(f"Ollama did not start at {cfg.ollama_host}. See runtime/ollama-server.log.")
        common.pull_models(cfg.ollama_host.rstrip("/"), 
                           [p.model for p in cfg.participants if p.backend == "ollama"])
        install_browser()
        print("- Downloading the voices and speech recognition...", flush=True)
        voices.fetch(cfg)
    except (SetupError, OSError) as e:
        print(f"\nSetup stopped: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
