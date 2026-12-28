"""Use an installed Roundtable the way a person would. Run by the Installers workflow."""
import os
import subprocess
import sys
from pathlib import Path

root = Path(sys.argv[1])
sys.path.insert(0, str(root))
os.chdir(root)

from multivoice.config import load_config  # noqa: E402
from multivoice.voices import READY, use_installed  # noqa: E402

cfg = load_config("config.yaml")
print("Models:", [p.model for p in cfg.participants])
assert READY.exists()
use_installed()  # from here on nothing may be downloaded
assert os.environ["HF_HUB_OFFLINE"] == "1"

# A voice speaks, and the speech recognition understands it.
import numpy as np  # noqa: E402

from multivoice.stt import STT  # noqa: E402
from multivoice.tts import SAMPLE_RATE, TTS  # noqa: E402

text = "The library opens at nine in the morning."
for voice in [p.voice for p in cfg.participants]:
    wav = TTS().synthesize(text, voice)
    seconds = len(wav) / SAMPLE_RATE
    t = np.arange(int(seconds * 16000)) / 16000
    heard = STT(cfg.voice.whisper_model).transcribe(
        np.interp(t, np.arange(len(wav)) / SAMPLE_RATE, wav).astype("float32"))
    print(f"{voice}: {seconds:.1f} s, heard: {heard}")
    assert "library" in heard.lower()

# A whole round of conversation. Ollama is stopped at this point: the app has to start it.
r = subprocess.run([sys.executable, "run.py"], input="Is tea better than coffee?\n/quit\n",
                   capture_output=True, text=True, encoding="utf-8", timeout=2400)
print(r.stdout, r.stderr)
assert r.returncode == 0
for p in cfg.participants:
    said = r.stdout.split(f"\n{p.name}: ", 1)
    assert len(said) == 2 and len(said[1].strip()) > 10, f"{p.name} said nothing"
assert "aren't pulled" not in r.stdout and "TTS unavailable" not in r.stdout
print("ALL GOOD")
