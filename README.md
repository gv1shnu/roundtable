# Roundtable

![Python](https://img.shields.io/badge/python-3.12-3776AB)
![Ollama](https://img.shields.io/badge/ollama-local%20LLMs-000000)
![Speech to text](https://img.shields.io/badge/speech%20to%20text-faster--whisper-8250DF)
![Text to speech](https://img.shields.io/badge/text%20to%20speech-Kokoro-D6336C)
![Config](https://img.shields.io/badge/config-YAML-CB171E)

A local roundtable where several open-weight LLMs discuss a topic and take turns
responding, with optional speech input and human-like spoken replies. Runs
entirely offline through [Ollama](https://ollama.com) — no cloud APIs, no keys,
no per-token cost.

Each participant is a different model with its own persona and voice, so the
conversation has genuinely different reasoning styles rather than one model
talking to itself.

**[How it works, in 10 slides](https://gv1shnu.github.io/roundtable/)**

> The local models are open-weight stand-ins. The hosted Gemini, ChatGPT and Claude
> can also join through your own web sign-in (off by default). This automates their
> websites, which their terms may not allow, and your account could be limited or banned.
> ChatGPT and Gemini work without signing in. Use **Sign in** on a participant's card to
> use your account, which also keeps the discussion in your own chat history. Claude
> needs an account.
>
> The desktop app offers this once, on a first-run screen where you can sign in or sign up on
> each site's own page. You can reopen it with **Connect accounts**.

## Features

- Multiple local models in one conversation, round-robin turns
- Type your prompts; interject at any point
- Desktop app with replies that appear as they are written, and saved chats and settings
- Optional voice input (Whisper) and voice output (Kokoro, GPU-accelerated)
- Two context modes: real-time debate, or independent answers revealed each round
- Personas, voices, models, and pacing all set in one YAML file

## Install

Download the setup zip for your computer from the [latest release](https://github.com/gv1shnu/roundtable/releases/latest) and unzip it where you want to keep the app.

| | Mac | Windows |
|---|---|---|
| Needs | Apple silicon (M1 or newer), macOS 14+ | 64-bit Windows 10 or 11 |
| 1. Install | Double-click **Install Roundtable (macOS).command** | Double-click **Install Roundtable (Windows).bat** |
| 2. Open | Double-click **Start Roundtable (macOS).command** | Double-click **Start Roundtable (Windows).bat** |

The installer downloads everything the app needs: Python, the libraries, [Ollama](https://ollama.com) (unless you already have it), a browser for web sign-in and the AI models. It also fetches the voices and the speech recognition, so the app works offline afterwards. It picks models that suit your computer:

| Memory (Mac) or NVIDIA graphics memory (Windows) | Models | Download |
|---|---|---|
| Mac 36 GB, Windows 16 GB | `gemma4:12b`, `llama3.1:8b`, `qwen3.5:9b` | about 20 GB |
| Mac 16 GB, Windows 8 GB | `gemma3:4b`, `llama3.1:8b`, `qwen2.5:7b` | about 13 GB |
| Anything less | `gemma3:4b`, `llama3.2:3b`, `qwen2.5:3b` | about 8 GB |

The libraries and voices add a few more GB.

If a download stops, run the installer again and it carries on from there.

**The first time, your computer will warn you**, because the installers aren't signed. On a Mac, open System Settings > Privacy & Security and click **Open Anyway**. On Windows, click **More info**, then **Run anyway**.


**To remove it**, delete the folder. The AI models are kept by Ollama: `ollama list` shows them and `ollama rm <name>` deletes one.

## Run from source

You need:

- [Ollama](https://ollama.com/download) (Windows or macOS)
- Python 3.12 (the ML/audio stack does not yet ship wheels for 3.13+)
- A GPU helps but isn't required. Reference setup: RTX 3080 Ti Laptop, 16 GB VRAM.

### 1. Models

```bash
ollama pull gemma4:12b
ollama pull llama3.1:8b
ollama pull qwen3.5:9b         # or any Qwen you already have
```

Use smaller tags (`gemma3:4b`, `llama3.2:3b`, `qwen2.5:7b`) if you're short on
VRAM. Because turns are sequential, only one model is loaded at a time, so you
only need enough VRAM for the largest single model.

### 2. Python environment

```bash
py -3.12 -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS:
source .venv/bin/activate

# GPU (NVIDIA) build of torch — needed by Kokoro:
pip install torch --index-url https://download.pytorch.org/whl/cu126
# macOS: skip the line above and let the default torch install (Metal/CPU).

pip install -r requirements.txt
```

Text-only mode needs just `ollama` and `PyYAML`; the rest is for voice.

### 3. Run

```bash
python run.py          # launch the Desktop App
python run.py --cli    # run in terminal mode instead
python run.py --login  # open a browser window to sign in to Gemini / ChatGPT / Claude
```

Type a topic to start. In the Desktop App, you can toggle local Ollama and
browser-automated frontier participants and sign in to browser providers in the
panel on the right, and switch between `conversation` and `query` modes at the top.

Replies appear as they are written. The app keeps your chats, listed on the left,
and the settings you change in it, in `~/.roundtable/desktop`. A setting you have
changed there wins over `config.yaml`; delete `settings.json` in that folder to go
back to the file.

## Configuration

Everything lives in [`config.yaml`](config.yaml).

### Participants

Local participants are shown by their model's family name (Gemma, Llama, Qwen),
whatever `name` says.

```yaml
participants:
  - name: "Gemmini"
    model: "gemma4:12b"
    voice: "am_michael"
    persona: >
      Analytical and structured...
```

### Context mode

```yaml
conversation:
  context_mode: "conversation"   # or "query"
```

- `conversation` — within a round, each model sees the earlier models' replies
  and reacts to them. A live debate. Who speaks when is shuffled each round; set
  `random_order: false` to keep the order listed in `participants`.
- `query` — every model answers the same frozen state independently; each reply
  shows as soon as it is ready, but the others only see it from the next round.

A local model that takes more than two minutes to reply is skipped for that turn.
Change the limit with `local_timeout_seconds` under `conversation` (0 turns it off).

### Voice

```yaml
voice:
  tts_enabled: true     # models speak their replies (Kokoro)
  stt_enabled: false    # set true to speak your input with /voice (Whisper)
  whisper_model: "base"
```

List the available voices with:

```bash
python run.py --list-voices
```

## Performance

Models run one at a time and Ollama swaps them between turns, so a turn's speed
is roughly that model's own generation speed plus a short reload.

**`gemma4:12b` is the largest of the default models** and can be the slowest
turn. If you want a snappier roundtable, point that participant at a smaller
model (e.g. `gemma3:4b`) in `config.yaml`.

## Cross-platform

The same code runs on Windows (NVIDIA) and macOS (Apple Silicon). Only the venv
activate command and the torch install line differ; on macOS the default torch
build uses Metal/CPU.

## Layout

```
run.py              CLI entry point
config.yaml         participants, personas, voices, settings
voice_preview.py    generate sample WAVs for a spread of voices
test_modes.py       checks the two context modes behave correctly
docs/               slides, served by GitHub Pages
multivoice/
  config.py         config loader
  llm.py            Ollama client
  transcript.py     shared conversation history
  orchestrator.py   turn-taking and prompting
  stt.py            Whisper voice input
  tts.py            Kokoro voice output
```

## License

MIT — see [LICENSE](LICENSE).
