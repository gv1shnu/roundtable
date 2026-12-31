Several local AI models discuss a topic in a desktop app, and read their replies aloud.

**New since 0.1.0**
- A desktop app, with a card for each participant.
- Gemini, ChatGPT and Claude can join through their websites. They are off by default. Gemini and ChatGPT can be tried without signing in, and Claude needs an account. This automates their websites, which their terms may not allow, so your account could be limited or banned.
- Conversation mode shuffles the speaking order each round. You can turn this off.
- A local model that takes more than two minutes is skipped.
- The default local models are now Gemma 4, Llama 3.1 and Qwen 3.5. Computers with less memory get smaller ones.
- Local participants are named after their model family, and installed Ollama models are used when a configured one is missing.

| System | Download | Needs |
|---|---|---|
| Mac | `Roundtable-0.1.1-macOS-setup.zip` | Apple silicon, macOS 14+ |
| Windows | `Roundtable-0.1.1-Windows-setup.zip` | 64-bit Windows 10 or 11 |

**These are small setup downloads.** Unzip, double-click **Install Roundtable**, and it fetches Python, the libraries, Ollama, a browser for web sign-in, the AI models, the voices and the speech recognition. The models are about 8 to 20 GB, picked to suit your computer. Then double-click **Start Roundtable** and type a topic.

**What was tested**
- Both installers, from start to finish, on Apple silicon macOS and on Windows, with the smallest set of models and no graphics card.
- A full round of conversation, and every participant's voice, checked by the app's own speech recognition. The desktop app starts and answers.
- Not tested by the release checks: signing in to Gemini, ChatGPT or Claude, playing sound through real speakers, recording from a microphone, the medium and large models, and NVIDIA graphics cards.

The installers are not signed, so macOS and Windows show a warning the first time. The README explains how to get past it.
