# Jarvis — Low-Latency Bilingual Voice Assistant (Arch Linux)

A fast, locally voiced AI assistant built for Arch Linux with sticky bilingual English/Polish support, local Piper TTS, instant SIGUSR1 barge-in interruption, and live web/system tool calling.

## Features

- Local Wake Word & STT: Powered by sherpa-onnx for low-latency speech detection and transcription.
- Tool Calling: Connects to any local OpenAI-compatible LLM endpoint for system status, weather, notifications, app launching, Discord controls, and live web search.
- Sticky Bilingual Mode (EN / PL): Defaults to English, switches to Polish on Polish triggers, and stays in Polish until an English command is detected.
- Local Piper TTS: Streams raw 22,050 Hz PCM directly into mpv using en_US-ryan-medium (English) and pl_PL-gosia-medium (Polish), with automatic fallback to espeak-ng if Piper or a model is missing.
- Instant Interruption (Barge-In): Sending SIGUSR1 immediately clears the TTS queue, kills active piper/mpv processes, and re-arms the listener.
- Live Web & Info Access: Built-in web_search (DuckDuckGo + Google News cross-check), fetch_page, get_weather, news_headlines, and lookup_fact via public_info.py.

## Requirements

- Arch Linux (or compatible Linux distro)
- Python 3.11+
- mpv (audio playback)
- espeak-ng (optional fallback TTS)
- curl
- Local OpenAI-compatible LLM server

## One-Command Quickstart

git clone [https://github.com/DogeTmV/Jarvis.git](https://github.com/DogeTmV/Jarvis.git) ~/jarvis && cd ~/jarvis && chmod +x install.sh && ./install.sh

install.sh will:
1. Install required system packages (python, python-pip, mpv, espeak-ng, curl) on Arch via pacman.
2. Create .venv/ and install Python dependencies from requirements.txt.
3. Download the Piper voice models into models/piper/ via scripts/fetch-voices.sh.
4. Copy .env.example to .env if not already present.
5. Run a quick syntax check.

To automatically add the SUPER + End interrupt keybind to ~/.config/hypr/user.lua (Hyprland Lua config), run:

./install.sh --with-hyprland

Start Jarvis:

./run.sh

## Configuration

Copy and edit .env to match your environment (ignored by Git):

JARVIS_LLM_URL=[http://127.0.0.1:8080/v1](http://127.0.0.1:8080/v1)
JARVIS_WEATHER_CITY=
JARVIS_WEATHER_UNIT=metric

- API keys (COLI_API_KEY / LLM_API_KEY) are read from environment variables.
- Discord credentials are stored locally in discord_token.json inside your config directory with 0600 permissions.

## Interrupting Speech (Barge-In)

Send SIGUSR1 to cut off Jarvis mid-sentence:

pkill -USR1 -f '[j]arvis_voice.py'

Keybind examples:
- Hyprland (Lua config, ~/.config/hypr/user.lua): hl.unbind("SUPER + End") and hl.bind("SUPER + End", hl.dsp.exec_cmd("pkill -USR1 -f '[j]arvis_voice.py'"))
- Hyprland (hyprland.conf): bind = SUPER, End, exec, pkill -USR1 -f '[j]arvis_voice.py'
- Sway / i3: bindsym $mod+End exec pkill -USR1 -f '[j]arvis_voice.py'

## Known Limitations

- Voice barge-in: Acoustic barge-in without headphones/AEC can self-trigger on speaker bleed; use SIGUSR1 for reliable instant interruption.
- Web search redirects: Some search results return relative redirect tokens (/go/v1/...) that fetch_page rejects by design.

## License

MIT — see LICENSE.
