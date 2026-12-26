# Jarvis — Low-Latency Bilingual Voice Assistant

A fast, locally voiced AI assistant with sticky bilingual English/Polish support, local Piper TTS, instant barge-in interruption, and live web/system tool calling. Built for Arch Linux + Hyprland, with a **cross-platform setup wizard** that runs on Linux, macOS and Windows.

## Features

- **Local wake word & STT** — sherpa-onnx keyword spotting, Silero VAD and Parakeet TDT 0.6B v3 (int8) speech recognition.
- **Tool calling** — connect any OpenAI-compatible LLM endpoint (Colibri, Ollama, LM Studio, OpenAI, …) for system status, weather, notifications, app launching, Discord controls and live web search.
- **Sticky bilingual mode (EN / PL)** — defaults to English, switches to Polish on Polish triggers, and stays in Polish until an English command is detected.
- **Local Piper TTS** — streams raw 22,050 Hz PCM into `mpv` using `en_US-ryan-medium` (English) and `pl_PL-gosia-medium` (Polish), with automatic fallback to `espeak-ng` if Piper or a model is missing.
- **Instant barge-in** — sending `SIGUSR1` clears the TTS queue, kills active Piper/mpv processes, and re-arms the listener.
- **Live web & info access** — `web_search`, `fetch_page`, `get_weather`, `news_headlines`, and `lookup_fact` via `public_info.py`.
- **Cross-platform setup wizard** — a zero-dependency Python wizard (CLI) plus an optional Tauri desktop UI under `gui/`.

## Platform support

| Component | Linux (Wayland / Hyprland) | Linux (X11) | macOS | Windows |
| --- | --- | --- | --- | --- |
| Setup wizard (CLI + GUI) | ✅ | ✅ | ✅ | ✅ |
| Virtualenv, dependencies, model downloads | ✅ | ✅ | ✅ | ✅ |
| Voice daemon (`jarvis_voice.py`) | ✅ | ✅ | ⚠️ experimental | ⚠️ experimental |
| Dynamic Island overlay (`island.py`) | ✅ | — (needs Wayland) | — | — |
| Hyprland `SUPER + End` barge-in keybind | ✅ (optional) | — | — | — |
| SIGUSR1 interruption | ✅ | ✅ | ✅ | — |

The setup wizard itself is fully cross-platform. The voice runtime is Linux-first: on macOS/Windows it imports and starts (without the Linux-only desktop overlay and SIGUSR1 support), but it is not the primary target.

## Quick start

### 1. Guided setup wizard (recommended)

**Linux / macOS**

```bash
git clone https://github.com/DogeTmV/Jarvis.git ~/jarvis
cd ~/jarvis
chmod +x setup.sh
./setup.sh
```

or directly:

```bash
python3 setup_wizard.py
```

**Windows (PowerShell)**

```powershell
git clone https://github.com/DogeTmV/Jarvis.git "$HOME\jarvis"
cd "$HOME\jarvis"
.\setup.ps1
```

or `setup.bat`, or `py -3 setup_wizard.py`.

The wizard:

1. Detects your OS, package manager, desktop session and required tools (`mpv`, `curl`, `espeak-ng`, …).
2. Offers to install missing system packages with `pacman`, `apt-get`, `dnf`, `zypper`, `apk` or Homebrew.
3. Creates `.venv/` and installs the pinned dependencies from `requirements.txt`.
4. Downloads and verifies the Piper voices, Silero VAD, wake-word and speech-recognition models (resumable downloads, skips files already present).
5. Configures `.env` (language, LLM endpoint/key/model, weather) and optional Discord credentials.
6. Optionally adds the Hyprland `SUPER + End` interrupt keybind.
7. Runs a final health check and prints exactly what to do next.

Nothing is changed until you confirm a step, and the wizard is safe to re-run. Existing configuration is preserved and used as the default for every prompt.

### 2. Desktop setup UI (optional)

A polished Tauri desktop app lives in [`gui/`](gui/README.md). It wraps the same wizard, streams live setup logs, shows health-check results and lets you launch/interrupt Jarvis.

```bash
cargo run --manifest-path gui/src-tauri/Cargo.toml --release
```

### 3. One-command install (unattended)

```bash
./install.sh
```

`install.sh` delegates to `setup_wizard.py --yes --install-system` and keeps the old `--with-hyprland` flag working.

## Wizard usage

```text
python3 setup_wizard.py                              guided setup
python3 setup_wizard.py --yes                        unattended setup using current config/flag defaults
python3 setup_wizard.py --check                      read-only health check (exit code 1 on failures)
python3 setup_wizard.py --check --json               machine-readable diagnostics
python3 setup_wizard.py --dry-run                    show what would happen, change nothing
python3 setup_wizard.py --with-hyprland              add the SUPER + End barge-in keybind
python3 setup_wizard.py --skip-venv --skip-models    configuration only
python3 setup_wizard.py --skip-system --skip-integrations
python3 setup_wizard.py --recreate-venv              rebuild .venv from scratch
python3 setup_wizard.py --force-models               re-download/re-extract all models
python3 setup_wizard.py --yes --llm-url http://127.0.0.1:11434/v1 --llm-model llama3
```

More options: `python3 setup_wizard.py --help`.

| Flag | Purpose |
| --- | --- |
| `-y`, `--yes` | Non-interactive mode; uses existing config and CLI values as defaults |
| `--check` / `--json` | Health check only / JSON output for scripts and the desktop UI |
| `--dry-run` | Print planned actions without modifying anything |
| `--skip-system` / `--install-system` | Skip system packages / install them without asking |
| `--skip-venv` / `--recreate-venv` | Skip virtualenv / delete and rebuild `.venv` |
| `--skip-models` / `--force-models` | Skip model downloads / force re-download |
| `--skip-config` / `--skip-integrations` | Do not touch `.env` or desktop integration |
| `--with-hyprland` / `--without-hyprland` | Add / skip the Hyprland barge-in keybind |
| `--llm-url`, `--llm-api-key`, `--llm-model` | LLM endpoint configuration |
| `--lang-mode {auto,en,pl}` | Language mode |
| `--weather-city`, `--weather-unit` | Weather defaults (`celsius` / `fahrenheit`, aliases `metric` / `imperial`) |
| `--discord-client-id`, `--discord-client-secret` | Optional Discord integration |

## Requirements

- Python 3.9+ to run the wizard; Python 3.11+ recommended for the runtime
- `mpv` (audio playback) and `curl`
- `espeak-ng` (optional fallback TTS)
- A local OpenAI-compatible LLM server (optional — Jarvis still transcribes and runs local commands without one)
- On Linux: a Wayland compositor such as Hyprland for the Dynamic Island overlay
- `cargo` + Tauri prerequisites only if you build the optional desktop UI

## Configuration

The wizard writes `~/jarvis/.env` (gitignored, `0600` permissions). You can also edit it by hand — see [`.env.example`](.env.example).

| Key | Default | Description |
| --- | --- | --- |
| `LANG_MODE` | `auto` | `auto` = sticky EN/PL, `en` or `pl` forces one language |
| `LLM_BASE_URL` | `http://127.0.0.1:8080/v1` | OpenAI-compatible endpoint; `COLI_BASE_URL` is accepted as a legacy alias |
| `LLM_API_KEY` | *(empty)* | API key; `COLI_API_KEY` is a legacy alias |
| `LLM_MODEL` | *(empty)* | Model ID; auto-detected from `/models` when empty (`COLI_MODEL_ID` alias) |
| `WEATHER_UNIT` | `celsius` | `celsius` or `fahrenheit` |
| `DEFAULT_WEATHER_CITY` | *(empty)* | Used when a weather question does not name a city |
| `TTS_VOICE_EN` / `TTS_VOICE_PL` | `en-US-GuyNeural` / `pl-PL-MarekNeural` | Cloud edge-tts voice names |
| `ASR_THREADS`, `KWS_THREADS`, `KWS_SCORE`, `KWS_THRESHOLD`, `VAD_THRESHOLD`, `VAD_MIN_SILENCE`, `LISTEN_TIMEOUT_SEC`, `CLIP_BACKEND` | tuned defaults | Audio, wake-word and clip-hotkey tuning |

**User config directory:** `~/.config/jarvis/` (override with `JARVIS_CONFIG_DIR`) holds `discord_token.json`, `channels.json` and an optional `env` file. Values in `~/.config/jarvis/env` take precedence over `.env`; the wizard keeps any legacy `COLI_*` keys there in sync with what you configure. Discord credentials are stored in `~/.config/jarvis/env` with `0600` permissions.

> **Heads-up:** older templates used `JARVIS_LLM_URL`, `JARVIS_WEATHER_CITY` and `JARVIS_WEATHER_UNIT`. Those names are **not read** by the runtime; use `LLM_BASE_URL`, `DEFAULT_WEATHER_CITY` and `WEATHER_UNIT`. The health check flags the old keys if it sees them.

## Running Jarvis

```bash
./run.sh                 # Linux / macOS (wraps run.py)
python3 run.py           # cross-platform launcher
python3 run.py --no-island
```

`run.py` starts the Dynamic Island overlay on Linux when the Wayland socket is available and always starts `jarvis_voice.py` with the project virtualenv. On Windows/macOS it skips the Linux-only overlay.

Send `SIGUSR1` to interrupt speech at any time:

```bash
pkill -USR1 -f '[j]arvis_voice.py'
```

Keybind examples:

- **Hyprland (Lua config, `~/.config/hypr/user.lua`)** — added by `--with-hyprland`:
  ```lua
  hl.unbind("SUPER + End")
  hl.bind("SUPER + End", hl.dsp.exec_cmd("pkill -USR1 -f '[j]arvis_voice.py'"))
  ```
- **Hyprland (`hyprland.conf`)**: `bind = SUPER, End, exec, pkill -USR1 -f '[j]arvis_voice.py'`
- **Sway / i3**: `bindsym $mod+End exec pkill -USR1 -f '[j]arvis_voice.py'`

## Voice models

The wizard downloads models into `models/` (gitignored):

| Model | Source | Approx. size |
| --- | --- | --- |
| Piper English voice `en_US-ryan-medium` | [rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices) | 63 MB |
| Piper Polish voice `pl_PL-gosia-medium` | [rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices) | 63 MB |
| Silero VAD | [k2-fsa/sherpa-onnx releases](https://github.com/k2-fsa/sherpa-onnx/releases) | < 1 MB |
| Wake-word model `sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01` | [k2-fsa/sherpa-onnx releases](https://github.com/k2-fsa/sherpa-onnx/releases) | ~17 MB archive |
| Speech recognition `sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8` | [k2-fsa/sherpa-onnx releases](https://github.com/k2-fsa/sherpa-onnx/releases) | ~700 MB |

Wake-word keyword lists live in `assets/keywords.txt` and `assets/keywords_raw.txt`; the wizard copies them into `models/`. Legacy helper: `scripts/fetch-voices.sh` downloads only the Piper voices.

## Troubleshooting

- **`pip install` fails on `openwakeword` / `tflite-runtime`** — `openwakeword` is only used by the legacy `jarvis.py` and its `tflite-runtime` dependency has no wheels for newer Python versions. The wizard automatically retries without it (installing `openwakeword` with `--no-deps`), and the main voice daemon does not need it.
- **`python3 -m venv` fails on Debian/Ubuntu** — install `python3-venv` (`sudo apt-get install python3-venv`), then re-run `./setup.sh`.
- **LLM check says "not reachable"** — start your OpenAI-compatible server (or update the URL with `python3 setup_wizard.py --check` to inspect, or reconfigure with `python3 setup_wizard.py`). Jarvis still transcribes and runs local commands without it.
- **No sound / no TTS** — ensure `mpv` is on `PATH`, then run `python3 setup_wizard.py --check`.
- **Dynamic Island does not appear** — it requires Linux + Wayland with `gtk4` and `gtk4-layer-shell`. Everything else works without it (`python3 run.py --no-island`).
- **Voice barge-in self-triggers on speakers** — acoustic barge-in without headphones/AEC can pick up the speaker output; use the `SIGUSR1` keybind or headphones.
- **Web search redirects** — some search results return relative redirect tokens (`/go/v1/...`) that `fetch_page` rejects by design.
- **Desktop UI cannot find the repo** — launch it from the repository root (`cargo run --manifest-path gui/src-tauri/Cargo.toml --release`) or set `JARVIS_DIR=/path/to/jarvis`.

## Project layout

```text
jarvis_voice.py        voice daemon (wake word, VAD, STT, LLM, TTS, tools)
run.py / run.sh        cross-platform launcher
setup_wizard.py        cross-platform setup wizard (CLI + JSON backend)
setup.sh / setup.ps1 / setup.bat / install.sh
assets/                bundled wake-word keyword files
scripts/               helper scripts (fetch-voices.sh)
gui/                   Tauri desktop Setup & Control UI (optional)
tests/                 unit/integration tests for the setup wizard
models/                downloaded models (gitignored)
```

## Development

```bash
python3 -m unittest discover -s tests -v      # wizard tests
python3 setup_wizard.py --check               # health check on this checkout
python3 -m py_compile setup_wizard.py run.py jarvis_voice.py
```

CI runs the wizard test-suite on Ubuntu, macOS and Windows.

## Known limitations

- Voice barge-in: acoustic barge-in without headphones/AEC can self-trigger on speaker bleed; use `SIGUSR1` for reliable instant interruption.
- Web search redirects: some search results return relative redirect tokens (`/go/v1/...`) that `fetch_page` rejects by design.
- The Dynamic Island overlay and notification capture rely on Linux desktop services (Wayland + `busctl`).
- The voice daemon on macOS/Windows is experimental; the setup wizard, environment and configuration are fully supported there.

## License

MIT — see [LICENSE](LICENSE). Third-party models and tools keep their own licenses (see the model sources above).
