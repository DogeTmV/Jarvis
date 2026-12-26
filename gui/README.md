# Jarvis Setup & Control (desktop UI)

A small Tauri 2 desktop app that wraps the cross-platform `setup_wizard.py` engine and the Jarvis launcher.

- **Setup Wizard tab** — live health check, configuration form (LLM endpoint, language, weather, optional Discord), setup options (system packages, virtualenv, models, Hyprland keybind), streaming setup log, and final verification.
- **Control tab** — status metrics, launch the voice daemon, interrupt speech, and watch the runtime log.
- Works on **Linux, macOS and Windows**. It invokes `setup_wizard.py` in non-interactive mode (`--yes`) so no terminal is required.

## Run

From the repository root:

```bash
cargo run --manifest-path gui/src-tauri/Cargo.toml --release
```

The app discovers the repository by looking for `setup_wizard.py` in the current directory, its parents, the executable's parents, or `~/jarvis`. You can override it with `JARVIS_DIR=/path/to/jarvis`.

## Build

Requirements: Rust (stable), and the [Tauri 2 prerequisites](https://v2.tauri.app/start/prerequisites/) for your OS. The frontend is plain HTML/CSS/JS in `ui/` — no Node build step is needed.

```bash
cargo build --manifest-path gui/src-tauri/Cargo.toml --release
# binary: gui/src-tauri/target/release/jarvis-setup(.exe)
```

Bundled installers can be produced with the Tauri CLI (`cargo install tauri-cli --locked`, then `cargo tauri build` from `gui/`).

## How it works

| Command | What it does |
| --- | --- |
| `wizard_check` | Runs `setup_wizard.py --check --json` and returns structured status |
| `run_wizard(options)` | Runs `setup_wizard.py --yes …` with the chosen options, streams output as `setup-log` events, emits `setup-done` |
| `start_jarvis` | Starts `run.py` with the project virtualenv and streams output as `jarvis-log` |
| `interrupt_jarvis` | Sends `SIGUSR1` via `pkill` (Linux/macOS) |

No setup logic is duplicated in Rust: all configuration, downloads and checks live in `setup_wizard.py`, so the CLI and the GUI always behave the same.

`target/` and the generated `gen/` schemas are gitignored.
