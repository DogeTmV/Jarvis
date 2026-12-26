#!/usr/bin/env python3
"""Cross-platform launcher for Jarvis.

Starts the Dynamic Island overlay on Linux (when available) and the voice daemon
using the project's virtual environment. Works on Linux, macOS and Windows.

Usage:
    python3 run.py              # start everything supported on this OS
    python3 run.py --no-island  # skip the Wayland overlay
"""

from __future__ import annotations

import argparse
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
IS_WINDOWS = os.name == "nt"
IS_LINUX = sys.platform.startswith("linux")


def venv_python() -> Path:
    candidates = [ROOT / ".venv" / "bin" / "python", ROOT / ".venv" / "Scripts" / "python.exe"]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return Path(sys.executable)


def system_python() -> str:
    if IS_LINUX:
        for candidate in ("/usr/bin/python3", shutil.which("python3")):
            if candidate and Path(candidate).is_file():
                return str(candidate)
    return sys.executable


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Start Jarvis.")
    parser.add_argument("--no-island", action="store_true", help="do not start the Wayland Dynamic Island overlay")
    args = parser.parse_args(argv)

    voice_script = ROOT / "jarvis_voice.py"
    if not voice_script.is_file():
        print(f"jarvis_voice.py not found in {ROOT}", file=sys.stderr)
        return 1

    py = venv_python()
    if not py.is_file():
        print("No Python virtual environment found. Run: python3 setup_wizard.py", file=sys.stderr)
        return 1
    if (ROOT / ".venv").exists() and py == Path(sys.executable) and not IS_WINDOWS:
        print("Hint: .venv/bin/python is missing; recreate it with: python3 setup_wizard.py --recreate-venv", file=sys.stderr)

    sock_path = os.environ.get("JARVIS_SOCK", "/tmp/jarvis_island.sock")
    island_proc: subprocess.Popen | None = None
    island_script = ROOT / "island.py"
    if IS_LINUX and not args.no_island and island_script.is_file():
        try:
            island_proc = subprocess.Popen([system_python(), str(island_script)], cwd=str(ROOT))
            deadline = time.monotonic() + 3.5
            while time.monotonic() < deadline:
                if island_proc.poll() is not None:
                    print("[run] Dynamic Island overlay unavailable; continuing without it.", flush=True)
                    island_proc = None
                    break
                if Path(sock_path).exists():
                    break
                time.sleep(0.1)
        except OSError as exc:
            print(f"[run] Could not start Dynamic Island overlay ({exc}); continuing without it.", flush=True)
            island_proc = None

    voice_env = os.environ.copy()
    voice_env.setdefault("PYTHONUNBUFFERED", "1")
    voice_proc = subprocess.Popen([str(py), str(voice_script)], cwd=str(ROOT), env=voice_env)

    stopping = False

    def stop_all(signum=None, _frame=None) -> None:
        nonlocal stopping
        if stopping:
            return
        stopping = True
        for proc in (voice_proc, island_proc):
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                except OSError:
                    pass
        deadline = time.monotonic() + 3.0
        for proc in (voice_proc, island_proc):
            if proc is None:
                continue
            remaining = max(0.0, deadline - time.monotonic())
            try:
                proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                except OSError:
                    pass

    for sig_name in ("SIGINT", "SIGTERM", "SIGHUP"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, stop_all)
            except (OSError, ValueError):
                pass

    try:
        return voice_proc.wait()
    except KeyboardInterrupt:
        stop_all()
        return 130
    finally:
        stop_all()


if __name__ == "__main__":
    raise SystemExit(main())
