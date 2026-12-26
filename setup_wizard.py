#!/usr/bin/env python3
"""Jarvis cross-platform setup wizard.

A zero-dependency (standard library only) installer and configurator for Jarvis.
It runs on Linux, macOS and Windows and can be used interactively, non-interactively
(for CI or the desktop UI) or as a read-only health check.

Examples:
    python3 setup_wizard.py                  # guided setup
    python3 setup_wizard.py --yes            # accept defaults, no prompts
    python3 setup_wizard.py --check          # verify an existing install
    python3 setup_wizard.py --check --json   # machine-readable diagnostics
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

WIZARD_VERSION = "1.1.0"
MIN_PYTHON = (3, 9)
RUNTIME_PYTHON = (3, 11)

ROOT = Path(__file__).resolve().parent
IS_WINDOWS = os.name == "nt"
IS_MAC = sys.platform == "darwin"
IS_LINUX = sys.platform.startswith("linux")
PLATFORM_NAME = platform.system() or sys.platform

KWS_DIR_NAME = "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"
ASR_DIR_NAME = "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"
HF_BASE = "https://huggingface.co/rhasspy/piper-voices/resolve/main"
GH_RELEASES = "https://github.com/k2-fsa/sherpa-onnx/releases/download"

PIPER_VOICES = {
    "en": ("en_US-ryan-medium", "en/en_US/ryan/medium/en_US-ryan-medium"),
    "pl": ("pl_PL-gosia-medium", "pl/pl_PL/gosia/medium/pl_PL-gosia-medium"),
}

DEFAULT_ENV = {
    "LANG_MODE": "auto",
    "TTS_VOICE_EN": "en-US-GuyNeural",
    "TTS_VOICE_PL": "pl-PL-MarekNeural",
    "LLM_BASE_URL": "http://127.0.0.1:8080/v1",
    "LLM_API_KEY": "",
    "LLM_MODEL": "",
    "WEATHER_UNIT": "celsius",
    "DEFAULT_WEATHER_CITY": "",
    "ASR_THREADS": "4",
    "KWS_THREADS": "1",
    "KWS_SCORE": "1.5",
    "KWS_THRESHOLD": "0.25",
    "VAD_THRESHOLD": "0.45",
    "VAD_MIN_SILENCE": "0.65",
    "LISTEN_TIMEOUT_SEC": "6.0",
    "CLIP_BACKEND": "auto",
}

ENV_SECTIONS = [
    ("Language & TTS", ["LANG_MODE", "TTS_VOICE_EN", "TTS_VOICE_PL"]),
    ("OpenAI-compatible LLM endpoint", ["LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"]),
    ("Weather", ["WEATHER_UNIT", "DEFAULT_WEATHER_CITY"]),
    (
        "Audio & wake-word tuning",
        [
            "ASR_THREADS",
            "KWS_THREADS",
            "KWS_SCORE",
            "KWS_THRESHOLD",
            "VAD_THRESHOLD",
            "VAD_MIN_SILENCE",
            "LISTEN_TIMEOUT_SEC",
            "CLIP_BACKEND",
        ],
    ),
]

LLM_PRESETS = [
    ("Colibri (local, default)", "http://127.0.0.1:8080/v1"),
    ("Ollama", "http://127.0.0.1:11434/v1"),
    ("LM Studio", "http://127.0.0.1:1234/v1"),
    ("OpenAI", "https://api.openai.com/v1"),
    ("Other / custom URL", ""),
]


class WizardAbort(Exception):
    """Raised when the user aborts or a fatal setup error occurs."""


# ---------------------------------------------------------------------------
# Terminal UI
# ---------------------------------------------------------------------------


class Terminal:
    """Small ANSI terminal renderer with graceful fallbacks."""

    COLORS = {
        "reset": "0",
        "bold": "1",
        "dim": "2",
        "italic": "3",
        "cyan": "38;5;51",
        "blue": "38;5;75",
        "violet": "38;5;141",
        "green": "38;5;42",
        "yellow": "38;5;214",
        "red": "38;5;203",
        "gray": "38;5;244",
        "white": "38;5;255",
    }

    def __init__(self, color: bool | None = None, stream=None):
        self.stream = stream or sys.stdout
        self.color = self._detect_color() if color is None else color
        encoding = (getattr(self.stream, "encoding", None) or "").lower()
        self.unicode = os.environ.get("TERM") != "dumb" and (
            "utf" in encoding or not encoding
        )

    def _detect_color(self) -> bool:
        if os.environ.get("NO_COLOR") is not None:
            return False
        if os.environ.get("FORCE_COLOR") is not None:
            return True
        if not getattr(self.stream, "isatty", lambda: False)():
            return False
        if os.environ.get("TERM") == "dumb":
            return False
        if IS_WINDOWS:
            try:  # enable VT sequences on modern Windows terminals
                import ctypes

                kernel = ctypes.windll.kernel32
                handle = kernel.GetStdHandle(-11)
                mode = ctypes.c_uint32()
                if kernel.GetConsoleMode(handle, ctypes.byref(mode)):
                    kernel.SetConsoleMode(handle, mode.value | 0x0004)
            except Exception:
                return False
        return True

    def s(self, text: str, *styles: str) -> str:
        if not self.color:
            return text
        codes = ";".join(self.COLORS.get(style, style) for style in styles)
        return f"\x1b[{codes}m{text}\x1b[0m"

    def write(self, text: str = "", end: str = "\n") -> None:
        payload = text + end
        try:
            self.stream.write(payload)
        except UnicodeEncodeError:
            encoding = getattr(self.stream, "encoding", None) or "ascii"
            safe = payload.encode(encoding, errors="replace").decode(encoding, errors="replace")
            self.stream.write(safe)
        self.stream.flush()

    def line(self, text: str = "") -> None:
        self.write(text)

    @property
    def width(self) -> int:
        try:
            return max(58, min(shutil.get_terminal_size((84, 24)).columns, 92))
        except Exception:
            return 84

    def rule(self, char: str | None = None) -> None:
        ch = char or ("─" if self.unicode else "-")
        self.line(self.s("  " + ch * (self.width - 2), "gray"))

    def banner(self) -> None:
        if self.unicode:
            art = [
                "     ██╗ █████╗ ██████╗ ██╗   ██╗██╗███████╗",
                "     ██║██╔══██╗██╔══██╗██║   ██║██║██╔════╝",
                "     ██║███████║██████╔╝██║   ██║██║███████╗",
                "██   ██║██╔══██║██╔══██╗╚██╗ ██╔╝██║╚════██║",
                "╚█████╔╝██║  ██║██║  ██║ ╚████╔╝ ██║███████║",
                " ╚════╝ ╚═╝  ╚═╝╚═╝  ╚═╝  ╚═══╝  ╚═╝╚══════╝",
            ]
            palette = ["cyan", "cyan", "blue", "blue", "violet", "violet"]
            self.line()
            for row, colour in zip(art, palette):
                self.line(self.s("  " + row, colour, "bold"))
            self.line(self.s("  Setup Wizard  ·  v" + WIZARD_VERSION, "gray"))
            self.rule()
        else:
            self.line()
            self.line(self.s("  +--------------------------------------------+", "cyan", "bold"))
            self.line(self.s("  |  J A R V I S   ·   Setup Wizard  v" + WIZARD_VERSION + "    |", "cyan", "bold"))
            self.line(self.s("  +--------------------------------------------+", "cyan", "bold"))
            self.rule("-")

    def step(self, number: int, total: int, title: str, subtitle: str = "") -> None:
        self.line()
        tag = self.s(f" {number}/{total} ", "bold", "cyan")
        self.line(f"{tag} {self.s(title, 'bold', 'white')}")
        if subtitle:
            self.line(self.s("     " + subtitle, "gray"))
        self.rule()

    def ok(self, text: str) -> None:
        glyph = "✔" if self.unicode else "[ok]"
        self.line(f"  {self.s(glyph, 'green', 'bold')} {text}")

    def fail(self, text: str) -> None:
        glyph = "✖" if self.unicode else "[!!]"
        self.line(f"  {self.s(glyph, 'red', 'bold')} {text}")

    def warn(self, text: str) -> None:
        glyph = "▲" if self.unicode else "[!]"
        self.line(f"  {self.s(glyph, 'yellow', 'bold')} {text}")

    def info(self, text: str) -> None:
        glyph = "•" if self.unicode else "-"
        self.line(f"  {self.s(glyph, 'blue')} {text}")

    def note(self, text: str) -> None:
        self.line(self.s("    " + text, "gray"))

    def skipped(self, text: str) -> None:
        glyph = "↷" if self.unicode else "--"
        self.line(f"  {self.s(glyph, 'gray')} {self.s(text, 'gray')}")

    def blank(self) -> None:
        self.line()


# ---------------------------------------------------------------------------
# Platform & dependency detection
# ---------------------------------------------------------------------------


def read_os_release() -> dict[str, str]:
    data: dict[str, str] = {}
    path = Path("/etc/os-release")
    try:
        for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if "=" in raw and not raw.lstrip().startswith("#"):
                key, value = raw.split("=", 1)
                data[key.strip()] = value.strip().strip('"').strip("'")
    except OSError:
        pass
    return data


def detect_package_manager() -> str | None:
    if IS_WINDOWS:
        for cmd in ("winget", "choco", "scoop"):
            if shutil.which(cmd):
                return cmd
        return None
    if IS_MAC:
        return "brew" if shutil.which("brew") else None
    for cmd in ("pacman", "apt-get", "dnf", "zypper", "apk"):
        if shutil.which(cmd):
            return cmd
    return None


def detect_platform() -> dict[str, str]:
    info = {
        "system": PLATFORM_NAME,
        "release": platform.release(),
        "arch": platform.machine() or "unknown",
        "distro": "",
        "package_manager": detect_package_manager() or "",
        "session": os.environ.get("XDG_SESSION_TYPE", "").strip(),
        "desktop": os.environ.get("XDG_CURRENT_DESKTOP", "").strip(),
        "hyprland": "yes" if os.environ.get("HYPRLAND_INSTANCE_SIGNATURE") else "",
    }
    if IS_LINUX:
        osr = read_os_release()
        info["distro"] = osr.get("PRETTY_NAME") or osr.get("NAME") or "Linux"
        if not info["session"]:
            if os.environ.get("WAYLAND_DISPLAY"):
                info["session"] = "wayland"
            elif os.environ.get("DISPLAY"):
                info["session"] = "x11"
    elif IS_MAC:
        info["distro"] = f"macOS {platform.mac_ver()[0]}"
    elif IS_WINDOWS:
        info["distro"] = f"Windows {platform.release()}"
    return info


def platform_label(info: dict[str, str]) -> str:
    return f"{info['distro']} · {info['arch']}"


def platform_support_note(info: dict[str, str]) -> tuple[str, str]:
    """Return (status, message) describing runtime support on this platform."""
    if IS_LINUX:
        if (info.get("session") == "wayland") or info.get("hyprland"):
            return "pass", "Full runtime supported (Wayland desktop overlay available)."
        return "warn", "Runtime supported; the Dynamic Island overlay requires Wayland."
    if IS_MAC:
        return "warn", "Wizard and configuration supported; voice daemon is experimental (no Dynamic Island)."
    if IS_WINDOWS:
        return "warn", "Wizard and configuration supported; voice daemon is experimental (no Dynamic Island / SIGUSR1 barge-in)."
    return "warn", "Unrecognized platform; setup can continue but runtime support is untested."


@dataclass(frozen=True)
class Tool:
    id: str
    label: str
    commands: tuple[str, ...]
    required: bool
    hint: str


def tool_list() -> list[Tool]:
    return [
        Tool("mpv", "mpv (audio playback)", ("mpv",), True, "Needed for TTS playback."),
        Tool("curl", "curl", ("curl",), False, "Only used by scripts/fetch-voices.sh."),
        Tool("espeak-ng", "espeak-ng (fallback TTS)", ("espeak-ng", "espeak"), False, "Optional fallback voice."),
        Tool("busctl", "busctl (notifications)", ("busctl",), False, "Optional Linux desktop notifications."),
        Tool("xdotool", "xdotool / ydotool (F9 clip)", ("xdotool", "ydotool"), False, "Optional clip hotkey backend."),
    ]


def tool_status() -> list[tuple[Tool, str | None]]:
    result = []
    for tool in tool_list():
        found = None
        for cmd in tool.commands:
            if shutil.which(cmd):
                found = cmd
                break
        result.append((tool, found))
    return result


def _needs_sudo() -> bool:
    if IS_WINDOWS:
        return False
    try:
        return os.geteuid() != 0  # type: ignore[attr-defined]
    except AttributeError:
        return True


def system_install_commands(info: dict[str, str]) -> list[list[str]]:
    """Return the package-manager commands that install Jarvis dependencies."""
    pm = info.get("package_manager") or ""
    sudo = ["sudo"] if _needs_sudo() else []
    if pm == "pacman":
        return [sudo + ["pacman", "-S", "--needed", "--noconfirm", "python", "python-pip", "mpv", "espeak-ng", "curl"]]
    if pm == "apt-get":
        return [
            sudo + ["apt-get", "update"],
            sudo + ["apt-get", "install", "-y", "python3", "python3-venv", "python3-pip", "mpv", "espeak-ng", "curl"],
        ]
    if pm == "dnf":
        return [sudo + ["dnf", "install", "-y", "python3", "python3-pip", "mpv", "espeak-ng", "curl"]]
    if pm == "zypper":
        return [sudo + ["zypper", "--non-interactive", "install", "python3", "python3-pip", "mpv", "espeak-ng", "curl"]]
    if pm == "apk":
        return [sudo + ["apk", "add", "python3", "py3-pip", "mpv", "espeak-ng", "curl"]]
    if pm == "brew":
        return [["brew", "install", "python", "mpv", "espeak-ng", "curl"]]
    return []


def manual_install_hint(info: dict[str, str]) -> str:
    if IS_WINDOWS:
        return (
            "Install Python 3.11+ from https://www.python.org/downloads/ (tick 'Add python.exe to PATH'), "
            "mpv from https://mpv.io/installation/, and optionally eSpeak NG from https://github.com/espeak-ng/espeak-ng/releases"
        )
    if IS_MAC:
        return "Install Homebrew from https://brew.sh, then run: brew install python mpv espeak-ng"
    return "Install python3, pip, mpv, espeak-ng and curl using your distribution's package manager."


# ---------------------------------------------------------------------------
# Model specs & downloads
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FileNeed:
    path: Path
    min_size: int
    label: str


@dataclass(frozen=True)
class DownloadTask:
    kind: str  # "file" or "archive"
    url: str
    dest: Path
    min_size: int = 1
    unpack_to: Path | None = None
    expected_dir: str = ""


@dataclass(frozen=True)
class ModelItem:
    key: str
    label: str
    approx_mb: int
    files: tuple[FileNeed, ...]
    downloads: tuple[DownloadTask, ...]


def model_items(root: Path) -> list[ModelItem]:
    models = root / "models"
    piper = models / "piper"
    kws = models / KWS_DIR_NAME
    asr = models / ASR_DIR_NAME

    en_name, en_rel = PIPER_VOICES["en"]
    pl_name, pl_rel = PIPER_VOICES["pl"]

    piper_files: list[FileNeed] = []
    piper_downloads: list[DownloadTask] = []
    for name, rel in ((en_name, en_rel), (pl_name, pl_rel)):
        onnx = piper / f"{name}.onnx"
        meta = piper / f"{name}.onnx.json"
        piper_files.extend(
            [
                FileNeed(onnx, 30_000_000, onnx.name),
                FileNeed(meta, 1_000, meta.name),
            ]
        )
        for suffix, min_size in ((".onnx", 30_000_000), (".onnx.json", 1_000)):
            piper_downloads.append(
                DownloadTask("file", f"{HF_BASE}/{rel}{suffix}", piper / f"{name}{suffix}", min_size)
            )

    kws_archive = models / ".downloads" / f"{KWS_DIR_NAME}.tar.bz2"
    asr_archive = models / ".downloads" / f"{ASR_DIR_NAME}.tar.bz2"

    return [
        ModelItem(
            "tts",
            "Piper voices (English + Polish)",
            130,
            tuple(piper_files),
            tuple(piper_downloads),
        ),
        ModelItem(
            "vad",
            "Silero VAD",
            1,
            (FileNeed(models / "silero_vad.onnx", 500_000, "silero_vad.onnx"),),
            (
                DownloadTask(
                    "file",
                    f"{GH_RELEASES}/asr-models/silero_vad.onnx",
                    models / "silero_vad.onnx",
                    500_000,
                ),
            ),
        ),
        ModelItem(
            "kws",
            "Wake-word / command spotter (sherpa-onnx KWS)",
            30,
            (
                FileNeed(kws / "tokens.txt", 4_000, "keywords model tokens.txt"),
                FileNeed(kws / "encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx", 4_000_000, "KWS encoder"),
                FileNeed(kws / "decoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx", 200_000, "KWS decoder"),
                FileNeed(kws / "joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx", 100_000, "KWS joiner"),
            ),
            (
                DownloadTask(
                    "archive",
                    f"{GH_RELEASES}/kws-models/{KWS_DIR_NAME}.tar.bz2",
                    kws_archive,
                    5_000_000,
                    models,
                    KWS_DIR_NAME,
                ),
            ),
        ),
        ModelItem(
            "asr",
            "Speech recognition (Parakeet TDT 0.6B v3 int8)",
            700,
            (
                FileNeed(asr / "encoder.int8.onnx", 40_000_000, "ASR encoder.int8.onnx"),
                FileNeed(asr / "encoder.int8.weights", 100_000_000, "ASR encoder.int8.weights"),
                FileNeed(asr / "decoder.int8.onnx", 10_000_000, "ASR decoder.int8.onnx"),
                FileNeed(asr / "joiner.int8.onnx", 5_000_000, "ASR joiner.int8.onnx"),
                FileNeed(asr / "tokens.txt", 50_000, "ASR tokens.txt"),
            ),
            (
                DownloadTask(
                    "archive",
                    f"{GH_RELEASES}/asr-models/{ASR_DIR_NAME}.tar.bz2",
                    asr_archive,
                    100_000_000,
                    models,
                    ASR_DIR_NAME,
                ),
            ),
        ),
    ]


def item_missing(item: ModelItem) -> list[FileNeed]:
    missing: list[FileNeed] = []
    for need in item.files:
        try:
            if not need.path.is_file() or need.path.stat().st_size < need.min_size:
                missing.append(need)
        except OSError:
            missing.append(need)
    return missing


def item_complete(item: ModelItem) -> bool:
    return not item_missing(item)


class DownloadError(RuntimeError):
    pass


class Progress:
    """Progress bar for a single download (writes to stderr)."""

    def __init__(self, label: str, total: int | None, ui: Terminal, stream=None):
        self.label = label
        self.total = total if total and total > 0 else None
        self.ui = ui
        self.stream = stream or sys.stderr
        self.tty = bool(getattr(self.stream, "isatty", lambda: False)())
        self.start_time = time.monotonic()
        self.start_bytes = 0
        self.last_render = 0.0
        self.last_len = 0
        self.last_done = 0
        self.finished = False
        if not self.tty:
            size = f" ({self._fmt(total)})" if total else ""
            self.ui.note(f"Downloading {label}{size}...")

    @staticmethod
    def _fmt(num: float) -> str:
        for unit in ("B", "KB", "MB", "GB"):
            if abs(num) < 1024 or unit == "GB":
                return f"{num:.1f} {unit}" if unit != "B" else f"{int(num)} B"
            num /= 1024.0
        return f"{num:.1f} GB"

    def update(self, done: int, force: bool = False) -> None:
        if not self.tty or self.finished:
            return
        now = time.monotonic()
        if not force and now - self.last_render < 0.1:
            return
        self.last_render = now
        self.last_done = done
        elapsed = max(now - self.start_time, 0.001)
        speed = max(done - self.start_bytes, 0) / elapsed
        width = max(60, min(shutil.get_terminal_size((88, 24)).columns, 100))
        if self.total:
            frac = min(max(done / self.total, 0.0), 1.0)
            bar_w = max(10, width - 54)
            filled = int(bar_w * frac)
            bar = ("█" if self.ui.unicode else "#") * filled + ("░" if self.ui.unicode else "-") * (bar_w - filled)
            pct = f"{frac * 100:5.1f}%"
            eta = (self.total - done) / speed if speed > 0 else 0
            text = f"  {self.label[:24]:<24} {bar} {pct} {self._fmt(done)}/{self._fmt(self.total)} {self._fmt(speed)}/s ETA {int(eta):>4}s"
        else:
            text = f"  {self.label[:32]:<32} {self._fmt(done)} {self._fmt(speed)}/s"
        text = text[: width - 1]
        pad = max(self.last_len - len(text), 0)
        self.stream.write("\r" + text + " " * pad)
        self.stream.flush()
        self.last_len = len(text)

    def finish(self, ok: bool = True) -> None:
        if self.finished:
            return
        self.finished = True
        if self.tty:
            if ok and self.total:
                self.update(self.total, force=True)
            self.stream.write("\n")
            self.stream.flush()
        if ok:
            self.ui.ok(f"{self.label} downloaded")
        else:
            self.ui.fail(f"{self.label} download failed")


def download_file(url: str, dest: Path, min_size: int, ui: Terminal, force: bool = False) -> bool:
    """Download `url` to `dest` with resume support. Returns True if downloaded."""
    try:
        if not force and dest.is_file() and dest.stat().st_size >= min_size:
            return False
    except OSError:
        pass
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    if force:
        try:
            part.unlink()
        except OSError:
            pass
    existing = part.stat().st_size if part.is_file() else 0
    headers = {"User-Agent": f"JarvisSetupWizard/{WIZARD_VERSION}"}
    if existing:
        headers["Range"] = f"bytes={existing}-"
    req = urllib.request.Request(url, headers=headers)
    progress: Progress | None = None
    try:
        try:
            resp = urllib.request.urlopen(req, timeout=45)
        except urllib.error.HTTPError as exc:
            if existing and exc.code == 416:
                os.replace(part, dest)
                return True
            raise
        with resp:
            status = getattr(resp, "status", 200)
            if existing and status != 206:
                existing = 0  # server ignored Range; restart cleanly
            mode = "ab" if existing else "wb"
            length_header = resp.headers.get("Content-Length")
            remaining = int(length_header) if length_header and length_header.isdigit() else None
            total = existing + remaining if remaining is not None else None
            progress = Progress(dest.name, total, ui)
            done = existing
            progress.update(done, force=True)
            with open(part, mode) as fh:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    fh.write(chunk)
                    done += len(chunk)
                    if total is not None:
                        progress.update(done)
                    else:
                        progress.update(done, force=True)
            if total is not None and done < total:
                raise DownloadError(f"incomplete download ({done}/{total} bytes)")
            if done < min_size:
                raise DownloadError(f"downloaded file is too small ({done} bytes; expected at least {min_size})")
        os.replace(part, dest)
        if progress:
            progress.finish(True)
        return True
    except Exception as exc:
        if progress:
            progress.finish(False)
        if isinstance(exc, DownloadError):
            raise
        raise DownloadError(f"{dest.name}: {exc}") from exc


def extract_archive(archive: Path, dest_root: Path, expected_dir: str) -> None:
    """Safely extract a .tar.bz2 model archive into dest_root."""
    dest_root.mkdir(parents=True, exist_ok=True)
    root_resolved = dest_root.resolve()
    try:
        with tarfile.open(archive, "r:*") as tf:
            members = tf.getmembers()
            for member in members:
                target = (root_resolved / member.name).resolve()
                if target != root_resolved and root_resolved not in target.parents:
                    raise DownloadError(f"unsafe path in archive: {member.name}")
                if member.issym() or member.islnk():
                    raise DownloadError(f"links are not allowed in model archive: {member.name}")
            if hasattr(tarfile, "data_filter"):
                tf.extractall(root_resolved, filter="data")
            else:  # Python < 3.12
                tf.extractall(root_resolved)
    except (tarfile.TarError, OSError) as exc:
        raise DownloadError(f"could not extract {archive.name}: {exc}") from exc
    if not (root_resolved / expected_dir).is_dir():
        raise DownloadError(f"archive did not contain expected directory {expected_dir}/")


# ---------------------------------------------------------------------------
# Environment / configuration files
# ---------------------------------------------------------------------------


def config_dir() -> Path:
    override = os.environ.get("JARVIS_CONFIG_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".config" / "jarvis"


def user_env_path() -> Path:
    return config_dir() / "env"


ENV_LINE_RE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")


def parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return values
    for raw in text.splitlines():
        match = ENV_LINE_RE.match(raw)
        if not match:
            continue
        key, value = match.group(1), match.group(2).strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        values[key] = value
    return values


def format_env_value(value: str) -> str:
    value = "" if value is None else str(value)
    if value == "":
        return ""
    if re.fullmatch(r"[A-Za-z0-9_./:@,+\-]+", value):
        return value
    escaped = value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    return f'"{escaped}"'


def _env_line(key: str, value: str) -> str:
    return f"{key}={format_env_value(value)}"


def render_new_env(values: dict[str, str]) -> str:
    lines = [
        "# Jarvis configuration — generated by setup_wizard.py",
        "# This file is local-only and gitignored. Re-run the wizard or edit by hand.",
        "",
    ]
    placed: set[str] = set()
    for title, keys in ENV_SECTIONS:
        lines.append(f"# --- {title} ---")
        for key in keys:
            if key in values:
                lines.append(_env_line(key, values[key]))
                placed.add(key)
        lines.append("")
    extra = [key for key in values if key not in placed]
    if extra:
        lines.append("# --- Additional settings ---")
        for key in extra:
            lines.append(_env_line(key, values[key]))
        lines.append("")
    return "\n".join(lines)


def upsert_env_file(path: Path, updates: dict[str, str], secure: bool = True) -> None:
    """Update keys in an env file while preserving comments, order and unknown keys."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        content = render_new_env(updates) if path.name == ".env" else "".join(
            _env_line(k, v) + "\n" for k, v in updates.items()
        )
        _atomic_write(path, content, secure)
        return
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    remaining = dict(updates)
    out: list[str] = []
    for raw in lines:
        match = ENV_LINE_RE.match(raw)
        if match and match.group(1) in remaining:
            key = match.group(1)
            out.append(_env_line(key, remaining.pop(key)))
        else:
            out.append(raw)
    if remaining:
        if out and out[-1].strip():
            out.append("")
        out.append(f"# Added by setup wizard (v{WIZARD_VERSION})")
        for key, value in remaining.items():
            out.append(_env_line(key, value))
    _atomic_write(path, "\n".join(out) + "\n", secure)


def _atomic_write(path: Path, content: str, secure: bool = True) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    try:
        if secure and os.name != "nt":
            os.chmod(tmp, stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        pass
    os.replace(tmp, path)


def normalize_base_url(url: str) -> str:
    clean = (url or "").strip().rstrip("/")
    if not clean:
        return ""
    if not re.match(r"^https?://", clean, re.IGNORECASE):
        clean = "http://" + clean
    return clean if clean.endswith("/v1") else clean + "/v1"


def normalize_weather_unit(unit: str) -> str:
    low = (unit or "").strip().lower()
    if low in ("imperial", "f", "fahrenheit", "°f"):
        return "fahrenheit"
    return "celsius"


def effective_env(root: Path) -> dict[str, str]:
    """Environment as the runtime sees it: ~/.config/jarvis/env wins over .env."""
    merged = parse_env_file(root / ".env")
    merged.update(parse_env_file(user_env_path()))
    return merged


def effective_config_summary(root: Path) -> dict:
    env = effective_env(root)
    llm_url = (
        env.get("COLI_BASE_URL")
        or env.get("LLM_BASE_URL")
        or DEFAULT_ENV["LLM_BASE_URL"]
    )
    key = env.get("COLI_API_KEY") or env.get("LLM_API_KEY") or ""
    return {
        "llm_url": normalize_base_url(llm_url),
        "llm_api_key_set": bool(key.strip()),
        "llm_model": env.get("COLI_MODEL_ID") or env.get("LLM_MODEL") or "",
        "lang_mode": env.get("LANG_MODE") or DEFAULT_ENV["LANG_MODE"],
        "weather_unit": normalize_weather_unit(env.get("WEATHER_UNIT") or "celsius"),
        "weather_city": env.get("DEFAULT_WEATHER_CITY") or "",
        "discord_configured": bool(env.get("DISCORD_CLIENT_ID") and env.get("DISCORD_CLIENT_SECRET")),
    }


def probe_llm(base_url: str, api_key: str = "", timeout: float = 2.5) -> tuple[str, str, list[str]]:
    """Probe an OpenAI-compatible /models endpoint. Returns (status, detail, model_ids)."""
    url = normalize_base_url(base_url)
    if not url:
        return "warn", "No LLM endpoint configured", []
    headers = {"Accept": "application/json", "User-Agent": f"JarvisSetupWizard/{WIZARD_VERSION}"}
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"
    try:
        req = urllib.request.Request(url + "/models", headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read(512 * 1024)
        data = json.loads(raw.decode("utf-8", errors="replace"))
        ids = []
        for entry in data.get("data", []) if isinstance(data, dict) else []:
            if isinstance(entry, dict) and entry.get("id"):
                ids.append(str(entry["id"]))
        ids = ids[:8]
        if ids:
            return "pass", f"Reachable at {url} · models: {', '.join(ids)}", ids
        return "warn", f"Reachable at {url}, but it returned no models", []
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            return "warn", f"Server reachable at {url}, but the API key was rejected (HTTP {exc.code})", []
        return "warn", f"Server responded with HTTP {exc.code} at {url}", []
    except Exception as exc:
        reason = getattr(exc, "reason", exc)
        return "warn", f"Not reachable at {url} ({reason}) — start your LLM server or update config", []


# ---------------------------------------------------------------------------
# Interactive prompts
# ---------------------------------------------------------------------------


class Prompter:
    def __init__(self, ui: Terminal, assume_yes: bool):
        self.ui = ui
        self.assume_yes = assume_yes

    def _ask_raw(self, label: str, default: str, secret: bool = False) -> str:
        shown = ""
        if default and not secret:
            shown = f" [{default}]"
        elif secret and default:
            shown = " [keep current]"
        elif not secret:
            shown = " [leave empty]"
        prompt = f"  {self.ui.s('?', 'cyan', 'bold')} {label}{shown}: "
        if secret:
            value = getpass.getpass(prompt)
        else:
            value = input(prompt)
        value = value.strip()
        return value if value else default

    def ask(self, label: str, default: str = "", secret: bool = False, validator=None) -> str:
        if self.assume_yes:
            return default
        while True:
            try:
                value = self._ask_raw(label, default, secret=secret)
            except (EOFError, KeyboardInterrupt):
                self.ui.blank()
                raise WizardAbort("Setup cancelled.")
            if validator is not None:
                error = validator(value)
                if error:
                    self.ui.warn(error)
                    continue
            return value

    def confirm(self, label: str, default: bool = True) -> bool:
        if self.assume_yes:
            return default
        suffix = "[Y/n]" if default else "[y/N]"
        while True:
            try:
                raw = input(f"  {self.ui.s('?', 'cyan', 'bold')} {label} {suffix}: ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                self.ui.blank()
                raise WizardAbort("Setup cancelled.")
            if not raw:
                return default
            if raw in ("y", "yes"):
                return True
            if raw in ("n", "no"):
                return False
            self.ui.warn("Please answer 'y' or 'n'.")


# ---------------------------------------------------------------------------
# Subprocess helpers
# ---------------------------------------------------------------------------


def run_streaming(cmd: Sequence[str], ui: Terminal, cwd: Path | None = None, quiet: bool = False) -> tuple[int, str]:
    """Run a subprocess, streaming indented output. Returns (exit_code, combined_tail)."""
    if quiet:
        try:
            proc = subprocess.run(
                list(cmd),
                cwd=str(cwd) if cwd else None,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
            )
            return proc.returncode, (proc.stdout or "")[-4000:]
        except OSError as exc:
            return 127, str(exc)
    try:
        proc = subprocess.Popen(
            list(cmd),
            cwd=str(cwd) if cwd else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            bufsize=1,
        )
    except OSError as exc:
        return 127, str(exc)
    tail: list[str] = []
    prefix = ui.s("  │ ", "gray") if ui.color else "  | "
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip("\r\n")
        tail.append(line)
        if len(tail) > 80:
            tail.pop(0)
        ui.line(prefix + ui.s(line, "gray"))
    return proc.wait(), "\n".join(tail)


def run_simple(cmd: Sequence[str], ui: Terminal, cwd: Path | None = None, quiet: bool = True) -> tuple[int, str]:
    return run_streaming(cmd, ui, cwd=cwd, quiet=quiet)


# ---------------------------------------------------------------------------
# Wizard steps
# ---------------------------------------------------------------------------


def venv_python(root: Path) -> Path:
    if IS_WINDOWS:
        return root / ".venv" / "Scripts" / "python.exe"
    return root / ".venv" / "bin" / "python"


def piper_binary(root: Path) -> Path | None:
    candidates = [
        root / ".venv" / "bin" / "piper",
        root / ".venv" / "Scripts" / "piper.exe",
        root / ".venv" / "bin" / "piper.exe",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def step_system(ui: Terminal, promo: Prompter, args: argparse.Namespace) -> None:
    info = detect_platform()
    ui.info(f"Platform   {platform_label(info)}")
    ui.info(f"Python     {platform.python_version()} ({sys.executable})")
    if info["package_manager"]:
        ui.info(f"Packages   {info['package_manager']}")
    if IS_LINUX:
        session = info.get("session") or "unknown"
        extra = " · Hyprland" if info.get("hyprland") else ""
        ui.info(f"Session    {session}{extra}")
    status, message = platform_support_note(info)
    if status == "pass":
        ui.ok(message)
    else:
        ui.warn(message)

    ui.blank()
    missing_required: list[Tool] = []
    missing_optional: list[Tool] = []
    for tool, found in tool_status():
        if found:
            ui.ok(f"{tool.label} — found ({found})")
        elif tool.required:
            missing_required.append(tool)
            ui.fail(f"{tool.label} — missing ({tool.hint})")
        else:
            missing_optional.append(tool)
            ui.skipped(f"{tool.label} — not found ({tool.hint})")
    for tool in missing_optional:
        pass

    if not missing_required:
        return
    commands = system_install_commands(info)
    if not commands:
        ui.warn("No supported package manager detected. Install manually:")
        ui.note(manual_install_hint(info))
        return
    rendered = " && ".join(" ".join(cmd) for cmd in commands)
    ui.blank()
    ui.info(f"Suggested install command: {rendered}")
    should_install = args.install_system
    if not args.install_system and not args.assume_yes:
        should_install = promo.confirm("Install missing system packages now?", default=True)
    if args.assume_yes and not args.install_system:
        ui.note("Non-interactive mode: skipping system package installation (use --install-system to enable).")
        return
    if not should_install:
        ui.note("Skipped. You can install them later and re-run the wizard.")
        return
    if args.dry_run:
        ui.note("[dry-run] Would run the install command above.")
        return
    for cmd in commands:
        ui.info("Running: " + " ".join(cmd))
        code, output = run_streaming(cmd, ui)
        if code != 0:
            ui.fail(f"Command failed (exit {code}).")
            if output:
                ui.note("Last output: " + output.splitlines()[-1][:200])
            ui.note(manual_install_hint(info))
            return
    ui.ok("System packages installed.")


def step_venv(root: Path, ui: Terminal, promo: Prompter, args: argparse.Namespace) -> None:
    venv_dir = root / ".venv"
    py = venv_python(root)
    recreate = args.recreate_venv
    if venv_dir.exists() and not py.is_file():
        ui.warn("Existing .venv looks incomplete; it will be recreated.")
        recreate = True
    if venv_dir.exists() and not recreate:
        ui.ok(f"Virtual environment already exists: {venv_dir}")
    else:
        if recreate and venv_dir.exists():
            if args.dry_run:
                ui.note("[dry-run] Would remove and recreate .venv.")
            else:
                shutil.rmtree(venv_dir, ignore_errors=True)
                ui.info("Removed existing .venv.")
        if args.dry_run:
            ui.note(f"[dry-run] Would create virtual environment with {sys.executable} -m venv .venv")
            return
        ui.info("Creating virtual environment (.venv)...")
        code, output = run_simple([sys.executable, "-m", "venv", str(venv_dir)], ui, cwd=root)
        if code != 0 or not py.is_file():
            ui.fail("Could not create the virtual environment.")
            if output:
                ui.note(output.strip().splitlines()[-1][:240] if output.strip() else "")
            if IS_LINUX:
                ui.note("On Debian/Ubuntu install the venv module: sudo apt-get install python3-venv")
                ui.note("On Arch: sudo pacman -S python")
            raise WizardAbort("Virtual environment creation failed.")
        ui.ok("Virtual environment created.")

    if args.dry_run:
        ui.note("[dry-run] Would upgrade pip and install requirements.txt into .venv.")
        return

    venv_ver_code, venv_ver = run_simple([str(py), "-c", "import sys; print(sys.version.split()[0])"], ui)
    if venv_ver_code == 0:
        ui.info(f"Virtual environment Python: {venv_ver.strip()}")

    ui.info("Upgrading pip...")
    code, output = run_simple([str(py), "-m", "pip", "install", "--upgrade", "pip", "--disable-pip-version-check"], ui)
    if code == 0:
        ui.ok("pip is up to date.")
    else:
        ui.warn("Could not upgrade pip; continuing with the bundled version.")

    req_file = root / "requirements.txt"
    if not req_file.is_file():
        ui.fail(f"requirements.txt not found in {root}")
        raise WizardAbort("Missing requirements.txt.")
    ui.info("Installing Python dependencies from requirements.txt (this can take a few minutes)...")
    pip_base = [str(py), "-m", "pip", "install", "--disable-pip-version-check", "--progress-bar", "off"]
    code, output = run_streaming(pip_base + ["-r", str(req_file)], ui, cwd=root)
    if code != 0 and ("tflite-runtime" in output or "openwakeword" in output):
        # openwakeword (used only by the legacy jarvis.py entrypoint) depends on
        # tflite-runtime, which has no wheels for newer Python versions.
        ui.warn("openwakeword's tflite-runtime dependency has no wheel for this Python; installing the remaining packages...")
        filtered: list[str] = []
        openwakeword_specs: list[str] = []
        for raw in req_file.read_text(encoding="utf-8").splitlines():
            name = raw.split("=", 1)[0].split("#", 1)[0].strip()
            if name in ("openwakeword", "tflite-runtime"):
                if name == "openwakeword" and raw.strip() and not raw.lstrip().startswith("#"):
                    openwakeword_specs.append(raw.strip())
                continue
            filtered.append(raw)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tmp:
                tmp.write("\n".join(filtered) + "\n")
                tmp_path = Path(tmp.name)
            code, output = run_streaming(pip_base + ["-r", str(tmp_path)], ui, cwd=root)
        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
        if code == 0:
            for spec in openwakeword_specs:
                run_simple(
                    [str(py), "-m", "pip", "install", "--disable-pip-version-check", "--no-deps", spec],
                    ui,
                )
            ui.ok("Core Python dependencies installed (openwakeword installed without tflite-runtime).")
            return
    if code != 0:
        ui.fail("Dependency installation failed.")
        tail = [ln for ln in output.splitlines() if ln.strip()][-4:]
        for line in tail:
            ui.note(line[:240])
        raise WizardAbort("pip install failed. Check your network connection and Python version, then re-run.")
    ui.ok("Python dependencies installed.")


def step_models(root: Path, ui: Terminal, promo: Prompter, args: argparse.Namespace) -> None:
    items = model_items(root)
    pending = [item for item in items if args.force_models or not item_complete(item)]
    for item in items:
        if item_complete(item) and not args.force_models:
            ui.ok(f"{item.label} — already present")

    # Keyword assets bundled with the repository.
    assets = root / "assets"
    models_dir = root / "models"
    assets_ready = all((assets / name).is_file() for name in ("keywords.txt", "keywords_raw.txt"))
    if assets_ready and not args.dry_run:
        try:
            models_dir.mkdir(parents=True, exist_ok=True)
            for name in ("keywords.txt", "keywords_raw.txt"):
                src = assets / name
                dst = models_dir / name
                content = src.read_bytes()
                if not dst.is_file() or dst.read_bytes() != content:
                    dst.write_bytes(content)
            ui.ok("Wake-word keyword files installed")
        except OSError as exc:
            ui.warn(f"Could not install keyword files: {exc}")
    elif not assets_ready:
        ui.warn("assets/keywords*.txt missing from the repository; keyword files were not updated.")

    if not pending:
        ui.ok("All voice models are present.")
        return

    total_mb = sum(item.approx_mb for item in pending)
    ui.blank()
    ui.info(f"{len(pending)} model group(s) need to be downloaded (~{total_mb} MB total):")
    for item in pending:
        ui.note(f"• {item.label}")
    if not args.assume_yes and not args.force_models:
        if not promo.confirm(f"Download and install these models now?", default=True):
            ui.warn("Model download skipped. Run the wizard again before starting Jarvis.")
            return
    if args.dry_run:
        for item in pending:
            ui.note(f"[dry-run] Would install: {item.label}")
        return

    for item in pending:
        ui.blank()
        ui.info(f"Installing {item.label}...")
        try:
            for task in item.downloads:
                if task.kind == "file":
                    download_file(task.url, task.dest, task.min_size, ui, force=args.force_models)
                else:
                    archive = task.dest
                    # Reuse an already-complete archive only when not forcing.
                    downloaded = download_file(task.url, archive, task.min_size, ui, force=args.force_models)
                    if downloaded or archive.is_file():
                        ui.info(f"Extracting {archive.name}...")
                        extract_archive(archive, task.unpack_to or task.dest.parent, task.expected_dir)
                        try:
                            archive.unlink()
                        except OSError:
                            pass
            missing = item_missing(item)
            if missing:
                raise DownloadError("missing files after install: " + ", ".join(m.label for m in missing))
            ui.ok(f"{item.label} ready")
        except DownloadError as exc:
            ui.fail(f"{item.label}: {exc}")
            ui.note("Continuing with the remaining steps; re-run the wizard to retry this download.")
        except KeyboardInterrupt:
            ui.blank()
            ui.warn("Download interrupted. Partial files are kept and will resume next time.")
            raise WizardAbort("Setup interrupted.")
    downloads_dir = models_dir / ".downloads"
    try:
        if downloads_dir.is_dir() and not any(downloads_dir.iterdir()):
            downloads_dir.rmdir()
    except OSError:
        pass


def step_config(root: Path, ui: Terminal, promo: Prompter, args: argparse.Namespace) -> dict:
    dotenv_path = root / ".env"
    cfg_env_path = user_env_path()
    existing = parse_env_file(dotenv_path)
    user_env = parse_env_file(cfg_env_path)

    # Runtime precedence: ~/.config/jarvis/env overrides .env.
    default_url = normalize_base_url(
        user_env.get("COLI_BASE_URL")
        or existing.get("LLM_BASE_URL")
        or existing.get("COLI_BASE_URL")
        or DEFAULT_ENV["LLM_BASE_URL"]
    )
    default_key = (
        args.llm_api_key
        if args.llm_api_key is not None
        else (
            user_env.get("COLI_API_KEY")
            or existing.get("LLM_API_KEY")
            or existing.get("COLI_API_KEY")
            or ""
        )
    )
    default_model = (
        args.llm_model
        if args.llm_model is not None
        else (
            user_env.get("COLI_MODEL_ID")
            or existing.get("LLM_MODEL")
            or existing.get("COLI_MODEL_ID")
            or ""
        )
    )
    lang_mode = args.lang_mode or existing.get("LANG_MODE") or DEFAULT_ENV["LANG_MODE"]
    weather_unit = normalize_weather_unit(args.weather_unit or existing.get("WEATHER_UNIT") or "celsius")
    weather_city = (
        args.weather_city if args.weather_city is not None else existing.get("DEFAULT_WEATHER_CITY", "")
    )

    interactive = not args.assume_yes

    ui.info("Language: auto detects English/Polish and stays sticky; en or pl forces one language.")
    if args.lang_mode is None and interactive:
        lang_mode = promo.ask("Language mode (auto/en/pl)", default=lang_mode)
        while lang_mode.strip().lower() not in ("auto", "en", "pl"):
            ui.warn("Please choose auto, en or pl.")
            lang_mode = promo.ask("Language mode (auto/en/pl)", default="auto")
    lang_mode = lang_mode.strip().lower()

    ui.blank()
    ui.info("LLM endpoint — any OpenAI-compatible server works (Colibri, Ollama, LM Studio, OpenAI...).")
    for name, url in LLM_PRESETS[:-1]:
        ui.note(f"• {name}: {url}")
    if args.llm_url is None and interactive:
        def _validate_url(value: str) -> str | None:
            if not value.strip():
                return None
            if not re.match(r"^https?://[^\s/]+", value.strip(), re.IGNORECASE):
                return "URL must start with http:// or https://"
            return None

        llm_url = promo.ask("LLM base URL", default=default_url, validator=_validate_url)
    else:
        llm_url = args.llm_url if args.llm_url is not None else default_url
    llm_url = normalize_base_url(llm_url)

    if args.llm_api_key is None and interactive:
        llm_api_key = promo.ask("LLM API key (optional)", default=default_key, secret=True)
    else:
        llm_api_key = default_key
    if args.llm_model is None and interactive:
        llm_model = promo.ask("Model ID (optional, auto-detected when empty)", default=default_model)
    else:
        llm_model = default_model

    if llm_url:
        status, detail, _ids = probe_llm(llm_url, llm_api_key)
        if status == "pass":
            ui.ok("LLM check: " + detail)
        else:
            ui.warn("LLM check: " + detail)
    else:
        ui.warn("No LLM URL configured — Jarvis will only run local commands.")

    ui.blank()
    ui.info("Weather defaults for quick commands like 'what's the weather?'")
    if args.weather_unit is None and interactive:
        unit_in = promo.ask("Temperature unit (celsius/fahrenheit)", default=weather_unit)
        weather_unit = normalize_weather_unit(unit_in)
    if args.weather_city is None and interactive:
        weather_city = promo.ask("Default city (optional)", default=weather_city)

    tts_en = existing.get("TTS_VOICE_EN") or DEFAULT_ENV["TTS_VOICE_EN"]
    tts_pl = existing.get("TTS_VOICE_PL") or DEFAULT_ENV["TTS_VOICE_PL"]
    if interactive and not args.assume_yes:
        if promo.confirm("Customize cloud TTS voice names? (local Piper voices are used automatically)", default=False):
            tts_en = promo.ask("English edge-tts voice", default=tts_en)
            tts_pl = promo.ask("Polish edge-tts voice", default=tts_pl)

    # Discord Rich Presence (optional). Stored separately with 0600 permissions.
    discord_updates: dict[str, str] = {}
    existing_discord_id = user_env.get("DISCORD_CLIENT_ID", "")
    existing_discord_secret = user_env.get("DISCORD_CLIENT_SECRET", "")
    discord_id = args.discord_client_id
    discord_secret = args.discord_client_secret
    if discord_id is None and discord_secret is None:
        if interactive:
            already = bool(existing_discord_id and existing_discord_secret)
            ui.blank()
            ui.info("Discord integration is optional (mute/deafen/call by voice).")
            if promo.confirm("Configure Discord integration?", default=already):
                discord_id = promo.ask("Discord client ID", default=existing_discord_id)
                discord_secret = promo.ask(
                    "Discord client secret", default=existing_discord_secret, secret=True
                )
        else:
            discord_id, discord_secret = None, None
    if discord_id is not None or discord_secret is not None:
        if discord_id:
            discord_updates["DISCORD_CLIENT_ID"] = discord_id
        if discord_secret:
            discord_updates["DISCORD_CLIENT_SECRET"] = discord_secret

    values: dict[str, str] = {}
    for key, default in DEFAULT_ENV.items():
        values[key] = existing.get(key, default)
    values.update(
        {
            "LANG_MODE": lang_mode,
            "TTS_VOICE_EN": tts_en,
            "TTS_VOICE_PL": tts_pl,
            "LLM_BASE_URL": llm_url,
            "LLM_API_KEY": llm_api_key,
            "LLM_MODEL": llm_model,
            "WEATHER_UNIT": weather_unit,
            "DEFAULT_WEATHER_CITY": weather_city,
        }
    )
    # If legacy COLI_* keys exist in .env, keep them aligned with the new values.
    if "COLI_BASE_URL" in existing:
        values["COLI_BASE_URL"] = llm_url
    if "COLI_API_KEY" in existing:
        values["COLI_API_KEY"] = llm_api_key
    if "COLI_MODEL_ID" in existing:
        values["COLI_MODEL_ID"] = llm_model

    summary = {
        "llm_url": llm_url,
        "llm_api_key_set": bool(llm_api_key.strip()),
        "llm_model": llm_model,
        "lang_mode": lang_mode,
        "weather_unit": weather_unit,
        "weather_city": weather_city,
        "discord_configured": bool(
            discord_updates.get("DISCORD_CLIENT_ID", existing_discord_id)
            and discord_updates.get("DISCORD_CLIENT_SECRET", existing_discord_secret)
        ),
    }

    if args.dry_run:
        ui.note(f"[dry-run] Would write {dotenv_path} with {len(values)} settings.")
        if discord_updates:
            ui.note(f"[dry-run] Would update Discord settings in {cfg_env_path}.")
        return summary

    upsert_env_file(dotenv_path, values, secure=True)
    ui.ok(f"Saved configuration to {dotenv_path}")

    # Keep legacy COLI_* keys in the user env file in sync so they cannot silently override .env.
    legacy_updates: dict[str, str] = {}
    if "COLI_BASE_URL" in user_env and llm_url:
        legacy_updates["COLI_BASE_URL"] = llm_url
    if "COLI_API_KEY" in user_env:
        legacy_updates["COLI_API_KEY"] = llm_api_key
    if "COLI_MODEL_ID" in user_env:
        legacy_updates["COLI_MODEL_ID"] = llm_model
    all_user_updates = {**legacy_updates, **discord_updates}
    if all_user_updates:
        try:
            upsert_env_file(cfg_env_path, all_user_updates, secure=True)
            if legacy_updates:
                ui.info(f"Synchronized legacy COLI_* overrides in {cfg_env_path}")
            if discord_updates:
                ui.ok(f"Saved Discord settings to {cfg_env_path}")
        except OSError as exc:
            ui.warn(f"Could not update {cfg_env_path}: {exc}")
    ui.note(f"LLM: {llm_url or '(not set)'} · Language: {lang_mode} · Weather: {weather_city or '(ask each time)'} ({weather_unit})")
    return summary


HYPR_LUA_SNIPPET = """
-- Super+End: interrupt Jarvis TTS (added by setup wizard)
hl.unbind("SUPER + End")
hl.bind("SUPER + End", hl.dsp.exec_cmd("pkill -USR1 -f '[j]arvis_voice.py'"))
"""

HYPR_CONF_SNIPPET = """
# Super+End: interrupt Jarvis TTS (added by setup wizard)
bind = SUPER, End, exec, pkill -USR1 -f '[j]arvis_voice.py'
"""


def step_integrations(ui: Terminal, promo: Prompter, args: argparse.Namespace) -> None:
    if not IS_LINUX:
        ui.info(f"Desktop integration step skipped on {PLATFORM_NAME} (Hyprland keybind is Linux-only).")
        if IS_MAC or IS_WINDOWS:
            ui.note("Everything else is configured; see the README for platform notes.")
        return
    hypr_dir = Path.home() / ".config" / "hypr"
    detected = bool(os.environ.get("HYPRLAND_INSTANCE_SIGNATURE")) or hypr_dir.is_dir()
    want = args.with_hyprland
    if want is None:
        if args.assume_yes:
            want = False
        elif detected:
            want = promo.confirm("Add SUPER + End barge-in keybind to your Hyprland config?", default=True)
        else:
            want = promo.confirm("Hyprland not detected. Still add the SUPER + End keybind?", default=False)
    if not want:
        ui.skipped("Hyprland keybind not added.")
        ui.note("You can add it later with: python3 setup_wizard.py --with-hyprland")
        return

    config_files = [hypr_dir / "user.lua", hypr_dir / "hyprland.conf", hypr_dir / "hyprland.lua"]
    for path in config_files:
        try:
            if path.is_file() and "jarvis_voice.py" in path.read_text(encoding="utf-8", errors="replace"):
                ui.ok(f"Hyprland interrupt keybind already present in {path}")
                return
        except OSError:
            continue

    lua_exists = any((hypr_dir / name).exists() for name in ("user.lua", "hyprland.lua"))
    conf_exists = (hypr_dir / "hyprland.conf").exists()
    # Lua config wins when present; classic hyprland.conf is used otherwise.
    use_lua = lua_exists or not conf_exists
    target = hypr_dir / ("user.lua" if use_lua else "hyprland.conf")
    snippet = HYPR_LUA_SNIPPET if use_lua else HYPR_CONF_SNIPPET
    if args.dry_run:
        ui.note(f"[dry-run] Would append SUPER+End interrupt bind to {target}")
        return
    try:
        hypr_dir.mkdir(parents=True, exist_ok=True)
        prefix = ""
        if target.is_file():
            existing_text = target.read_text(encoding="utf-8", errors="replace")
            prefix = "" if (not existing_text or existing_text.endswith("\n")) else "\n"
        with open(target, "a", encoding="utf-8") as fh:
            fh.write(prefix + snippet)
        ui.ok(f"Added SUPER + End interrupt bind to {target}")
    except OSError as exc:
        ui.fail(f"Could not update {target}: {exc}")
        return
    if shutil.which("hyprctl"):
        code, _ = run_simple(["hyprctl", "reload"], ui)
        if code == 0:
            ui.ok("Reloaded Hyprland config.")
        else:
            ui.warn("Could not reload Hyprland automatically; run 'hyprctl reload'.")


# ---------------------------------------------------------------------------
# Verification / health checks
# ---------------------------------------------------------------------------


def collect_checks(root: Path) -> tuple[list[dict], dict]:
    checks: list[dict] = []

    def add(check_id: str, label: str, status: str, detail: str) -> None:
        checks.append({"id": check_id, "label": label, "status": status, "detail": detail})

    info = detect_platform()
    py_ver = sys.version_info[:3]
    py_text = ".".join(str(p) for p in py_ver)
    if py_ver >= RUNTIME_PYTHON:
        add("python", "Python interpreter", "pass", f"{py_text} ({sys.executable})")
    elif py_ver >= MIN_PYTHON:
        add("python", "Python interpreter", "warn", f"{py_text}; runtime recommends Python 3.11+")
    else:
        add("python", "Python interpreter", "fail", f"{py_text}; Python 3.9+ required (3.11+ recommended)")

    status, message = platform_support_note(info)
    add("platform", "Platform support", status, f"{platform_label(info)} — {message}")

    py = venv_python(root)
    if py.is_file():
        add("venv", "Virtual environment", "pass", str(root / ".venv"))
        code, out = run_simple(
            [
                str(py),
                "-c",
                "import dotenv, edge_tts, numpy, openai, sherpa_onnx, sounddevice; print('ok')",
            ],
            Terminal(color=False),
            cwd=root,
            quiet=True,
        )
        if code == 0:
            add("packages", "Python dependencies", "pass", "All runtime modules import correctly")
        else:
            last = next((ln for ln in reversed(out.splitlines()) if ln.strip()), f"exit {code}")
            add("packages", "Python dependencies", "fail", f"Import failed: {last[:180]}")
    else:
        add("venv", "Virtual environment", "fail", f"Missing {root / '.venv'} — run setup_wizard.py")
        add("packages", "Python dependencies", "fail", "No virtual environment; dependencies not installed")

    piper = piper_binary(root)
    if piper:
        add("piper", "Piper TTS binary", "pass", str(piper.relative_to(root)))
    else:
        add("piper", "Piper TTS binary", "warn", "piper CLI not found in .venv; espeak-ng fallback will be used")

    items = model_items(root)
    by_key = {item.key: item for item in items}

    tts_missing = [need.label for need in item_missing(by_key["tts"])]
    if tts_missing:
        add("models.tts", "Piper voice models", "fail", "Missing: " + ", ".join(tts_missing))
    else:
        add("models.tts", "Piper voice models", "pass", "English and Polish voices are present")

    stt_labels = []
    stt_missing: list[str] = []
    for key in ("vad", "kws", "asr"):
        item = by_key[key]
        missing = item_missing(item)
        if missing:
            stt_missing.append(item.label)
            stt_labels.extend(need.label for need in missing[:4])
    if stt_missing:
        add("models.stt", "Speech pipeline models", "fail", "Incomplete: " + ", ".join(stt_missing))
    else:
        add("models.stt", "Speech pipeline models", "pass", "VAD, wake-word and speech-recognition models are present")

    kw_missing = [n for n in ("keywords.txt", "keywords_raw.txt") if not (root / "models" / n).is_file()]
    if kw_missing:
        add("models.keywords", "Wake-word keyword files", "fail", "Missing: " + ", ".join(kw_missing))
    else:
        add("models.keywords", "Wake-word keyword files", "pass", "Present in models/")

    mpv = shutil.which("mpv")
    add("mpv", "mpv audio playback", "pass" if mpv else "fail", mpv or "mpv not found in PATH — required for TTS playback")
    espeak = shutil.which("espeak-ng") or shutil.which("espeak")
    add("espeak", "espeak-ng fallback TTS", "pass" if espeak else "warn", espeak or "Not installed (optional fallback)")
    curl = shutil.which("curl")
    add("curl", "curl", "pass" if curl else "warn", curl or "Not found (optional; used by scripts/fetch-voices.sh)")

    dotenv_path = root / ".env"
    dotenv = parse_env_file(dotenv_path)
    if dotenv_path.is_file():
        add("config", "Configuration file", "pass", str(dotenv_path))
    else:
        add("config", "Configuration file", "fail", f"Missing {dotenv_path} — run setup_wizard.py")
    if "JARVIS_LLM_URL" in dotenv or "JARVIS_WEATHER_CITY" in dotenv or "JARVIS_WEATHER_UNIT" in dotenv:
        add("config.legacy", "Legacy config keys", "warn", "JARVIS_LLM_URL/JARVIS_WEATHER_* are ignored by Jarvis; use LLM_BASE_URL / DEFAULT_WEATHER_CITY / WEATHER_UNIT")

    env = effective_env(root)
    base = normalize_base_url(
        env.get("COLI_BASE_URL") or env.get("LLM_BASE_URL") or DEFAULT_ENV["LLM_BASE_URL"]
    )
    key = env.get("COLI_API_KEY") or env.get("LLM_API_KEY") or ""
    status, detail, _ids = probe_llm(base, key)
    add("llm", "LLM endpoint", status, detail)

    if env.get("DISCORD_CLIENT_ID") and env.get("DISCORD_CLIENT_SECRET"):
        add("discord", "Discord integration", "pass", f"Configured in {user_env_path()}")
    else:
        add("discord", "Discord integration", "info", "Optional — not configured")

    if IS_LINUX:
        hypr_files = [Path.home() / ".config" / "hypr" / n for n in ("user.lua", "hyprland.conf", "hyprland.lua")]
        has_bind = False
        for path in hypr_files:
            try:
                if path.is_file() and "jarvis_voice.py" in path.read_text(encoding="utf-8", errors="replace"):
                    has_bind = True
                    break
            except OSError:
                continue
        if has_bind:
            add("bargein", "SUPER+End barge-in keybind", "pass", "Configured in Hyprland")
        else:
            add("bargein", "SUPER+End barge-in keybind", "info", "Not configured (optional; use pkill -USR1 manually)")

    return checks, effective_config_summary(root)


STATUS_GLYPH_UNICODE = {"pass": "✔", "warn": "▲", "fail": "✖", "info": "•"}
STATUS_GLYPH_ASCII = {"pass": "[ok]", "warn": "[!]", "fail": "[!!]", "info": "-"}
STATUS_COLOR = {"pass": "green", "warn": "yellow", "fail": "red", "info": "blue"}


def checks_ok(checks: list[dict]) -> bool:
    return not any(c["status"] == "fail" for c in checks)


def print_report(ui: Terminal, checks: list[dict]) -> None:
    counts = {"pass": 0, "warn": 0, "fail": 0, "info": 0}
    glyphs = STATUS_GLYPH_UNICODE if ui.unicode else STATUS_GLYPH_ASCII
    for check in checks:
        counts[check["status"]] = counts.get(check["status"], 0) + 1
        glyph = glyphs.get(check["status"], "-")
        colour = STATUS_COLOR.get(check["status"], "white")
        ui.line(f"  {ui.s(glyph, colour, 'bold')} {ui.s(check['label'], 'bold')} — {check['detail']}")
    ui.blank()
    if counts["fail"] == 0:
        summary = f"{counts['pass']} passed · {counts['warn']} warning(s) · {counts['info']} note(s)"
        ui.ok(summary)
    else:
        summary = f"{counts['pass']} passed · {counts['fail']} failed · {counts['warn']} warning(s) · {counts['info']} note(s)"
        ui.fail(summary)


def run_check_only(root: Path, args: argparse.Namespace, ui: Terminal) -> int:
    checks, config = collect_checks(root)
    ok = checks_ok(checks)
    if args.json:
        payload = {
            "version": WIZARD_VERSION,
            "ok": ok,
            "root": str(root),
            "platform": detect_platform(),
            "config": config,
            "checks": checks,
        }
        ui.write(json.dumps(payload, ensure_ascii=False))
        return 0 if ok else 1
    ui.banner()
    ui.line()
    ui.line(ui.s("  Installation health check", "bold", "white"))
    ui.rule()
    ui.blank()
    print_report(ui, checks)
    return 0 if ok else 1


def print_next_steps(ui: Terminal, root: Path, ok: bool) -> None:
    ui.blank()
    if ui.unicode:
        ui.line(ui.s("  ╭────────────────────────────────────────────────────────────╮", "green" if ok else "yellow"))
        title = "  Setup complete — Jarvis is ready." if ok else "  Setup finished with warnings — see the report above."
        ui.line(ui.s("  │", "green" if ok else "yellow") + f" {title:<59}" + ui.s("│", "green" if ok else "yellow"))
        ui.line(ui.s("  ╰────────────────────────────────────────────────────────────╯", "green" if ok else "yellow"))
    else:
        ui.line(ui.s("  " + ("Setup complete - Jarvis is ready." if ok else "Setup finished with warnings."), "green" if ok else "yellow", "bold"))
    ui.blank()
    ui.line(ui.s("  Next steps", "bold", "white"))
    run_cmd = "./run.sh" if (IS_LINUX or IS_MAC) else "python run.py"
    if IS_WINDOWS:
        run_cmd = r".venv\Scripts\python.exe run.py"
    interrupt_cmd = "pkill -USR1 -f '[j]arvis_voice.py'"
    ui.line(f"  {ui.s('▸', 'cyan')} Start Jarvis:      {ui.s(run_cmd, 'bold')}")
    if not IS_WINDOWS:
        ui.line(f"  {ui.s('▸', 'cyan')} Interrupt speech:  {ui.s(interrupt_cmd, 'bold')}")
    ui.line(f"  {ui.s('▸', 'cyan')} Re-run checks:     {ui.s('python3 setup_wizard.py --check', 'bold')}")
    if (root / "gui" / "src-tauri" / "Cargo.toml").is_file():
        ui.line(f"  {ui.s('▸', 'cyan')} Desktop UI:        {ui.s('cargo run --manifest-path gui/src-tauri/Cargo.toml --release', 'bold')}")
    ui.line(f"  {ui.s('▸', 'cyan')} Configure again:   {ui.s('python3 setup_wizard.py', 'bold')}")
    ui.blank()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    epilog = """examples:
  python3 setup_wizard.py                         guided setup with prompts
  python3 setup_wizard.py --yes                   unattended setup with defaults
  python3 setup_wizard.py --with-hyprland         add the SUPER+End barge-in keybind
  python3 setup_wizard.py --check --json          machine-readable health report
  python3 setup_wizard.py --skip-models --skip-venv   configure only
  python3 setup_wizard.py --yes --llm-url http://127.0.0.1:11434/v1 --lang-mode auto
"""
    parser = argparse.ArgumentParser(
        prog="setup_wizard.py",
        description="Jarvis cross-platform setup wizard (Linux, macOS, Windows).",
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"Jarvis setup wizard {WIZARD_VERSION}")
    parser.add_argument("-y", "--yes", dest="assume_yes", action="store_true", help="non-interactive mode: accept defaults and flags")
    parser.add_argument("--check", action="store_true", help="run health checks only; change nothing")
    parser.add_argument("--json", action="store_true", help="with --check: print JSON only")
    parser.add_argument("--dry-run", action="store_true", help="show planned actions without changing anything")
    parser.add_argument("--no-color", action="store_true", help="disable ANSI colours")

    steps = parser.add_argument_group("steps to skip / control")
    steps.add_argument("--skip-system", action="store_true", help="do not check or install system packages")
    steps.add_argument("--install-system", action="store_true", help="install missing system packages without asking")
    steps.add_argument("--skip-venv", action="store_true", help="do not create/update the Python virtualenv")
    steps.add_argument("--recreate-venv", action="store_true", help="delete and rebuild .venv")
    steps.add_argument("--skip-models", action="store_true", help="do not download voice models")
    steps.add_argument("--force-models", action="store_true", help="re-download and re-extract all models")
    steps.add_argument("--skip-config", action="store_true", help="do not write .env or Discord settings")
    steps.add_argument("--skip-integrations", action="store_true", help="do not modify desktop integrations")

    integ = parser.add_mutually_exclusive_group()
    integ.add_argument("--with-hyprland", dest="with_hyprland", action="store_true", default=None, help="add the Hyprland SUPER+End keybind")
    integ.add_argument("--without-hyprland", dest="with_hyprland", action="store_false", default=None, help="skip the Hyprland keybind")

    cfg = parser.add_argument_group("configuration values (also used as prompt defaults)")
    cfg.add_argument("--llm-url", help="OpenAI-compatible base URL (e.g. http://127.0.0.1:8080/v1)")
    cfg.add_argument("--llm-api-key", help="API key for the LLM endpoint (optional)")
    cfg.add_argument("--llm-model", help="model ID (optional; auto-detected when empty)")
    cfg.add_argument("--lang-mode", choices=["auto", "en", "pl"], help="language mode")
    cfg.add_argument("--weather-city", help="default city for weather questions")
    cfg.add_argument("--weather-unit", help="celsius or fahrenheit (aliases: metric, imperial)")
    cfg.add_argument("--discord-client-id", help="Discord application client ID (optional)")
    cfg.add_argument("--discord-client-secret", help="Discord application client secret (optional)")
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if sys.version_info < MIN_PYTHON:
        sys.stderr.write(f"Jarvis setup wizard requires Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]}+.\n")
        return 1
    if args.json and not args.check:
        args.check = True

    ui = Terminal(color=False if (args.no_color or args.json) else None)
    root = ROOT

    if not root.joinpath("jarvis_voice.py").is_file():
        ui.warn(f"setup_wizard.py should live in the Jarvis repository root (no jarvis_voice.py found in {root}).")

    if args.check:
        return run_check_only(root, args, ui)

    promo = Prompter(ui, assume_yes=args.assume_yes)
    ui.banner()
    mode = "non-interactive" if args.assume_yes else "interactive"
    if args.dry_run:
        mode += ", dry-run"
    ui.blank()
    ui.line(f"  {ui.s('Repository', 'gray')}  {root}")
    ui.line(f"  {ui.s('Mode', 'gray')}        {mode}")
    ui.line(f"  {ui.s('Version', 'gray')}     {ui.s('v' + WIZARD_VERSION, 'cyan')}")

    step_defs: list[tuple[str, str]] = []
    if not args.skip_system:
        step_defs.append(("System check & packages", "Detect platform, tools and package manager"))
    if not args.skip_venv:
        step_defs.append(("Python environment", "Create .venv and install requirements.txt"))
    if not args.skip_models:
        step_defs.append(("Voice models", "Piper voices, Silero VAD, wake-word and speech models"))
    if not args.skip_config:
        step_defs.append(("Configuration", "Language, LLM endpoint, weather and optional Discord"))
    if not args.skip_integrations:
        step_defs.append(("Desktop integration", "Optional Hyprland barge-in keybind"))
    step_defs.append(("Verification", "Check that everything is ready"))

    total = len(step_defs)
    try:
        index = 0
        for title, subtitle in step_defs:
            index += 1
            ui.step(index, total, title, subtitle)
            if title.startswith("System"):
                step_system(ui, promo, args)
            elif title.startswith("Python"):
                step_venv(root, ui, promo, args)
            elif title.startswith("Voice"):
                step_models(root, ui, promo, args)
            elif title.startswith("Configuration"):
                step_config(root, ui, promo, args)
            elif title.startswith("Desktop"):
                step_integrations(ui, promo, args)
            else:
                if args.dry_run:
                    ui.info("Dry run — no changes were made.")
                checks, _config = collect_checks(root)
                print_report(ui, checks)
                ok = checks_ok(checks)
                print_next_steps(ui, root, ok)
                return 0 if ok else 1
    except WizardAbort as exc:
        ui.blank()
        ui.fail(str(exc))
        return 130 if "cancelled" in str(exc).lower() or "interrupted" in str(exc).lower() else 1
    except KeyboardInterrupt:
        ui.blank()
        ui.fail("Setup cancelled.")
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
