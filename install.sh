#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_DIR"

WITH_HYPR=0
for arg in "$@"; do
  case "$arg" in
    --with-hyprland) WITH_HYPR=1 ;;
  esac
done

echo "==> Checking OS and system packages..."
if command -v pacman >/dev/null 2>&1; then
  sudo pacman -S --needed --noconfirm python python-pip mpv espeak-ng curl
else
  echo "Warning: non-Arch system detected. Ensure python3, pip, mpv, espeak-ng, and curl are installed."
fi

echo "==> Setting up Python virtualenv..."
if [ ! -d ".venv" ]; then
  python3 -m venv .venv
fi
source .venv/bin/activate
python3 -m pip install --upgrade pip
pip install -r requirements.txt

echo "==> Downloading Piper voice models..."
./scripts/fetch-voices.sh

echo "==> Creating .env if missing..."
if [ ! -f ".env" ] && [ -f ".env.example" ]; then
  cp .env.example .env
fi

[ -f "run.sh" ] && chmod +x run.sh

if [ "$WITH_HYPR" -eq 1 ]; then
  USER_LUA="${HOME}/.config/hypr/user.lua"
  mkdir -p "$(dirname "$USER_LUA")"
  touch "$USER_LUA"
  if ! grep -qF "jarvis_voice.py" "$USER_LUA"; then
    {
      echo ""
      echo "-- Super+End: interrupt Jarvis TTS"
      echo 'hl.unbind("SUPER + End")'
      echo 'hl.bind("SUPER + End", hl.dsp.exec_cmd("pkill -USR1 -f '\''[j]arvis_voice.py'\''"))'
    } >> "$USER_LUA"
    echo "Added SUPER + End interrupt bind to $USER_LUA"
  fi
  command -v hyprctl >/dev/null 2>&1 && hyprctl reload || true
fi

echo "==> Running syntax check..."
python3 -m py_compile jarvis_voice.py public_info.py

echo ""
echo "Done. Start Jarvis with: ./run.sh"
echo "(Re-run with ./install.sh --with-hyprland to add the SUPER + End bind.)"
