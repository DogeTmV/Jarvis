#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${ROOT}/models/piper"
mkdir -p "$DEST"

HF_BASE="https://huggingface.co/rhasspy/piper-voices/resolve/main"

download_voice() {
  local rel="$1"
  local base_name
  base_name="$(basename "$rel")"
  for ext in onnx onnx.json; do
    local target="${DEST}/${base_name}.${ext}"
    if [ -s "$target" ]; then
      echo "Already present: $target"
    else
      echo "Downloading ${base_name}.${ext}..."
      curl -fSL --progress-bar "${HF_BASE}/${rel}.${ext}" -o "$target"
    fi
  done
}

download_voice "en/en_US/ryan/medium/en_US-ryan-medium"
download_voice "pl/pl_PL/gosia/medium/pl_PL-gosia-medium"
