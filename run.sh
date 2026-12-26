#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOCK="${JARVIS_SOCK:-/tmp/jarvis_island.sock}"

cleanup() {
    kill "${VOICE_PID:-}" "${ISLAND_PID:-}" 2>/dev/null || true
    wait "${VOICE_PID:-}" "${ISLAND_PID:-}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

/usr/bin/python3 "$DIR/island.py" &
ISLAND_PID=$!

# Wait briefly for the Unix socket to come up
for _ in $(seq 1 30); do
    [[ -S "$SOCK" ]] && break
    sleep 0.1
done

"$DIR/.venv/bin/python" "$DIR/jarvis_voice.py" &
VOICE_PID=$!

wait "$VOICE_PID"
