#!/usr/bin/env bash
# Start Jarvis (thin wrapper around the cross-platform run.py launcher).
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if command -v python3 >/dev/null 2>&1; then
  PY=python3
else
  PY=python
fi

exec "$PY" "$DIR/run.py" "$@"
