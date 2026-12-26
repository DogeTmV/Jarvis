#!/usr/bin/env bash
# Backwards-compatible one-command installer.
# Delegates to setup_wizard.py in non-interactive mode (installs missing system
# packages when a supported package manager is found). For the full guided
# experience use ./setup.sh or: python3 setup_wizard.py
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if command -v python3 >/dev/null 2>&1; then
  PY=python3
else
  PY=python
fi

exec "$PY" "$DIR/setup_wizard.py" --yes --install-system "$@"
