#!/usr/bin/env bash
# Install the app and its test dependencies, including phone photo support.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if command -v uv >/dev/null 2>&1; then
  UV_PROJECT_ENVIRONMENT=.venv uv sync --locked --extra dev --extra heic --python "${AUTOLORA_PYTHON:-3.13}"
else
  source scripts/python.sh
  ensure_venv .venv "${AUTOLORA_PYTHON:-}"
  .venv/bin/python -m pip install -e '.[dev,heic]'
fi
echo "AutoLoRA installed. Start it with ./run.sh"
