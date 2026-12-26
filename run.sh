#!/usr/bin/env bash
# Start AutoLoRA Studio on http://127.0.0.1:7860
#
#   ./run.sh                 start (installs the app environment on first run)
#   ./run.sh --open          start and open the browser
#   ./run.sh --port 7861     use another port (or AUTOLORA_PORT=7861)
#   ./run.sh --data-dir DIR  keep projects elsewhere (or AUTOLORA_DATA_DIR=DIR)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

PORT="${AUTOLORA_PORT:-7860}"
OPEN=0
ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --open) OPEN=1; shift ;;
    --port) PORT="${2:?--port needs a value}"; shift 2 ;;
    --port=*) PORT="${1#*=}"; shift ;;
    -h|--help) sed -n '2,7p' run.sh | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) ARGS+=("$1"); shift ;;
  esac
done
if ! [[ "$PORT" =~ ^[1-9][0-9]{0,4}$ ]] || (( PORT > 65535 )); then
  echo "Invalid port: $PORT" >&2
  exit 2
fi

PY=.venv/bin/python
check_env() {
  [[ -x "$PY" ]] && "$PY" -c 'import fastapi, uvicorn, python_multipart, PIL, pillow_heif, numpy, httpx, autolora' >/dev/null 2>&1
}
if ! check_env; then
  echo "Setting up the AutoLoRA environment (first run or missing packages)…"
  ./scripts/setup.sh
  if ! check_env; then
    echo "The environment is still incomplete. Run ./scripts/setup.sh and check its output." >&2
    exit 1
  fi
fi

URL="http://127.0.0.1:${PORT}"
open_studio() {
  if command -v xdg-open >/dev/null 2>&1; then
    xdg-open "$URL"
  else
    open "$URL"
  fi >/dev/null 2>&1 || echo "Open $URL in your browser."
}

# Earlier installations use the same app name and port. Only open this workflow.
object_studio_ready() {
  "$PY" - "$URL" <<'EOF'
import sys
import httpx

try:
    response = httpx.get(sys.argv[1] + "/api/health", trust_env=False, timeout=2)
    info = response.raise_for_status().json()
except (httpx.HTTPError, ValueError):
    sys.exit(1)
sys.exit(0 if isinstance(info, dict) and info.get("app") == "autolora" and info.get("workflow") == "objects" else 1)
EOF
}

if "$PY" - "$PORT" <<'EOF'
import socket, sys
s = socket.socket()
s.settimeout(0.3)
sys.exit(0 if s.connect_ex(("127.0.0.1", int(sys.argv[1]))) == 0 else 1)
EOF
then
  if object_studio_ready; then
    if (( ${#ARGS[@]} )) || [[ -n "${AUTOLORA_DATA_DIR:-}" ]]; then
      echo "AutoLoRA is already running at $URL. Stop it or choose another --port to apply these options." >&2
      exit 1
    fi
    echo "AutoLoRA is already running at ${URL}"
    [[ $OPEN == 1 ]] && open_studio
    exit 0
  fi
  echo "Port ${PORT} is in use by a different app or version. Choose another --port." >&2
  exit 1
fi

if [[ $OPEN == 1 ]]; then
  # Stop waiting if startup fails. The server inherits this shell’s process ID.
  ( for _ in $(seq 1 60); do
      kill -0 "$$" 2>/dev/null || break
      if object_studio_ready; then
        open_studio
        break
      fi
      sleep 0.5
    done ) &
fi

echo "AutoLoRA Studio → ${URL}"
exec "$PY" -m autolora --port "$PORT" ${ARGS[@]+"${ARGS[@]}"}
