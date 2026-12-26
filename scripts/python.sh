# Shared Python discovery for setup without uv. The OS default python3 might
# be outside the supported range even when a suitable version is installed.
find_python() {
  local candidate
  local candidates=(python3.13 python3.12 python3.11 python3)
  if [[ -n "$1" ]]; then
    candidates=("python$1")
  fi
  for candidate in "${candidates[@]}"; do
    if command -v "$candidate" >/dev/null 2>&1 &&
       "$candidate" -c 'import sys; sys.exit(not (3, 11) <= sys.version_info[:2] <= (3, 13))' 2>/dev/null; then
      command -v "$candidate"
      return
    fi
  done
  echo "Install uv (https://docs.astral.sh/uv/) or Python 3.11–3.13 with venv and pip." >&2
  return 1
}

ensure_venv() {
  local directory="$1" version="$2" python
  if [[ ! -x "$directory/bin/python" ]]; then
    python=$(find_python "$version")
    "$python" -m venv "$directory"
  fi
  if ! "$directory/bin/python" -m pip --version >/dev/null 2>&1; then
    "$directory/bin/python" -m ensurepip --upgrade
  fi
}
