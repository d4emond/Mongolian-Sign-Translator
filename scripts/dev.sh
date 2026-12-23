#!/usr/bin/env bash
# Entry point for `make dev`: sets up .venv on first run, then starts the studio.
# Arguments pass through to handtracker: ./scripts/dev.sh studio --camera 1
#                                        ./scripts/dev.sh controller --max-hands 1
# Works on macOS, Linux and Git Bash on Windows (PowerShell users: scripts/dev.ps1).
set -euo pipefail
cd "$(dirname "$0")/.."

case "$(uname -s)" in
  MINGW* | MSYS* | CYGWIN*) venv_python=.venv/Scripts/python.exe ;;
  *) venv_python=.venv/bin/python ;;
esac

supported='import sys; sys.exit(sys.version_info[:2] < (3, 10))'

# Newest Python 3.10+ on PATH.
pick_python() {
  for py in python3.14 python3.13 python3.12 python3.11 python3.10 python3 python; do
    if command -v "$py" >/dev/null && "$py" -c "$supported" 2>/dev/null; then
      echo "$py"; return
    fi
  done
  echo "error: need Python 3.10 or newer on PATH (https://www.python.org/downloads/)" >&2
  exit 1
}

if [ -d .venv ] && ! { [ -x "$venv_python" ] && "$venv_python" -c "$supported"; }; then
  echo "error: .venv exists but has no working Python 3.10+. Delete the .venv folder and run this again." >&2
  exit 1
fi

if [ ! -d .venv ]; then
  py="$(pick_python)"
  echo "[dev] creating .venv with $py"
  "$py" -m venv .venv
fi

if ! "$venv_python" -c "import handtracker, cv2, numpy, PIL, yaml" 2>/dev/null; then
  echo "[dev] installing dependencies"
  "$venv_python" -m pip install -q -e ".[dev]"
fi

[ $# -gt 0 ] || set -- studio
exec "$venv_python" -m handtracker "$@"
