#!/usr/bin/env bash
# Entry point for `make dev`: sets up the venv and model on first run, then starts the app.
# Extra args pass through: ./scripts/dev.sh --max-hands 1
set -euo pipefail
cd "$(dirname "$0")/.."

# Newest Python 3.10-3.12 on PATH (MediaPipe wheels lag the newest Python releases).
pick_python() {
  for py in python3.12 python3.11 python3.10 python3; do
    if command -v "$py" >/dev/null && "$py" -c 'import sys; sys.exit(not (3, 10) <= sys.version_info[:2] <= (3, 12))'; then
      echo "$py"; return
    fi
  done
  echo "error: need Python 3.10-3.12 on PATH (try: brew install python@3.12, or uv python install 3.12)" >&2
  exit 1
}

venv_ok() {
  [ -x .venv/bin/python ] && .venv/bin/python -c 'import sys; sys.exit(sys.version_info[:2] < (3, 10))'
}

if ! venv_ok; then
  [ -d .venv ] && echo "[dev] .venv uses an unsupported Python; recreating it" && rm -rf .venv
  py="$(pick_python)"
  echo "[dev] creating .venv with $py"
  "$py" -m venv .venv
fi

if ! .venv/bin/python -c "import handtracker" 2>/dev/null; then
  echo "[dev] installing dependencies"
  .venv/bin/pip install -q -e ".[dev]"
fi

if [ ! -f models/hand_landmarker.task ]; then
  echo "[dev] downloading hand model"
  ./scripts/download_model.sh
fi

exec .venv/bin/python -m handtracker "$@"
