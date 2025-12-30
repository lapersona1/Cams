#!/bin/bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")" && pwd)"
BACKEND_DIR="$PROJECT_ROOT/backend"
VENV_DIR="$BACKEND_DIR/.venv"
PORT=${PORT:-5056}

if [ ! -d "$VENV_DIR" ]; then
  python3 -m venv "$VENV_DIR"
fi

source "$VENV_DIR/bin/activate"
echo "Installing dependencies..."
pip install -q -r "$BACKEND_DIR/requirements.txt"

cd "$BACKEND_DIR"
echo "Starting Camera Feeds on http://localhost:$PORT"
uvicorn app.main:app --reload --host 0.0.0.0 --port "$PORT"

