#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

if [[ ! -d .venv ]]; then
  if python3 -m venv .venv 2>/dev/null; then
    :
  elif python3 -m virtualenv .venv 2>/dev/null; then
    :
  else
    echo "Could not create a virtualenv. Install python3-venv or: pip install virtualenv"
    exit 1
  fi
fi

# shellcheck disable=SC1091
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

if [[ ! -f .env ]]; then
  cp .env.example .env
  echo "Created .env from .env.example — fill in API keys before running the pipeline."
fi

export FLASK_APP=wsgi:app
if [[ ! -d migrations/versions ]] || [[ -z "$(ls -A migrations/versions 2>/dev/null | grep -v __pycache__ || true)" ]]; then
  flask db init 2>/dev/null || true
  flask db migrate -m "initial schema"
fi
flask db upgrade

echo ""
echo "Setup complete. Start the API with:"
echo "  source .venv/bin/activate && python run.py"
echo "Or:"
echo "  docker compose up --build"
