#!/usr/bin/env bash
set -euo pipefail
REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
if [[ -n "${FP_PYTHON:-}" ]]; then
  PYTHON_BIN="$FP_PYTHON"
elif [[ -n "${VIRTUAL_ENV:-}" ]]; then
  PYTHON_BIN="$VIRTUAL_ENV/bin/python"
elif [[ -x "$REPO_DIR/.venv/bin/python" ]]; then
  PYTHON_BIN="$REPO_DIR/.venv/bin/python"
else
  PYTHON_BIN=python3
fi
if ! "$PYTHON_BIN" -c 'import fastapi, uvicorn; from pydantic import BaseModel; assert hasattr(BaseModel, "model_dump")' 2>/dev/null; then
  echo "Install the dashboard dependencies using: $PYTHON_BIN -m pip install -r web3/requirements.txt"
  exit 1
fi
export PYTHONUNBUFFERED=1
exec "$PYTHON_BIN" web3/run.py "$@"
