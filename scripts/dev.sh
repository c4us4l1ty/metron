#!/usr/bin/env bash
# Start the Metron API (and optionally the web console).
#
# Usage: scripts/dev.sh [--console]
#   --console   also start the Next.js console from frontend/ (needs npm install)
# Environment:
#   PYTHON                 Python interpreter with Metron API extras installed
#   METRON_HOST           API bind host (default 127.0.0.1)
#   METRON_PORT           API port (default 8000)
#   METRON_CONSOLE_PORT   Console port when --console is used (default 3000)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HOST="${METRON_HOST:-127.0.0.1}"
PORT="${METRON_PORT:-8000}"
CONSOLE=0
if [ "${1:-}" = "--console" ]; then
  CONSOLE=1
fi

PYTHON_BIN="${PYTHON:-}"
if [ -z "$PYTHON_BIN" ]; then
  for candidate in "$ROOT/.venv/bin/python" "$ROOT/.venv/bin/python3" "$(command -v python3 || true)" "$(command -v python || true)"; do
    if [ -n "$candidate" ] && [ -x "$candidate" ] && "$candidate" -c "import uvicorn, fastapi" >/dev/null 2>&1; then
      PYTHON_BIN="$candidate"
      break
    fi
  done
fi
if [ -z "$PYTHON_BIN" ]; then
  echo "No Python interpreter with uvicorn/fastapi found." >&2
  echo "Install with: python -m pip install --editable '.[dev,api]' or set PYTHON=/path/to/python" >&2
  exit 1
fi

cd "$ROOT"
METRON_HOST="$HOST" METRON_PORT="$PORT" "$PYTHON_BIN" -m metron_api &
API_PID=$!

cleanup() {
  kill "$API_PID" 2>/dev/null || true
  wait "$API_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

ready=0
for _ in $(seq 1 80); do
  if "$PYTHON_BIN" -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${PORT}/health', timeout=0.5)" >/dev/null 2>&1; then
    ready=1
    break
  fi
  if ! kill -0 "$API_PID" 2>/dev/null; then
    echo "Metron API exited during startup." >&2
    exit 1
  fi
  sleep 0.25
done
if [ "$ready" -ne 1 ]; then
  echo "Metron API did not become healthy at http://127.0.0.1:${PORT}." >&2
  exit 1
fi

echo "Metron API ready at http://127.0.0.1:${PORT} (Ctrl-C stops it)"

FRONT_PID=""
cleanup_front() {
  if [ -n "$FRONT_PID" ]; then
    kill "$FRONT_PID" 2>/dev/null || true
    wait "$FRONT_PID" 2>/dev/null || true
  fi
}
trap 'cleanup_front; cleanup' EXIT INT TERM

if [ "$CONSOLE" = "1" ]; then
  CONSOLE_PORT="${METRON_CONSOLE_PORT:-3000}"
  if [ ! -d "$ROOT/frontend/node_modules" ]; then
    echo "frontend/node_modules missing — run: cd frontend && npm install" >&2
    exit 1
  fi
  (cd "$ROOT/frontend" && METRON_API_ORIGIN="http://127.0.0.1:${PORT}" npm run dev -- --port "$CONSOLE_PORT" --hostname 0.0.0.0) &
  FRONT_PID=$!
  echo "Metron console: http://localhost:${CONSOLE_PORT} (proxies /v1 → :${PORT})"
fi

if [ -n "$FRONT_PID" ]; then
  wait -n "$API_PID" "$FRONT_PID"
else
  wait "$API_PID"
fi
