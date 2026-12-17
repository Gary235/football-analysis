#!/usr/bin/env bash
# LOCAL-ONLY instance of the SAME viewer UI: every run in output/ (incl. non-public footage), bound to 127.0.0.1, no tunnel.
# Usage: scripts/start-local-viewer.sh [PORT]   default 8766. Stop: scripts/stop-local-viewer.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PORT="${1:-8766}"; mkdir -p logs
[ -f logs/local.pid ] && kill -0 "$(cat logs/local.pid)" 2>/dev/null && { echo "already running: http://127.0.0.1:$(cat logs/local.port)/"; exit 0; }
PY=.venv/bin/python; [ -x "$PY" ] || PY=python3
nohup "$PY" -m footballvision serve --mode local --port "$PORT" > logs/local.log 2>&1 &
echo $! > logs/local.pid; echo "$PORT" > logs/local.port; sleep 1
curl -fsS "http://127.0.0.1:$PORT/runs.json" >/dev/null && echo "local only: http://127.0.0.1:$PORT/"
