#!/usr/bin/env bash
# Build the static site from output/*/viewer and serve it, optionally via a Cloudflare quick tunnel.
# Usage: scripts/start-viewer.sh [PORT]      (default: first free port from 8765)
# Env:   NO_TUNNEL=1 to skip cloudflared.  State: logs/viewer.{pid,port,url}, logs/tunnel.pid
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
if [ -f logs/viewer.pid ] && kill -0 "$(cat logs/viewer.pid)" 2>/dev/null; then
  echo "already running: $(cat logs/viewer.url 2>/dev/null || echo "port $(cat logs/viewer.port)")"; exit 0
fi

# One UI, one server. PUBLIC mode serves only runs listed in configs/public_allowlist.txt (enforced server-side
# by footballvision/server.py; non-allowlisted paths 404). Add a run there only if its licence permits redistribution.
PY=.venv/bin/python; [ -x "$PY" ] || PY=python3
PORT="${1:-}"
if [ -z "$PORT" ]; then
  PORT=8765
  while ss -ltn 2>/dev/null | grep -q ":$PORT "; do PORT=$((PORT+1)); done
fi
nohup "$PY" -m footballvision serve --mode public --port "$PORT" > logs/viewer.log 2>&1 &
echo $! > logs/viewer.pid; echo "$PORT" > logs/viewer.port
sleep 1
curl -fsS "http://127.0.0.1:$PORT/" >/dev/null && echo "local: http://127.0.0.1:$PORT/"

if [ -z "${NO_TUNNEL:-}" ]; then
  nohup /usr/local/bin/cloudflared tunnel --no-autoupdate --url "http://localhost:$PORT" > logs/tunnel.log 2>&1 &
  echo $! > logs/tunnel.pid
  URL=""
  for _ in $(seq 1 40); do
    URL=$(grep -aoE 'https://[a-z0-9-]+\.trycloudflare\.com' logs/tunnel.log | head -1 || true)
    [ -n "$URL" ] && break
    sleep 1
  done
  for _ in $(seq 1 40); do grep -aq "Registered tunnel connection" logs/tunnel.log && break; sleep 1; done
  for _ in $(seq 1 30); do curl -fsS -m 5 -o /dev/null "$URL/" 2>/dev/null && break; sleep 2; done  # DNS can lag a few seconds
  if [ -n "$URL" ]; then echo "$URL" > logs/viewer.url; echo "public: $URL/"; else echo "tunnel URL not found, see logs/tunnel.log" >&2; exit 1; fi
fi

# watchdog: restarts the http server / tunnel if either dies (quick tunnels get a NEW url, written to logs/viewer.url)
if [ -z "${NO_TUNNEL:-}" ] && ! { [ -f logs/watchdog.pid ] && kill -0 "$(cat logs/watchdog.pid)" 2>/dev/null; }; then
  nohup scripts/watchdog.sh > logs/watchdog.log 2>&1 &
  echo $! > logs/watchdog.pid
fi
