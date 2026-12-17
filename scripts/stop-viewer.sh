#!/usr/bin/env bash
# Stop the viewer web server and the cloudflared tunnel started by start-viewer.sh.
cd "$(dirname "$0")/.."
for n in watchdog tunnel viewer; do
  if [ -f "logs/$n.pid" ]; then
    kill "$(cat "logs/$n.pid")" 2>/dev/null && echo "stopped $n" || echo "$n was not running"
    rm -f "logs/$n.pid"
  fi
done
rm -f logs/viewer.url logs/viewer.port
