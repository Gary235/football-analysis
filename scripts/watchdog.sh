#!/usr/bin/env bash
# Keeps the public viewer alive: restarts http.server and the cloudflared quick tunnel when they die.
cd "$(dirname "$0")/.."
PY=.venv/bin/python; [ -x "$PY" ] || PY=python3
alive(){ [ -f "logs/$1.pid" ] && kill -0 "$(cat "logs/$1.pid")" 2>/dev/null; }
fails=0
sleep 90  # grace period: new quick-tunnel DNS can lag
while sleep 20; do
  [ -f logs/viewer.port ] || exit 0          # stopped by stop-viewer.sh
  PORT=$(cat logs/viewer.port)
  if ! alive viewer; then
    echo "$(date -Is) restarting http.server"
    nohup "$PY" -m footballvision serve --mode public --port "$PORT" >> logs/viewer.log 2>&1 &
    echo $! > logs/viewer.pid
  fi
  # curl exit 6 = the new quick-tunnel name does not resolve YET (DNS propagation/negative caching can take minutes); that is not a
  # dead tunnel, and restarting would only produce another unresolvable name (seen 2026-12-17: a restart every ~2.5 min, forever)
  rc=0; curl -fsS -m 10 -o /dev/null "$(cat logs/viewer.url 2>/dev/null || echo http://127.0.0.1:$PORT)/" || rc=$?
  if [ "$rc" -eq 0 ]; then fails=0; elif [ "$rc" -ne 6 ]; then fails=$((fails+1)); fi
  if ! alive tunnel || [ "$fails" -ge 6 ]; then  # dead process, or 3 failed probes in a row (~2 min)
    fails=0
    echo "$(date -Is) tunnel down, restarting"
    alive tunnel && kill "$(cat logs/tunnel.pid)" 2>/dev/null
    nohup /usr/local/bin/cloudflared tunnel --no-autoupdate --url "http://localhost:$PORT" > logs/tunnel.log 2>&1 &
    echo $! > logs/tunnel.pid
    for _ in $(seq 1 40); do
      URL=$(grep -aoE 'https://[a-z0-9-]+\.trycloudflare\.com' logs/tunnel.log | head -1)
      [ -n "$URL" ] && break; sleep 1
    done
    [ -n "$URL" ] && echo "$URL" > logs/viewer.url && echo "$(date -Is) new url $URL"
    sleep 15
  fi
done
