#!/usr/bin/env bash
# Start, stop or check the EQ call service.
#   ./service.sh start | stop | restart | status
#
# Two processes:
#   relay.py  on :8000 (what the load balancer reaches): the relay websocket for relay calls, and
#             a pass-through for everything else to serve.py
#   serve.py  on :8002 (local only): sign-in, call pages, keys, the attempt log
#
# Both are found by the port they listen on, never by a name pattern, so this script can't
# match the shell running it.
set -euo pipefail
cd "$(dirname "$0")"
PORT=${PORT:-8000}
UPSTREAM=${UPSTREAM:-8002}
RELAY_PY=${RELAY_PY:-$HOME/cekura-bench/.venv/bin/python}   # has aiohttp, numpy, daily-python
LOG=service-data/server.log
RLOG=service-data/relay.log

pid() { ss -ltnpH "sport = :$1" | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2; }

wait_for() { for _ in $(seq 1 20); do sleep 0.5; [ -n "$(pid "$1")" ] && return 0; done; return 1; }

start() {
  mkdir -p service-data
  if [ -z "$(pid "$UPSTREAM")" ]; then
    setsid nohup python3 serve.py run --host 127.0.0.1 --port "$UPSTREAM" >> "$LOG" 2>&1 < /dev/null &
    wait_for "$UPSTREAM" || { echo "serve.py failed to start; see $LOG"; tail -5 "$LOG"; exit 1; }
  fi
  echo "serve.py running (pid $(pid "$UPSTREAM")) on 127.0.0.1:$UPSTREAM; log: $LOG"
  if [ -z "$(pid "$PORT")" ]; then
    setsid nohup "$RELAY_PY" relay.py --port "$PORT" --upstream "$UPSTREAM" >> "$RLOG" 2>&1 < /dev/null &
    wait_for "$PORT" || { echo "relay.py failed to start; see $RLOG"; tail -5 "$RLOG"; exit 1; }
  fi
  echo "relay.py running (pid $(pid "$PORT")) on :$PORT; log: $RLOG"
}

stop_port() {
  local p; p=$(pid "$1")
  if [ -z "$p" ]; then echo ":$1 not running"; return; fi
  kill "$p"; for _ in $(seq 1 10); do sleep 0.3; [ -z "$(pid "$1")" ] && break; done
  echo "stopped :$1 (pid $p)"
}

status() {
  for p in "$PORT" "$UPSTREAM"; do
    if [ -n "$(pid "$p")" ]; then echo ":$p running (pid $(pid "$p"))"; else echo ":$p not running"; fi
  done
}

case "${1:-status}" in
  start) start ;;
  stop) stop_port "$PORT"; stop_port "$UPSTREAM" ;;
  restart) stop_port "$PORT"; stop_port "$UPSTREAM"; start ;;
  status) status ;;
  *) echo "usage: $0 start|stop|restart|status"; exit 2 ;;
esac
