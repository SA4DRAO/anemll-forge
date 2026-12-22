#!/usr/bin/env bash
# start | stop | restart | status | log for scripts/muse_server.py (like scripts/qwen38_server.sh for Qwen).
# Environment:
#   MUSE_OUT      build directory (default: the 3-bit build with context entries up to 128K)
#   PY            Python with the inference environment (default: .venv/bin/python of this checkout)
#   PORT          listen port (default: 8772);  BIND_HOST  listen address (default: 127.0.0.1)
#   CTX           context (default: 131072, all on the Neural Engine)
#   LOG, PIDFILE  default: ~/.anemll-forge/muse_server.log and .pid
#   PROMPT_DISK_DIR, OTEL_EXPORTER_OTLP_ENDPOINT, CORS_ORIGINS: passed through (see muse_server.py)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
STATE="${ANEMLL_FORGE_STATE:-$HOME/.anemll-forge}"
mkdir -p "$STATE"
export MUSE_OUT="${MUSE_OUT:-/Volumes/MacOS External Drive/muse-models/coreai-gptq3v2-long}"
PY="${PY:-$ROOT/.venv/bin/python}"
PORT="${PORT:-8772}"
BIND_HOST="${BIND_HOST:-127.0.0.1}"
CTX="${CTX:-131072}"
LOG="${LOG:-$STATE/muse_server.log}"
PIDFILE="${PIDFILE:-$STATE/muse_server.pid}"

running() { [[ -s "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; }

start() {
  if running; then echo "already running (pid $(cat "$PIDFILE")) on port $PORT"; return 0; fi
  if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then echo "port $PORT is in use"; return 1; fi
  [[ -s "$LOG" ]] && mv -f "$LOG" "$LOG.prev"
  echo "starting (log $LOG; a first start after a compiler restart compiles for about 20 minutes)"
  nohup "$PY" -u "$ROOT/scripts/muse_server.py" --host "$BIND_HOST" --port "$PORT" --ctx "$CTX" > "$LOG" 2>&1 &
  echo $! > "$PIDFILE"
  while ! grep -q "serving OpenAI API" "$LOG" 2>/dev/null; do
    running || { echo "failed to start:"; tail -20 "$LOG"; return 1; }
    sleep 2
  done
  grep -E "loaded|serving" "$LOG" | tail -2
}

stop() {
  if running; then kill "$(cat "$PIDFILE")"; sleep 2; running && kill -9 "$(cat "$PIDFILE")" || true; echo stopped
  else echo "not running"; fi
  rm -f "$PIDFILE"
}

case "${1:-status}" in
  start) start ;;
  stop) stop ;;
  restart) stop; start ;;
  status) if running; then echo "running (pid $(cat "$PIDFILE")) on port $PORT"; else echo "not running"; fi ;;
  log) tail -f "$LOG" ;;
  *) echo "usage: $0 start|stop|restart|status|log" >&2; exit 2 ;;
esac
