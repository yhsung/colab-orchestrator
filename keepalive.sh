#!/usr/bin/env bash
set -euo pipefail

# Colab kernel heartbeat. Colab recycles a VM whose Jupyter kernel stays idle
# (~20 min). `colab exec` is the only channel that counts as kernel activity,
# but its own --timeout does not always kill a stuck request, and a blocked
# request parks this loop forever. So every ping gets a hard alarm.
#
# Never poll the kernel with a long-running remote loop instead: the kernel is
# single-threaded, so one blocking cell queues every later `colab exec` behind it.

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COLAB_BIN="${COLAB_BIN:-/Users/yhsung/.local/bin/colab}"
SESSION="${SESSION:-qwen4}"
INTERVAL_SEC="${INTERVAL_SEC:-180}"
MAX_MINUTES="${MAX_MINUTES:-60}"
PING_TIMEOUT="${PING_TIMEOUT:-45}"
FAIL_LIMIT="${FAIL_LIMIT:-5}"
LOG_FILE="${DIR}/keepalive.log"
PID_FILE="${DIR}/keepalive.pid"
PROBE_FILE="${DIR}/.keepalive_probe.py"

printf 'print("keepalive")\n' > "$PROBE_FILE"

echo $$ > "$PID_FILE"
trap 'rm -f "$PID_FILE" "$PROBE_FILE"' EXIT

log() { echo "[$(date '+%F %T')] $*" >> "$LOG_FILE"; }

log "Keepalive started (pid=$$, session=$SESSION, interval=${INTERVAL_SEC}s, max=${MAX_MINUTES}m, ping_timeout=${PING_TIMEOUT}s, fail_limit=${FAIL_LIMIT})"

# Hard timeout. macOS has no coreutils `timeout`; the alarm survives exec and
# kills the child, so a wedged `colab exec` cannot hang the loop.
hard_run() {
  local secs="$1"; shift
  perl -e 'alarm shift; exec @ARGV' "$secs" "$@"
}

FAILS=0
START_TS=$(date +%s)
MAX_SEC=$((MAX_MINUTES * 60))

while true; do
  NOW_TS=$(date +%s)
  if [ $((NOW_TS - START_TS)) -ge "$MAX_SEC" ]; then
    log "Reached MAX_MINUTES=$MAX_MINUTES, exiting."
    break
  fi

  if hard_run "$PING_TIMEOUT" "$COLAB_BIN" exec -s "$SESSION" --timeout 20 -f "$PROBE_FILE" >/dev/null 2>&1; then
    FAILS=0
    log "ping OK"
  else
    FAILS=$((FAILS + 1))
    log "ping FAILED ($FAILS/$FAIL_LIMIT; hard timeout ${PING_TIMEOUT}s)"
    if [ "$FAILS" -ge "$FAIL_LIMIT" ]; then
      log "$FAIL_LIMIT consecutive failures, exiting."
      break
    fi
  fi
  sleep "$INTERVAL_SEC"
done
