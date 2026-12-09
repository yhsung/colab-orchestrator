#!/usr/bin/env bash
set -euo pipefail

INSTALL_DIR="${SEPP_INSTALL_DIR:-/opt/seppia}"
SEPP_BIN="${SEPP_BIN:-}"
if [ -z "$SEPP_BIN" ]; then
  if [ -f "$INSTALL_DIR/server_bin_path" ]; then
    IFS= read -r SEPP_BIN < "$INSTALL_DIR/server_bin_path"
  else
    SEPP_BIN="$INSTALL_DIR/seppia"
  fi
fi
MODEL_ROOT="${MODEL_ROOT:-${MODEL_DIR:-/content/Qwen4-35B-A3B}}"
DRAFT_DIR="${DRAFT_DIR:-/content/Qwen4-35B-A3B/DFlash2}"
CTX_SIZE="${CTX_SIZE:-524288}"
KV_TYPE="${KV_TYPE:-seal2}"
VRAM_BUDGET="${VRAM_BUDGET:-22gb}"
PORT="${PORT:-30000}"
LOG_FILE="${LOG_FILE:-/content/seppia-server.log}"
PID_FILE="${PID_FILE:-/content/seppia-server.pid}"
MODEL_FILE="$(find "$MODEL_ROOT" -type f -name 'Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf' -print -quit)"
PLE_FILE="$(find "$MODEL_ROOT" -type f -name 'Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf' -print -quit)"

[ -x "$SEPP_BIN" ] || { echo "[serve] Seppia executable not found: $SEPP_BIN" >&2; exit 1; }
[ -n "$MODEL_FILE" ] || { echo "[serve] missing model shard: UD-IQ4_XS-00001-of-00002.gguf under $MODEL_ROOT" >&2; exit 1; }
[ -n "$PLE_FILE" ] || { echo "[serve] missing PLE shard: UD-IQ4_XS-00002-of-00002.gguf under $MODEL_ROOT" >&2; exit 1; }
[ -f "$DRAFT_DIR/config.json" ] || { echo "[serve] missing DFlash2 config: $DRAFT_DIR/config.json" >&2; exit 1; }
find "$DRAFT_DIR" -maxdepth 1 -type f -name '*.safetensors' -print -quit | grep -q . || {
  echo "[serve] missing DFlash2 safetensors checkpoint under $DRAFT_DIR" >&2
  exit 1
}

printf '[serve] Starting Qwen4 (ctx=%s, kv=%s, budget=%s, port=%s)\n' \
  "$CTX_SIZE" "$KV_TYPE" "$VRAM_BUDGET" "$PORT"
mkdir -p "$(dirname "$LOG_FILE")" "$(dirname "$PID_FILE")"
: > "$LOG_FILE"
nohup "$SEPP_BIN" serve "$MODEL_FILE" \
  --drafter dflash2 \
  --drafter-path "$DRAFT_DIR" \
  --model-id Qwen/Qwen4-35B-A3B \
  --quant "kv=$KV_TYPE" \
  --embed-host \
  --vram-budget "$VRAM_BUDGET" \
  --ctx "$CTX_SIZE" \
  --host 127.0.0.1 \
  --port "$PORT" >> "$LOG_FILE" 2>&1 &
SERVER_PID=$!
echo "$SERVER_PID" > "$PID_FILE"
printf '[serve] PID=%s log=%s\n' "$SERVER_PID" "$LOG_FILE"
