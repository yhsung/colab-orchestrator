#!/usr/bin/env bash
# 在 Colab VM 上啟動 Seppia 服務 Inkling-2-Mini。
#
# 預設 512K context、純解碼（官方標示 19.5 GiB VRAM），L4 24 GB 留約 4 GiB 餘裕。
# 想換 1M + Hybrid DSpark（22.4 GiB）：DRAFTER=hybrid CTX_SIZE=1048576
#
# 注意：Inkling 走 safetensors 目錄（不是 GGUF），所以傳的是 MODEL_ROOT 而非單一檔案。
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
MODEL_ROOT="${MODEL_ROOT:-/content/Inkling-2-Mini}"
CTX_SIZE="${CTX_SIZE:-524288}"
KV_TYPE="${KV_TYPE:-seal2}"
DENSE_TYPE="${DENSE_TYPE:-int8}"
DRAFTER="${DRAFTER:-none}"
MODEL_ID="${MODEL_ID:-thinkingmachines/Inkling-2-Mini}"
PORT="${PORT:-30001}"
LOG_FILE="${LOG_FILE:-/content/seppia-inkling.log}"
PID_FILE="${PID_FILE:-/content/seppia-inkling.pid}"

[ -x "$SEPP_BIN" ] || { echo "[serve] Seppia executable not found: $SEPP_BIN" >&2; exit 1; }
[ -d "$MODEL_ROOT" ] || { echo "[serve] missing model directory: $MODEL_ROOT" >&2; exit 1; }
[ -f "$MODEL_ROOT/config.json" ] || { echo "[serve] missing config.json under $MODEL_ROOT" >&2; exit 1; }
[ -f "$MODEL_ROOT/model.safetensors.index.json" ] || {
  echo "[serve] missing model.safetensors.index.json under $MODEL_ROOT" >&2
  exit 1
}

QUANT="kv=$KV_TYPE,dense=$DENSE_TYPE"
case "$DRAFTER" in
  hybrid) QUANT="$QUANT,vision=int8" ;;   # 官方 1M + Hybrid DSpark 的建議組合
esac

printf '[serve] Starting Inkling-2-Mini (ctx=%s, quant=%s, drafter=%s, port=%s)\n' \
  "$CTX_SIZE" "$QUANT" "$DRAFTER" "$PORT"
mkdir -p "$(dirname "$LOG_FILE")" "$(dirname "$PID_FILE")"
: > "$LOG_FILE"

DRAFTER_ARGS=(--drafter "$DRAFTER")
nohup "$SEPP_BIN" serve "$MODEL_ROOT" \
  "${DRAFTER_ARGS[@]}" \
  --model-id "$MODEL_ID" \
  --quant "$QUANT" \
  --ctx "$CTX_SIZE" \
  --host 127.0.0.1 \
  --port "$PORT" >> "$LOG_FILE" 2>&1 &
SERVER_PID=$!
echo "$SERVER_PID" > "$PID_FILE"
printf '[serve] PID=%s log=%s\n' "$SERVER_PID" "$LOG_FILE"
