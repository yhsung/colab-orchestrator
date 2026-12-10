#!/usr/bin/env bash
# 在 Colab VM 上以 LookAtMyQuant（lamq）CUDA runtime 啟動 Qwen4-35B-A3B，
# 監聽 127.0.0.1:30002（本機 tunnel 對應 8099）。預設服務 3.5 GB flash split；
# 要換 14.7 GB 版：MODEL_ROOT=/content/lamq-qwen4-14 MODEL_ID=…14.7GB（見 switch_model.sh 的 lamq14）。
#
# 這是「熱 expert 在記憶體、cold expert 與 n-gram 表從磁碟串流」的格式，
# 所以參數重點不是 VRAM，而是減少磁碟讀取：
#   ROUTER_MODE=fast    cold flash reads 59.3 MB/token（stock 是 141 MB/token）
#   PLE_RAM_MB=8000     把 6.71 GB 的 n-gram 表整份釘在主機 RAM，免每次查表都讀碟
#
# 想換回 accuracy 較高的 stock：ROUTER_MODE=stock（85.17% vs 74.90%）
set -euo pipefail

VENV_DIR="${LAMQ_VENV:-/content/lamq-venv}"
LAMQ_BIN="${LAMQ_BIN:-$VENV_DIR/bin/lamq}"
MODEL_ROOT="${MODEL_ROOT:-/content/lamq-qwen4}"
PORT="${PORT:-30002}"
CTX_SIZE="${CTX_SIZE:-131072}"
MAX_TOKENS="${MAX_TOKENS:-8192}"
ROUTER_MODE="${ROUTER_MODE:-stock}"
PLE_RAM_MB="${PLE_RAM_MB:-8000}"
REASONING_EFFORT="${REASONING_EFFORT:-low}"
MODEL_ID="${MODEL_ID:-shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB}"
PROMPT_CACHE="${PROMPT_CACHE:-4}"
# Qwen4 的 prefill 一次吃多少 token；0 = 整段一次算完（VRAM 夠時最快）
PREFILL_CHUNK="${PREFILL_CHUNK:-512}"
LOG_FILE="${LOG_FILE:-/content/lamq-qwen4.log}"
PID_FILE="${PID_FILE:-/content/lamq-qwen4.pid}"

[ -x "$LAMQ_BIN" ] || { echo "[serve] lamq not found: $LAMQ_BIN" >&2; exit 1; }
# torch 的 CUDA 擴充會用 PATH 找 ninja；沒有它 FWHT 會退回較慢的 Triton 實作。
export PATH="$VENV_DIR/bin:$PATH"
[ -d "$MODEL_ROOT" ] || { echo "[serve] missing model directory: $MODEL_ROOT" >&2; exit 1; }
[ -f "$MODEL_ROOT/manifest.json" ] || { echo "[serve] missing manifest.json under $MODEL_ROOT" >&2; exit 1; }
[ -f "$MODEL_ROOT/ple_ngram.bin" ] || { echo "[serve] missing ple_ngram.bin under $MODEL_ROOT" >&2; exit 1; }

mkdir -p "$(dirname "$LOG_FILE")" "$(dirname "$PID_FILE")"
: > "$LOG_FILE"

printf '[serve] Starting %s (ctx=%s, router=%s, ple_ram=%sMB, port=%s)\n' \
  "$MODEL_ID" "$CTX_SIZE" "$ROUTER_MODE" "$PLE_RAM_MB" "$PORT"

nohup "$LAMQ_BIN" serve "$MODEL_ROOT" \
  --device cuda \
  --model-id "$MODEL_ID" \
  --port "$PORT" \
  --host 127.0.0.1 \
  --context "$CTX_SIZE" \
  --max-tokens "$MAX_TOKENS" \
  --reasoning-effort "$REASONING_EFFORT" \
  --router-mode "$ROUTER_MODE" \
  --ple-ram-mb "$PLE_RAM_MB" \
  --prefill-chunk "$PREFILL_CHUNK" \
  --prompt-cache "$PROMPT_CACHE" >> "$LOG_FILE" 2>&1 &
SERVER_PID=$!
echo "$SERVER_PID" > "$PID_FILE"
printf '[serve] PID=%s log=%s\n' "$SERVER_PID" "$LOG_FILE"
