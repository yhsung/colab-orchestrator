#!/usr/bin/env bash
set -euo pipefail

if [ -z "${HF_TOKEN:-}" ] && [ -f /tmp/.hf_token ]; then
  HF_TOKEN="$(cat /tmp/.hf_token)"
  export HF_TOKEN
  rm -f /tmp/.hf_token
fi

if [ -z "${LLAMA_API_KEY:-}" ] && [ -f /tmp/.llama_api_key ]; then
  LLAMA_API_KEY="$(cat /tmp/.llama_api_key)"
  export LLAMA_API_KEY
  rm -f /tmp/.llama_api_key
fi

export LLAMA_CACHE="/content/llama_cache"
export HF_HOME="/content/hf_cache"
mkdir -p "$LLAMA_CACHE" "$HF_HOME"

LLAMA_SERVER="$(cat /opt/llama.cpp/server_bin_path)"
LLAMA_DIR="$(cat /opt/llama.cpp/lib_dir_path)"
export LD_LIBRARY_PATH="${LLAMA_DIR}:${LD_LIBRARY_PATH:-}"

HF_REPO="${HF_REPO:-unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS}"
CTX_SIZE="${CTX_SIZE:-65536}"
ENABLE_MTP="${ENABLE_MTP:-0}"
MTP_N_MAX="${MTP_N_MAX:-3}"

MTP_ARGS=()
if [ "$ENABLE_MTP" = "1" ]; then
  if "$LLAMA_SERVER" --help | grep -q -- "--spec-type"; then
    MTP_ARGS=(--spec-type draft-mtp --spec-draft-n-max "$MTP_N_MAX")
  else
    echo "[serve] --spec-type not supported in this build, skipping MTP"
  fi
fi

AUTH_ARGS=()
if [ -n "${LLAMA_API_KEY:-}" ]; then
  AUTH_ARGS=(--api-key "$LLAMA_API_KEY")
fi

EXTRA_ARGS=()
if [ -n "${EXTRA_LLAMA_ARGS:-}" ]; then
  read -r -a EXTRA_ARGS <<< "$EXTRA_LLAMA_ARGS"
fi

echo "[serve] Launching llama-server (repo=${HF_REPO}, ctx=${CTX_SIZE}, mtp=${ENABLE_MTP}, auth=${LLAMA_API_KEY:+enabled})..." > /content/llama-server.log
"$LLAMA_SERVER" \
  -hf "$HF_REPO" \
  --alias "Qwen/Qwen4-35B-A3B" \
  --host 127.0.0.1 \
  --port 30000 \
  -ngl 99 \
  -c "$CTX_SIZE" \
  -np 1 \
  -fa on \
  -ctk q8_0 \
  -ctv q8_0 \
  --jinja \
  --temp 1.0 \
  --top-p 0.95 \
  --top-k 20 \
  --min-p 0.0 \
  "${AUTH_ARGS[@]}" \
  "${MTP_ARGS[@]}" \
  "${EXTRA_ARGS[@]}" >> /content/llama-server.log 2>&1 &

SERVER_PID=$!
echo "$SERVER_PID" > /content/llama-server.pid
echo "[serve] PID=$SERVER_PID" >> /content/llama-server.log
wait "$SERVER_PID"
