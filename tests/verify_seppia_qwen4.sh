#!/usr/bin/env bash
set -euo pipefail

BASE_URL="${SEPPIA_BASE_URL:-http://127.0.0.1:30000}"
MODEL_ID="${SEPPIA_MODEL_ID:-Qwen/Qwen4-35B-A3B}"
LOG_FILE="${SEPPIA_LOG_FILE:-/content/seppia-server.log}"

nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total,memory.used --format=csv

echo '[verify] Waiting for /v1/models...'
MODELS=""
for _ in $(seq 1 60); do
  if MODELS="$(curl -fsS "$BASE_URL/v1/models" 2>/dev/null)"; then
    break
  fi
  sleep 5
done
[ -n "$MODELS" ] || { echo '[verify] /v1/models did not become ready' >&2; tail -n 200 "$LOG_FILE" >&2 || true; exit 1; }
printf '%s\n' "$MODELS"
grep -Fq "$MODEL_ID" <<< "$MODELS" || { echo "[verify] model id missing: $MODEL_ID" >&2; exit 1; }

cat > /tmp/seppia-request.json <<EOF
{"model":"$MODEL_ID","messages":[{"role":"user","content":"Reply exactly with SEPPIA_L4_OK."}],"temperature":0,"max_tokens":32}
EOF

echo '[verify] Warm-up request...'
curl -fsS --max-time 180 "$BASE_URL/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  --data-binary @/tmp/seppia-request.json > /tmp/seppia-warmup.json
cat /tmp/seppia-warmup.json

nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv

echo '[verify] Server log tail:'
tail -n 80 "$LOG_FILE" 2>/dev/null || true
rm -f /tmp/seppia-request.json /tmp/seppia-warmup.json
