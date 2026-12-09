#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

MODEL_DIR="$TMP/model"
DRAFT_DIR="$TMP/draft"
LOG_FILE="$TMP/seppia-server.log"
PID_FILE="$TMP/seppia-server.pid"
mkdir -p "$MODEL_DIR/UD-IQ4_XS" "$DRAFT_DIR"
touch "$DRAFT_DIR/config.json"
touch "$DRAFT_DIR/draft.safetensors"
touch "$MODEL_DIR/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
touch "$MODEL_DIR/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"

cat > "$TMP/seppia" <<'STUB'
#!/usr/bin/env bash
printf '%s\n' "$@" > "$CAPTURE"
STUB
chmod +x "$TMP/seppia"

CAPTURE="$TMP/args" SEPP_BIN="$TMP/seppia" MODEL_DIR="$MODEL_DIR" DRAFT_DIR="$DRAFT_DIR" LOG_FILE="$LOG_FILE" PID_FILE="$PID_FILE" \
  bash "$ROOT/start_seppia_qwen4.sh"

for _ in $(seq 1 20); do
  [ -e "$TMP/args" ] && break
  sleep 0.05
done
test -e "$LOG_FILE"
test -s "$PID_FILE"

cat > "$TMP/expected" <<EOF
serve
$MODEL_DIR/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
--drafter
dflash2
--drafter-path
$DRAFT_DIR
--model-id
Qwen/Qwen4-35B-A3B
--quant
kv=seal2
--embed-host
--vram-budget
22gb
--ctx
524288
--host
127.0.0.1
--port
30000
EOF
cmp "$TMP/expected" "$TMP/args"

rm "$MODEL_DIR/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf" "$TMP/args" "$LOG_FILE" "$PID_FILE"
if CAPTURE="$TMP/args" SEPP_BIN="$TMP/seppia" MODEL_DIR="$MODEL_DIR" DRAFT_DIR="$DRAFT_DIR" LOG_FILE="$LOG_FILE" PID_FILE="$PID_FILE" \
  bash "$ROOT/start_seppia_qwen4.sh" >"$TMP/error" 2>&1; then
  echo "expected missing-shard failure" >&2
  exit 1
fi
grep -q 'missing PLE shard' "$TMP/error"
test ! -e "$TMP/args"

echo "Seppia launcher contract: PASS"
