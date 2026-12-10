#!/usr/bin/env bash
# 在「同一台 Colab L4」上切換要服務的模型。24 GB 塞不下兩個，所以一次只跑一個。
#
#   ./switch_model.sh inkling                   # 停掉現有伺服器，改跑 Inkling-2-Mini（本機 8098）
#   ./switch_model.sh qwen4                     # 停掉現有伺服器，改跑 Qwen4-35B-A3B（本機 8097）
#   ./switch_model.sh lamq                      # 改跑 Qwen4 LookAtMyQuant 3.5 GB flash split（本機 8099）
#   ./switch_model.sh lamq14                    # 改跑 Qwen4 LookAtMyQuant 14.7 GB（全在 VRAM，本機 8099）
#
# 前提：模型都已在 VM 的 /content 下載完成（setup_*.sh 各跑過一次），
#       且 tunnel.sh 已在跑（一條 SSH 同時轉發 8097/8098/8099）。
# 切換只換程序，不重下權重，實測 Qwen4 ready 65.3 s、Inkling ready 36.3 s。
# lamq 要先編譯 Triton kernel，第一次啟動明顯久於前兩者。
#
# colab exec 走 Jupyter WebSocket，偶發 "Connection was lost." 而整段沒執行。
# 所以 exec 會重試，且每次都以外部的 /v1/models 200 判定是否真的切成功。
set -euo pipefail

MODEL="${1:-}"
case "$MODEL" in
  qwen4)   PORT=8097; REMOTE_CMD="/content/start_seppia_qwen4.sh" ;;
  inkling) PORT=8098; REMOTE_CMD="/content/start_seppia_inkling.sh" ;;
  lamq)    PORT=8099; REMOTE_CMD="/content/start_lamq_qwen4.sh" ;;
  lamq14)  PORT=8099; REMOTE_CMD="MODEL_ROOT=/content/lamq-qwen4-14 MODEL_ID=shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.7GB LOG_FILE=/content/lamq-qwen4-14.log PID_FILE=/content/lamq-qwen4-14.pid /content/start_lamq_qwen4.sh" ;;
  *) echo "usage: $0 qwen4|inkling|lamq|lamq14" >&2; exit 2 ;;
esac

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COLAB_BIN="${COLAB_BIN:-/Users/yhsung/.local/bin/colab}"
SESSION="${SESSION:-qwen4}"
WAIT_SEC="${WAIT_SEC:-240}"
ATTEMPTS="${ATTEMPTS:-3}"
TMP_PY="$(mktemp "${TMPDIR:-/tmp}/switch-model.XXXXXX.py")"
trap 'rm -f "$TMP_PY"' EXIT

cat > "$TMP_PY" <<PY
import os, signal, subprocess, time
PATTERNS = ["seppia serve", "lamq serve"]
def pids():
    out = set()
    for pat in PATTERNS:
        out.update(subprocess.run(["pgrep","-f",pat], capture_output=True, text=True).stdout.split())
    return out
for pid in pids():
    try:
        os.killpg(os.getpgid(int(pid)), signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        try:
            os.kill(int(pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
deadline = time.time() + 20
while time.time() < deadline and pids():
    time.sleep(1)
for pid in pids():
    try:
        os.killpg(os.getpgid(int(pid)), signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
log = open("/content/switch-model.log","ab", buffering=0)
p = subprocess.Popen(["bash", "-c", """${REMOTE_CMD}"""], stdout=log, stderr=subprocess.STDOUT,
                     start_new_session=True, cwd="/content")
print("started:", p.pid)
PY

probe() {
  curl -fsS --max-time 5 "http://127.0.0.1:${PORT}/v1/models" 2>/dev/null
}

curl -fsS --max-time 5 "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1 && {
  printf '[switch] %s already serving on 127.0.0.1:%s\n' "$MODEL" "$PORT"
  exit 0
}

for attempt in $(seq 1 "$ATTEMPTS"); do
  printf '[switch] attempt %s/%s: exec on %s -> %s\n' "$attempt" "$ATTEMPTS" "$SESSION" "$REMOTE_CMD"
  # colab exec 自己的 --timeout 不一定砍得掉卡住的請求，外層再套硬性 alarm。
  perl -e 'alarm shift; exec @ARGV' 90 "$COLAB_BIN" exec -s "$SESSION" --timeout 60 -f "$TMP_PY" 2>&1 | grep -E 'started:|Error|error' | tail -2 || true

  deadline=$((SECONDS + WAIT_SEC))
  while [ "$SECONDS" -lt "$deadline" ]; do
    if probe >/dev/null; then
      printf '[switch] %s ready: http://127.0.0.1:%s/v1\n' "$MODEL" "$PORT"
      probe; echo
      exit 0
    fi
    sleep 5
  done
  printf '[switch] attempt %s timed out after %ss\n' "$attempt" "$WAIT_SEC" >&2
done

echo "[switch] gave up; check /content/seppia-*.log and /content/switch-model.log on the VM" >&2
exit 1
