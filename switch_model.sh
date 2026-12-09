#!/usr/bin/env bash
# 在「同一台 Colab L4」上切換要服務的模型。24 GB 塞不下兩個，所以一次只跑一個。
#
#   ./switch_model.sh inkling     # 停掉現有伺服器，改跑 Inkling-2-Mini（本機 8098）
#   ./switch_model.sh qwen4       # 停掉現有伺服器，改跑 Qwen4-35B-A3B（本機 8097）
#
# 前提：兩個模型都已在 VM 的 /content 下載完成（setup_seppia_*.sh 各跑過一次），
#       且 tunnel.sh 已在跑（一條 SSH 同時轉發 8097→30000、8098→30001）。
# 切換只換程序，不重下權重，約 1 分鐘。
set -euo pipefail

MODEL="${1:-}"
case "$MODEL" in
  qwen4)   PORT=8097; REMOTE_SCRIPT="/content/start_seppia_qwen4.sh" ;;
  inkling) PORT=8098; REMOTE_SCRIPT="/content/start_seppia_inkling.sh" ;;
  *) echo "usage: $0 qwen4|inkling" >&2; exit 2 ;;
esac

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COLAB_BIN="${COLAB_BIN:-/Users/yhsung/.local/bin/colab}"
SESSION="${SESSION:-qwen4}"
WAIT_SEC="${WAIT_SEC:-240}"
TMP_PY="$(mktemp "${TMPDIR:-/tmp}/switch-model.XXXXXX.py")"
trap 'rm -f "$TMP_PY"' EXIT

cat > "$TMP_PY" <<PY
import os, signal, subprocess, time
running = subprocess.run(["pgrep","-f","seppia serve"], capture_output=True, text=True).stdout.split()
for pid in running:
    try:
        os.killpg(os.getpgid(int(pid)), signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        try:
            os.kill(int(pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
deadline = time.time() + 20
while time.time() < deadline and subprocess.run(["pgrep","-f","seppia serve"], capture_output=True).returncode == 0:
    time.sleep(1)
left = subprocess.run(["pgrep","-f","seppia serve"], capture_output=True, text=True).stdout.split()
for pid in left:
    try:
        os.killpg(os.getpgid(int(pid)), signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
log = open("/content/switch-model.log","ab", buffering=0)
p = subprocess.Popen(["bash", "${REMOTE_SCRIPT}"], stdout=log, stderr=subprocess.STDOUT,
                     start_new_session=True, cwd="/content")
print("stopped:", len(running), "still_alive:", len(left), "started:", p.pid)
PY

# colab exec 自己的 --timeout 不一定砍得掉卡住的請求，外層再套硬性 alarm。
perl -e 'alarm shift; exec @ARGV' 90 "$COLAB_BIN" exec -s "$SESSION" --timeout 60 -f "$TMP_PY" 2>&1 | tail -3

printf '[switch] waiting for %s on 127.0.0.1:%s (max %ss)\n' "$MODEL" "$PORT" "$WAIT_SEC"
deadline=$((SECONDS + WAIT_SEC))
while [ "$SECONDS" -lt "$deadline" ]; do
  if curl -fsS --max-time 5 "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    printf '[switch] %s ready: http://127.0.0.1:%s/v1\n' "$MODEL" "$PORT"
    curl -sS --max-time 5 "http://127.0.0.1:${PORT}/v1/models"
    echo
    exit 0
  fi
  sleep 5
done

echo "[switch] timed out; check /content/seppia-*.log on the VM" >&2
exit 1
