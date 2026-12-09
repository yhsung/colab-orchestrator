#!/usr/bin/env bash
# 在 Colab VM 上安裝 Seppia v0.5.0 並下載 Inkling-2-Mini（20.2 GB safetensors）。
#
# Seppia 原生支援 Inkling-2-Mini（sm89、1M ctx）。官方建議：
#   1M   + Hybrid DSpark : --drafter hybrid --quant kv=seal2,dense=int8,vision=int8 --ctx 1048576  (22.4 GiB)
#   512K + plain decode  : --drafter none   --quant kv=seal2,dense=int8             --ctx 524288   (19.5 GiB)
#
# 本腳本只做「裝引擎 + 抓權重」，不啟動伺服器。
# 完成訊號：寫出 /content/inkling-setup.rc（0 表示成功），供外部只等檔案出現。
set -euo pipefail

VERSION="v0.5.0"
ARCHIVE_URL="https://github.com/sfumato-ai/seppia/releases/download/${VERSION}/seppia-linux-x86_64.tar.gz"
ARCHIVE_SHA256="3106eb3d02ef6186514647e54aad433bde6ea62e775c91cc942f02b8b882d8a1"
INSTALL_DIR="${SEPP_INSTALL_DIR:-/opt/seppia}"
MODEL_ROOT="${MODEL_ROOT:-/content/Inkling-2-Mini}"
RC_FILE="${RC_FILE:-/content/inkling-setup.rc}"

finish() {
  local rc=$?
  echo "$rc" > "$RC_FILE"
  exit "$rc"
}
trap finish EXIT

for tool in curl sha256sum tar find grep python nvidia-smi; do
  command -v "$tool" >/dev/null 2>&1 || { echo "[setup] missing required command: $tool" >&2; exit 1; }
done
[ "$(uname -m)" = "x86_64" ] || { echo "[setup] Seppia ${VERSION} binary requires x86_64" >&2; exit 1; }

if ! command -v hf >/dev/null 2>&1; then
  echo '[setup] Installing Hugging Face CLI...'
  python -m pip install -q -U huggingface_hub
fi
command -v hf >/dev/null 2>&1 || { echo '[setup] hf CLI unavailable after huggingface_hub install' >&2; exit 1; }

GPU_INFO="$(nvidia-smi --query-gpu=compute_cap,driver_version,name,memory.total --format=csv,noheader,nounits | head -n 1)"
GPU_COMPUTE_CAP="$(cut -d',' -f1 <<< "$GPU_INFO" | tr -d '[:space:]')"
GPU_DRIVER_VERSION="$(cut -d',' -f2 <<< "$GPU_INFO" | tr -d '[:space:]')"
GPU_NAME="$(cut -d',' -f3 <<< "$GPU_INFO" | sed 's/^ *//')"
GPU_MEMORY_MIB="$(cut -d',' -f4 <<< "$GPU_INFO" | tr -d '[:space:]')"
case "$GPU_COMPUTE_CAP" in
  8.6|8.9|12.0) ;;
  *)
    echo "[setup] unsupported compute_cap=$GPU_COMPUTE_CAP ($GPU_NAME); Seppia ${VERSION} supports sm_86, sm_89, sm_120" >&2
    exit 1
    ;;
esac
DRIVER_MAJOR="${GPU_DRIVER_VERSION%%.*}"
if [[ ! "$DRIVER_MAJOR" =~ ^[0-9]+$ ]] || [ "$DRIVER_MAJOR" -lt 525 ]; then
  echo "[setup] Seppia CUDA 12.8 bundle requires NVIDIA driver major 525 or newer; detected $GPU_DRIVER_VERSION" >&2
  exit 1
fi
printf '[setup] GPU=%s compute_cap=%s driver=%s memory_mib=%s\n' \
  "$GPU_NAME" "$GPU_COMPUTE_CAP" "$GPU_DRIVER_VERSION" "$GPU_MEMORY_MIB"

WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/seppia-inkling.XXXXXX")"
trap 'rm -rf "$WORK_DIR"; finish' EXIT
ARCHIVE="$WORK_DIR/seppia-linux-x86_64.tar.gz"

printf '[setup] Downloading Seppia %s...\n' "$VERSION"
curl -fsSL "$ARCHIVE_URL" -o "$ARCHIVE"
printf '%s  %s\n' "$ARCHIVE_SHA256" "$ARCHIVE" | sha256sum -c -

mkdir -p "$INSTALL_DIR"
tar -xzf "$ARCHIVE" -C "$INSTALL_DIR"
SEPP_BIN="$(find "$INSTALL_DIR" -type f -name seppia -perm -u+x -print -quit)"
[ -n "$SEPP_BIN" ] || { echo "[setup] seppia executable not found after extraction" >&2; exit 1; }
printf '%s\n' "$SEPP_BIN" > "$INSTALL_DIR/server_bin_path"

VERSION_OUTPUT="$("$SEPP_BIN" --version)"
[[ "$VERSION_OUTPUT" == *"${VERSION}"* ]] || {
  echo "[setup] expected Seppia ${VERSION}; got: $VERSION_OUTPUT" >&2
  exit 1
}
HELP_OUTPUT="$("$SEPP_BIN" serve --help 2>&1)"
for flag in --drafter --drafter-path --quant --vram-budget --ctx --host --port --model-id; do
  grep -Fq -- "$flag" <<< "$HELP_OUTPUT" || {
    echo "[setup] Seppia ${VERSION} is missing required flag: $flag" >&2
    exit 1
  }
done

mkdir -p "$MODEL_ROOT" /content/hf_cache
export HF_HOME="/content/hf_cache"
if [ -z "${HF_TOKEN:-}" ] && [ -f /tmp/.hf_token ]; then
  HF_TOKEN="$(cat /tmp/.hf_token)"
  export HF_TOKEN
  rm -f /tmp/.hf_token
fi

printf '[setup] Downloading thinkingmachines/Inkling-2-Mini (about 20.2 GB)...\n'
hf download thinkingmachines/Inkling-2-Mini --local-dir "$MODEL_ROOT"

[ -f "$MODEL_ROOT/config.json" ] || { echo '[setup] missing config.json after download' >&2; exit 1; }
[ -f "$MODEL_ROOT/model.safetensors.index.json" ] || { echo '[setup] missing safetensors index after download' >&2; exit 1; }
[ -f "$MODEL_ROOT/mtp.safetensors" ] || { echo '[setup] missing mtp.safetensors after download' >&2; exit 1; }
find "$MODEL_ROOT" -maxdepth 1 -type f -name '*.safetensors' -size +1G -print -quit | grep -q . || {
  echo '[setup] no multi-GB safetensors weight file after download' >&2
  exit 1
}

printf '[setup] model_root=%s\n' "$MODEL_ROOT"
printf '[setup] %s installed at %s\n' "$VERSION" "$SEPP_BIN"
