#!/usr/bin/env bash
set -euo pipefail

VERSION="v0.5.0"
ARCHIVE_URL="https://github.com/sfumato-ai/seppia/releases/download/${VERSION}/seppia-linux-x86_64.tar.gz"
ARCHIVE_SHA256="3106eb3d02ef6186514647e54aad433bde6ea62e775c91cc942f02b8b882d8a1"
INSTALL_DIR="${SEPP_INSTALL_DIR:-/opt/seppia}"

for tool in curl sha256sum tar find grep python nvidia-smi; do
  command -v "$tool" >/dev/null 2>&1 || { echo "[setup] missing required command: $tool" >&2; exit 1; }
done
[ "$(uname -m)" = "x86_64" ] || { echo "[setup] Seppia v0.5.0 binary requires x86_64" >&2; exit 1; }

if ! command -v hf >/dev/null 2>&1; then
  echo '[setup] Installing Hugging Face CLI...'
  python -m pip install -q -U huggingface_hub
fi
command -v hf >/dev/null 2>&1 || { echo '[setup] hf CLI unavailable after huggingface_hub install' >&2; exit 1; }

GPU_INFO="$(nvidia-smi --query-gpu=compute_cap,driver_version --format=csv,noheader,nounits | head -n 1)"
GPU_COMPUTE_CAP="$(cut -d',' -f1 <<< "$GPU_INFO" | tr -d '[:space:]')"
GPU_DRIVER_VERSION="$(cut -d',' -f2 <<< "$GPU_INFO" | tr -d '[:space:]')"
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader,nounits | head -n 1)"
GPU_MEMORY_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')"
case "$GPU_COMPUTE_CAP" in
  8.6|8.9|12.0) ;; 
  *)
    echo "[setup] unsupported compute_cap=$GPU_COMPUTE_CAP ($GPU_NAME); Seppia v0.5.0 supports sm_86, sm_89, sm_120" >&2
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

WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/seppia-qwen4.XXXXXX")"
trap 'rm -rf "$WORK_DIR"' EXIT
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

MODEL_ROOT="${MODEL_ROOT:-/content/Qwen4-35B-A3B}"
DRAFT_DIR="${DRAFT_DIR:-/content/Qwen4-35B-A3B/DFlash2}"
mkdir -p "$MODEL_ROOT" "$DRAFT_DIR" /content/hf_cache
export HF_HOME="/content/hf_cache"

if [ -z "${HF_TOKEN:-}" ] && [ -f /tmp/.hf_token ]; then
  HF_TOKEN="$(cat /tmp/.hf_token)"
  export HF_TOKEN
  rm -f /tmp/.hf_token
fi

printf '[setup] Downloading UD-IQ4_XS shards...\n'
hf download unsloth/Qwen4-35B-A3B-GGUF --include '*UD-IQ4_XS*' --local-dir "$MODEL_ROOT"

printf '[setup] Downloading DFlash2 checkpoint...\n'
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir "$DRAFT_DIR"

MODEL_FILE="$(find "$MODEL_ROOT" -type f -name 'Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf' -print -quit)"
PLE_FILE="$(find "$MODEL_ROOT" -type f -name 'Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf' -print -quit)"
[ -n "$MODEL_FILE" ] || { echo '[setup] missing UD-IQ4_XS shard 1 after download' >&2; exit 1; }
[ -n "$PLE_FILE" ] || { echo '[setup] missing UD-IQ4_XS PLE shard 2 after download' >&2; exit 1; }
[ -f "$DRAFT_DIR/config.json" ] || { echo '[setup] missing DFlash2 config after download' >&2; exit 1; }

printf '[setup] model_shard1=%s\n' "$MODEL_FILE"
printf '[setup] ple_shard2=%s\n' "$PLE_FILE"
printf '[setup] %s installed at %s\n' "$VERSION" "$SEPP_BIN"
