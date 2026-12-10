#!/usr/bin/env bash
# 在 Colab VM 上安裝 LookAtMyQuant（lamq）CUDA runtime，並下載
# shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB（18.56 GB，140 檔）。
#
# 這是行動裝置用的「flash split」格式，不是 GGUF、也不是 safetensors 整檔：
#   * layer_XX_packed.safetensors：dense 層 + 常駐記憶體的熱門 expert
#   * layer_XX_cold.bin          ：cold expert，用 os.pread 從磁碟串流
#   * ple_ngram.bin (6.71 GB)    ：Layer-1 n-gram 表，預設也從磁碟串流
# 所以「跑得快不快」幾乎全看 /content 的讀取頻寬，而不是 GPU 算力。
#
# 本腳本只做「裝引擎 + 抓權重」，不啟動伺服器。
# 完成訊號：寫出 /content/lamq-setup.rc（0 表示成功），外部只等這個檔出現。
set -euo pipefail

REPO="git+https://github.com/ShinMegamiBoson/lookatmyquant.git"
VENV_DIR="${LAMQ_VENV:-/content/lamq-venv}"
MODEL_ROOT="${MODEL_ROOT:-/content/lamq-qwen4}"
MODEL_REPO="${MODEL_REPO:-shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB}"
RC_FILE="${RC_FILE:-/content/lamq-setup.rc}"

finish() {
  local rc=$?
  echo "$rc" > "$RC_FILE"
  exit "$rc"
}
trap finish EXIT

for tool in python3 git curl nvidia-smi uv; do
  command -v "$tool" >/dev/null 2>&1 || { echo "[setup] missing required command: $tool" >&2; exit 1; }
done

GPU_INFO="$(nvidia-smi --query-gpu=compute_cap,driver_version,name,memory.total --format=csv,noheader,nounits | head -n 1)"
GPU_COMPUTE_CAP="$(cut -d',' -f1 <<< "$GPU_INFO" | tr -d '[:space:]')"
GPU_NAME="$(cut -d',' -f3 <<< "$GPU_INFO" | sed 's/^ *//')"
GPU_MEMORY_MIB="$(cut -d',' -f4 <<< "$GPU_INFO" | tr -d '[:space:]')"
# CUDA 路線要求 Ampere（SM 8.0）以上。
python3 - "$GPU_COMPUTE_CAP" <<'PY' || { echo "[setup] GPU compute_cap=$GPU_COMPUTE_CAP is below SM 8.0" >&2; exit 1; }
import sys
cap = float(sys.argv[1])
raise SystemExit(0 if cap >= 8.0 else 1)
PY
printf '[setup] GPU=%s compute_cap=%s memory_mib=%s\n' "$GPU_NAME" "$GPU_COMPUTE_CAP" "$GPU_MEMORY_MIB"

# Colab 的 python3.13 沒有可用的 ensurepip（`python -m venv` 會失敗），改用 uv 建環境。
if [ ! -x "$VENV_DIR/bin/python" ]; then
  printf '[setup] creating venv at %s\n' "$VENV_DIR"
  rm -rf "$VENV_DIR"
  uv venv --python "$(command -v python3)" "$VENV_DIR"
fi
PIP=(uv pip install --python "$VENV_DIR/bin/python")
"${PIP[@]}" -q -U pip setuptools wheel
# ninja 讓 runtime 能編 CUDA FWHT 快路徑；缺它會退回較慢的 Triton 實作。
"${PIP[@]}" -q ninja
printf '[setup] installing lookatmyquant[cuda] from %s\n' "$REPO"
"${PIP[@]}" -q "lookatmyquant[cuda] @ ${REPO}"

"$VENV_DIR/bin/lamq" --help >/dev/null
"$VENV_DIR/bin/python" - <<'PY'
import torch, sys
print("[setup] torch", torch.__version__, "| cuda", torch.version.cuda, "| available", torch.cuda.is_available())
if not torch.cuda.is_available():
    sys.exit("[setup] torch cannot see the GPU")
print("[setup] device", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
PY

mkdir -p "$MODEL_ROOT" /content/hf_cache
export HF_HOME="/content/hf_cache"
if [ -z "${HF_TOKEN:-}" ] && [ -f /tmp/.hf_token ]; then
  HF_TOKEN="$(cat /tmp/.hf_token)"
  export HF_TOKEN
  rm -f /tmp/.hf_token
fi

printf '[setup] downloading %s (18.56 GB)...\n' "$MODEL_REPO"
"$VENV_DIR/bin/hf" download "$MODEL_REPO" --local-dir "$MODEL_ROOT"

for f in manifest.json config.json steering.safetensors ple_ngram.bin \
         layer_00_cold.bin layer_39_cold.bin layer_39_packed.safetensors \
         head_packed.safetensors embed_packed.safetensors; do
  [ -f "$MODEL_ROOT/$f" ] || { echo "[setup] missing $f after download" >&2; exit 1; }
done
TOTAL_GB="$(du -s --block-size=1G "$MODEL_ROOT" | cut -f1)"
printf '[setup] model_root=%s size=%s GiB\n' "$MODEL_ROOT" "$TOTAL_GB"

printf '[setup] %s installed at %s\n' "$("$VENV_DIR/bin/lamq" --help | head -n 1)" "$VENV_DIR/bin/lamq"
