#!/usr/bin/env bash
# 在 Colab VM 上安裝 LookAtMyQuant（lamq）CUDA runtime，並下載打包權重。
# 預設：shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB（18.56 GB，140 檔）。
#
# 這是行動裝置用的「flash split」格式，不是 GGUF、也不是 safetensors 整檔：
#   * layer_XX_packed.safetensors：dense 層 + 常駐記憶體的熱門 expert
#   * layer_XX_cold.bin          ：cold expert，用 os.pread 從磁碟串流
#   * ple_ngram.bin (6.71 GB)    ：Layer-1 n-gram 表，預設也從磁碟串流
#
# 安裝模式 LAMQ_INSTALL_MODE=auto|fast|full（預設 auto）：
#   fast  uv venv --system-site-packages 借用 Colab 預裝的 torch 2.14.1+cu130，
#         只用 --no-deps 裝 lamq 本體，另補 ninja/pillow/huggingface_hub。
#         2026-12-11 實測安裝約 10 秒、venv 25 MB（完整安裝約 25 分鐘、約 6 GB）。
#   full  隔離 venv 完整安裝 lookatmyquant[cuda]（含釘版 torch 2.14.0 與 CUDA wheel）。
#   auto  系統 torch/transformers/safetensors 可用且 smoke test 通過就用 fast，
#         否則自動退回 full。系統環境日後改變時這層保底不會壞。
#
# 本腳本只做「裝引擎 + 抓權重」，不啟動伺服器。
# 完成訊號：寫出 /content/lamq-setup.rc（0 表示成功），外部只等這個檔出現。
set -euo pipefail

REPO="git+https://github.com/ShinMegamiBoson/lookatmyquant.git"
VENV_DIR="${LAMQ_VENV:-/content/lamq-venv}"
MODEL_ROOT="${MODEL_ROOT:-/content/lamq-qwen4}"
MODEL_REPO="${MODEL_REPO:-shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB}"
RC_FILE="${RC_FILE:-/content/lamq-setup.rc}"
INSTALL_MODE="${LAMQ_INSTALL_MODE:-auto}"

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

# Colab 的 python3.13 沒有可用的 ensurepip（`python -m venv` 會失敗），一律用 uv 建環境。
venv_ok() {
  [ -x "$VENV_DIR/bin/lamq" ] || return 1
  "$VENV_DIR/bin/python" -c "import torch; assert torch.cuda.is_available()" >/dev/null 2>&1 || return 1
  "$VENV_DIR/bin/python" -c "import runtime_cuda.qwen4.model" >/dev/null 2>&1 || return 1
}

system_fast_ok() {
  python3 - <<'PY'
import safetensors
import torch
import transformers
assert torch.cuda.is_available(), "system torch cannot see the GPU"
print("[setup] system torch", torch.__version__, "| transformers", transformers.__version__,
      "| safetensors", safetensors.__version__)
PY
}

install_fast() {
  rm -rf "$VENV_DIR"
  uv venv --system-site-packages --python "$(command -v python3)" "$VENV_DIR"
  uv pip install --python "$VENV_DIR/bin/python" --no-deps -q "lookatmyquant[cuda] @ ${REPO}"
  # ninja：CUDA FWHT 快路徑需要；pillow/huggingface_hub：lamq 0.7.0 的基礎相依，系統沒有才會真的裝。
  uv pip install --python "$VENV_DIR/bin/python" -q ninja pillow huggingface_hub
}

install_full() {
  rm -rf "$VENV_DIR"
  uv venv --python "$(command -v python3)" "$VENV_DIR"
  PIP=(uv pip install --python "$VENV_DIR/bin/python")
  "${PIP[@]}" -q -U pip setuptools wheel
  # ninja 讓 runtime 能編 CUDA FWHT 快路徑；缺它會退回較慢的 Triton 實作。
  "${PIP[@]}" -q ninja
  printf '[setup] installing lookatmyquant[cuda] from %s\n' "$REPO"
  "${PIP[@]}" -q "lookatmyquant[cuda] @ ${REPO}"
}

SYS_PY="$(command -v python3)"
START_TS="$(date +%s)"
MODE_USED=""
if venv_ok; then
  printf '[setup] existing venv OK, skip install: %s\n' "$VENV_DIR"
  MODE_USED="reuse"
else
  case "$INSTALL_MODE" in
    fast)
      install_fast && MODE_USED="fast"
      ;;
    full)
      install_full && MODE_USED="full"
      ;;
    auto)
      if system_fast_ok; then
        printf '[setup] trying fast install (system-site-packages + --no-deps)...\n'
        if install_fast && venv_ok; then
          MODE_USED="fast"
        else
          echo "[setup] fast install failed its smoke test; falling back to full install" >&2
          install_full && MODE_USED="full"
        fi
      else
        echo "[setup] system torch/transformers/safetensors not usable; using full install" >&2
        install_full && MODE_USED="full"
      fi
      ;;
    *)
      echo "[setup] LAMQ_INSTALL_MODE must be auto|fast|full (got: $INSTALL_MODE)" >&2
      exit 2
      ;;
  esac
fi

venv_ok || { echo "[setup] venv smoke test failed after install (mode=$MODE_USED)" >&2; exit 1; }
printf '[setup] install_mode=%s elapsed=%ss venv=%s\n' "$MODE_USED" "$(( $(date +%s) - START_TS ))" "$VENV_DIR"

"$VENV_DIR/bin/lamq" --help >/dev/null
"$VENV_DIR/bin/python" - <<'PY'
import torch, sys
print("[setup] torch", torch.__version__, "| cuda", torch.version.cuda, "| available", torch.cuda.is_available())
if not torch.cuda.is_available():
    sys.exit("[setup] torch cannot see the GPU")
print("[setup] device", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
PY

# fast 模式下 huggingface_hub 若已被系統滿足，venv 裡不會有 hf 指令，改用系統的。
if [ -x "$VENV_DIR/bin/hf" ]; then
  HF_BIN="$VENV_DIR/bin/hf"
elif command -v hf >/dev/null 2>&1; then
  HF_BIN="$(command -v hf)"
else
  echo "[setup] hf CLI not found (neither in venv nor on PATH)" >&2
  exit 1
fi
printf '[setup] hf=%s\n' "$HF_BIN"

mkdir -p "$MODEL_ROOT" /content/hf_cache
export HF_HOME="/content/hf_cache"
if [ -z "${HF_TOKEN:-}" ] && [ -f /tmp/.hf_token ]; then
  HF_TOKEN="$(cat /tmp/.hf_token)"
  export HF_TOKEN
  rm -f /tmp/.hf_token
fi

printf '[setup] downloading %s...\n' "$MODEL_REPO"
"$HF_BIN" download "$MODEL_REPO" --local-dir "$MODEL_ROOT"

for f in manifest.json config.json steering.safetensors ple_ngram.bin \
         layer_39_packed.safetensors \
         head_packed.safetensors embed_packed.safetensors; do
  [ -f "$MODEL_ROOT/$f" ] || { echo "[setup] missing $f after download" >&2; exit 1; }
done
# cold expert 只有 flash split 版（qwen4-packed-1-split）才有；14.7 GB 的 qwen4-packed-1 沒有。
FMT="$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['format'])" "$MODEL_ROOT/manifest.json")"
case "$FMT" in
  *-split)
    for f in layer_00_cold.bin layer_39_cold.bin; do
      [ -f "$MODEL_ROOT/$f" ] || { echo "[setup] missing $f after download (split format)" >&2; exit 1; }
    done
    ;;
esac
printf '[setup] manifest_format=%s\n' "$FMT"
TOTAL_GB="$(du -s --block-size=1G "$MODEL_ROOT" | cut -f1)"
printf '[setup] model_root=%s size=%s GiB\n' "$MODEL_ROOT" "$TOTAL_GB"

printf '[setup] %s installed at %s\n' "$("$VENV_DIR/bin/lamq" --help | head -n 1)" "$VENV_DIR/bin/lamq"
