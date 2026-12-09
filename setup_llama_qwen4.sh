#!/usr/bin/env bash
set -euo pipefail

INSTALL_DIR="/opt/llama.cpp"
LLAMA_URL="https://github.com/ggml-org/llama.cpp/releases/download/b12977/llama-b12977-bin-ubuntu-cuda-12.8-x64.tar.gz"
CUDART_URL="https://github.com/ggml-org/llama.cpp/releases/download/b12977/cudart-llama-b12977-bin-ubuntu-cuda-12.8-x64.tar.gz"

rm -rf "$INSTALL_DIR"
mkdir -p "$INSTALL_DIR"

echo "[setup] Downloading llama.cpp b12977 (CUDA 12.8)..."
curl -fsSL "$LLAMA_URL" -o /tmp/llama-b12977.tar.gz
curl -fsSL "$CUDART_URL" -o /tmp/cudart-b12977.tar.gz

echo "[setup] Extracting archives..."
tar -xzf /tmp/llama-b12977.tar.gz -C "$INSTALL_DIR"
tar -xzf /tmp/cudart-b12977.tar.gz -C "$INSTALL_DIR"
rm -f /tmp/llama-b12977.tar.gz /tmp/cudart-b12977.tar.gz

LLAMA_SERVER="$(find "$INSTALL_DIR" -type f -name 'llama-server' | head -n 1)"
if [ -z "$LLAMA_SERVER" ]; then
  echo "[setup] ERROR: llama-server not found under $INSTALL_DIR" >&2
  find "$INSTALL_DIR" -maxdepth 4 >&2
  exit 1
fi

LLAMA_DIR="$(dirname "$LLAMA_SERVER")"
# Copy any .so files from other extracted subdirectories into LLAMA_DIR
find "$INSTALL_DIR" -type f -name '*.so*' | while read -r sofile; do
  if [ "$(dirname "$sofile")" != "$LLAMA_DIR" ]; then
    cp -n "$sofile" "$LLAMA_DIR/" || true
  fi
done

echo "$LLAMA_SERVER" > /opt/llama.cpp/server_bin_path
echo "$LLAMA_DIR" > /opt/llama.cpp/lib_dir_path

export LD_LIBRARY_PATH="${LLAMA_DIR}:${LD_LIBRARY_PATH:-}"

echo "[setup] llama-server binary: $LLAMA_SERVER"
"$LLAMA_SERVER" --version || true
echo "[setup] Devices:"
"$LLAMA_SERVER" --list-devices
echo "[setup] Relevant flags:"
"$LLAMA_SERVER" --help | grep -E "spec-type|spec-draft|lazy-mode|reasoning|jinja|alias|hf-token|flash-attn" || true
echo "[setup] DONE"
