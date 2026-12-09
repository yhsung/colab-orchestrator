#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SETUP="$ROOT/setup_seppia_qwen4.sh"

grep -Fq 'seppia-linux-x86_64.tar.gz' "$SETUP"
grep -Fq '3106eb3d02ef6186514647e54aad433bde6ea62e775c91cc942f02b8b882d8a1' "$SETUP"
grep -Fq -- '--query-gpu=compute_cap,driver_version' "$SETUP"
grep -Fq '8.6' "$SETUP"
grep -Fq '8.9' "$SETUP"
grep -Fq '12.0' "$SETUP"
grep -Fq '525' "$SETUP"
grep -Fq 'unsloth/Qwen4-35B-A3B-GGUF' "$SETUP"
grep -Fq 'RadixArk/Qwen4-35B-A3B-Dflash2' "$SETUP"

grep -Fq 'python -m pip install' "$SETUP"
grep -Fq 'huggingface_hub' "$SETUP"

echo "Seppia setup contract: PASS"

