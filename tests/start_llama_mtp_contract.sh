#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

grep -Fq 'MTP_N_MAX="${MTP_N_MAX:-3}"' "$ROOT/start_llama_qwen4.sh"
grep -Fq -- '--spec-draft-n-max "$MTP_N_MAX"' "$ROOT/start_llama_qwen4.sh"
if grep -Fq -- '--spec-draft-n-max 3' "$ROOT/start_llama_qwen4.sh"; then
  echo "fixed MTP depth remains instead of configurable MTP_N_MAX" >&2
  exit 1
fi

echo "llama.cpp MTP depth contract: PASS"
