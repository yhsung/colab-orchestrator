#!/usr/bin/env bash
# 本機端：把 Colab L4 上兩個模型的埠一次轉發到本機。
#   遠端 127.0.0.1:30000 (Qwen4-35B-A3B) -> 本機 127.0.0.1:8097
#   遠端 127.0.0.1:30001 (Inkling-2-Mini) -> 本機 127.0.0.1:8098
# 只有一個模型會在跑（24 GB 塞不下兩個），另一埠連線會直接被拒。
# Colab 每個 runtime 只允許 1 條並行 SSH，這條連線專供隧道使用。
set -euo pipefail
exec ssh -C -N -o ExitOnForwardFailure=yes \
  -L 127.0.0.1:8097:127.0.0.1:30000 \
  -L 127.0.0.1:8098:127.0.0.1:30001 \
  colab-qwen4
