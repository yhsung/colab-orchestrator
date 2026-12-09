#!/usr/bin/env bash
set -euo pipefail

exec ssh -C -N -L 127.0.0.1:8097:127.0.0.1:30000 -o ExitOnForwardFailure=yes colab-qwen4
