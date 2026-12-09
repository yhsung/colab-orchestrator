#!/usr/bin/env bash
# 把版控中的 profiles/omp-models.yml 安裝成 omp 讀取的設定，或還原原檔。
#
#   ./profiles/install_omp_profile.sh install     # 直接可用
#   ./profiles/install_omp_profile.sh restore
#
# 金鑰來源（依序）：
#   1. 環境變數 STRATA_API_KEY
#   2. profiles/.env（未版控，權限 0600），格式 STRATA_API_KEY=...
# 都沒有就中止，以免裝出一份「看起來正常、其實 401」的設定。
# .env 只用逐行 KEY=VALUE 解析，不 source，避免執行到檔案裡的程式碼。
#
# 安裝前會把現有設定備份成 models.yml.bak，權限一律 0600。
set -euo pipefail

ACTION="${1:-install}"
SRC="$(cd "$(dirname "$0")" && pwd)/omp-models.yml"
ENV_FILE="$(cd "$(dirname "$0")" && pwd)/.env"
TARGET="${OMP_MODELS:-$HOME/.omp/agent/models.yml}"
BACKUP="$TARGET.bak"
PLACEHOLDER="REPLACE_WITH_STRATA_API_KEY"

[ -f "$SRC" ] || { echo "[profile] missing $SRC" >&2; exit 1; }

# 從 .env 讀單一鍵值，只接受 KEY=VALUE 形式，不做 shell 展開。
env_value() {
  local key="$1" line k v
  [ -f "$ENV_FILE" ] || return 1
  while IFS= read -r line || [ -n "$line" ]; do
    case "$line" in
      [A-Za-z_]*=*)
        k="${line%%=*}"
        v="${line#*=}"
        [ "$k" = "$key" ] || continue
        v="${v%\"}"; v="${v#\"}"; v="${v%\'}"; v="${v#\'}"
        printf '%s' "$v"
        return 0
        ;;
    esac
  done < "$ENV_FILE"
  return 1
}

resolve_secret() {
  if [ -n "${STRATA_API_KEY:-}" ]; then
    printf '%s' "$STRATA_API_KEY"
    return 0
  fi
  local v
  if v="$(env_value STRATA_API_KEY)"; then
    printf '%s' "$v"
    return 0
  fi
  return 1
}

case "$ACTION" in
  install)
    WORK="$(mktemp "${TMPDIR:-/tmp}/omp-profile.XXXXXX")"
    trap 'rm -f "$WORK"' EXIT
    if grep -q "$PLACEHOLDER" "$SRC"; then
      KEY="$(resolve_secret)" || {
        echo "[profile] no STRATA_API_KEY in environment or $ENV_FILE" >&2
        echo "[profile] create it once:  printf 'STRATA_API_KEY=<key>\\n' > $ENV_FILE && chmod 600 $ENV_FILE" >&2
        exit 1
      }
      awk -v key="$KEY" -v ph="$PLACEHOLDER" \
        '/^[[:space:]]*apiKey:/{ gsub(ph, key) } { print }' "$SRC" > "$WORK"
    else
      cp "$SRC" "$WORK"
    fi
    mkdir -p "$(dirname "$TARGET")"
    if [ -f "$TARGET" ]; then
      cp "$TARGET" "$BACKUP"
      printf '[profile] backed up existing config to %s\n' "$BACKUP"
    fi
    install -m 600 "$WORK" "$TARGET"
    printf '[profile] installed %s -> %s (0600)\n' "$SRC" "$TARGET"
    ;;
  restore)
    [ -f "$BACKUP" ] || { echo "[profile] no backup at $BACKUP" >&2; exit 1; }
    install -m 600 "$BACKUP" "$TARGET"
    printf '[profile] restored %s -> %s (0600)\n' "$BACKUP" "$TARGET"
    ;;
  *)
    echo "usage: $0 install|restore" >&2
    exit 2
    ;;
esac
