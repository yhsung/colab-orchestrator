#!/usr/bin/env bash
# 把版控中的 profiles/omp-models.yml 安裝成 omp 讀取的設定，或還原原檔。
#
#   STRATA_API_KEY=<key> ./profiles/install_omp_profile.sh install
#   ./profiles/install_omp_profile.sh restore
#
# 安裝前會把現有設定備份成 models.yml.bak，權限一律 0600。
# profile 裡的金鑰是佔位符；沒有提供 STRATA_API_KEY 就直接中止，
# 以免裝出一份「看起來正常、其實 401」的設定。
set -euo pipefail

ACTION="${1:-install}"
SRC="$(cd "$(dirname "$0")" && pwd)/omp-models.yml"
TARGET="${OMP_MODELS:-$HOME/.omp/agent/models.yml}"
BACKUP="$TARGET.bak"

[ -f "$SRC" ] || { echo "[profile] missing $SRC" >&2; exit 1; }

case "$ACTION" in
  install)
    WORK="$(mktemp "${TMPDIR:-/tmp}/omp-profile.XXXXXX")"
    trap 'rm -f "$WORK"' EXIT
    if grep -q 'REPLACE_WITH_STRATA_API_KEY' "$SRC"; then
      [ -n "${STRATA_API_KEY:-}" ] || {
        echo '[profile] profile still has REPLACE_WITH_STRATA_API_KEY; set STRATA_API_KEY=<key> to install' >&2
        exit 1
      }
      sed "s|REPLACE_WITH_STRATA_API_KEY|${STRATA_API_KEY}|" "$SRC" > "$WORK"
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
