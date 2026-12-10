#!/usr/bin/env bash
# 部署完成後的驗收：先用 omp 做一題簡單數學題（證明端到端通），
# 再跑 `omp bench` 量 TTFT / prefill / decode tok/s。
#
#   ./bench_omp.sh qwen4|inkling|lamq|lamq14
#
# 前提：模型已在 VM 上啟動（switch_model.sh）、本機 tunnel.sh 已開、omp profile 已安裝。
# 可調環境變數：
#   RUNS=3            bench 每個模型跑幾次（預設 3；omp 預設值是 chat 10 次）
#   PROFILE=chat      bench workload：chat|prefill|generation|mix（預設 chat）
#   MAX_TOKENS=       覆寫每筆最大輸出 token（預設用 omp bench 各 profile 的預設值）
#   SKIP_MATH=1       跳過數學題（3.5 GB split 光一題就要約 21 分鐘時用）
#   BENCH_TIMEOUT=900 bench 硬性逾時秒數（預設 900）
#   BENCH_RETRIES=1   bench 不乾淨（有 failure 或無成功紀錄）時的額外重試次數
#   BENCH_STRICT=1    有成功紀錄但仍有 failure 時改判失敗（預設只警告放行，見下方說明）
#
# 3.5 GB split（lamq）解碼只有約 1 tok/s：數學題約 21 分鐘、一次 chat bench
# （3 runs × 512 token）約 23 分鐘以上。驗格式用 SKIP_MATH=1 且把
# RUNS=1 MAX_TOKENS=64 調小，先確認會動就好。
set -euo pipefail

NAME="${1:-}"
case "$NAME" in
  qwen4)   PORT=8097; SELECTOR="qwen4-colab/Qwen/Qwen4-35B-A3B"; OK_TOKEN="QWEN4_COLAB_OK" ;;
  inkling) PORT=8098; SELECTOR="inkling-colab/thinkingmachines/Inkling-2-Mini"; OK_TOKEN="INKLING_COLAB_OK" ;;
  lamq14)  PORT=8099; SELECTOR="qwen4-lamq14-colab/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.7GB"; OK_TOKEN="LAMQ14_COLAB_OK" ;;
  lamq)    PORT=8099; SELECTOR="qwen4-lamq-colab/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB"; OK_TOKEN="LAMQ_COLAB_OK" ;;
  *) echo "usage: $0 qwen4|inkling|lamq|lamq14" >&2; exit 2 ;;
esac

RUNS="${RUNS:-3}"
PROFILE="${PROFILE:-chat}"
BENCH_TIMEOUT="${BENCH_TIMEOUT:-900}"
BENCH_OUT="${BENCH_OUT:-bench-${NAME}.json}"

printf '[bench] model=%s selector=%s port=%s\n' "$NAME" "$SELECTOR" "$PORT"

if ! curl -fsS --max-time 10 "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
  echo "[bench] http://127.0.0.1:${PORT}/v1/models is not 200; start the model (./switch_model.sh ${NAME}) and the tunnel (./tunnel.sh) first" >&2
  exit 1
fi

# 1) 數學題：證明 omp 端到端通（prompt、tools、reasoning 都會被走過）。
if [ "${SKIP_MATH:-0}" != "1" ]; then
  printf '[bench] math check via omp...\n'
  MATH_OUT="$(omp -p --no-session --model "$SELECTOR" "Reply with ${OK_TOKEN} and the result of 17 * 23." 2>&1)"
  echo "$MATH_OUT"
  case "$MATH_OUT" in
    *"$OK_TOKEN"*391*) printf '[bench] math check OK\n' ;;
    *) echo "[bench] math check FAILED (expected ${OK_TOKEN} and 391)" >&2; exit 1 ;;
  esac
else
  printf '[bench] math check skipped (SKIP_MATH=1)\n'
fi

# 2) omp bench：chat profile 量 TTFT 與 decode tok/s，JSON 存檔留證。
#    判讀規則：數學題是硬性門檻；bench 至少要有一筆成功，否則判失敗。
#    單槽伺服器（Seppia / lamq）忙碌時會回 503 busy 記一筆 failure，
#    這類等級的失敗先重試（預設 1 次），仍有 failure 但有成功紀錄時記
#    WARNING 放行（BENCH_STRICT=1 可收緊成硬門檻）。
#    已知 lamq 特性（2026-12-11 實測）：chat bench 連續請求時第 2 筆 TTFT
#    固定約 16.8 秒、第 3 筆 503 busy，解碼速度卻穩定（generationTps 約 40）。
#    看 lamq 數字時以 generationTps 為準，TTFT/prefill 會被這個模式污染。
BENCH_RETRIES="${BENCH_RETRIES:-1}"
BENCH_ARGS=(bench "$SELECTOR" --profile "$PROFILE" --runs "$RUNS" --json)
if [ -n "${MAX_TOKENS:-}" ]; then
  BENCH_ARGS+=(--max-tokens "$MAX_TOKENS")
fi

summarize_bench() {
  # 印人類可讀摘要；exit 0 = 全過，10 = 有 failure 但至少一筆成功，
  # 11 = 無成功紀錄，1 = JSON 不可 parse（例如被逾時砍斷）。
  python3 - "$BENCH_OUT" <<'PY'
import json, statistics, sys
try:
    data = json.load(open(sys.argv[1], encoding="utf-8"))
except Exception as exc:
    print(f"[bench] cannot parse {sys.argv[1]}: {exc}", file=sys.stderr)
    raise SystemExit(1)
failures = data.get("failures", 0)
any_ok = False
for m in data.get("models", []):
    reqs = m.get("results") or m.get("requests") or []
    ok = [r for r in reqs if r.get("ok")]
    any_ok = any_ok or bool(ok)
    def med(key):
        vals = [r[key] for r in ok if isinstance(r.get(key), (int, float))]
        return statistics.median(vals) if vals else float("nan")
    label = m.get("model") or m.get("selector") or m.get("id")
    print(f"[bench] {label}: ok={len(ok)}/{len(reqs)} failures={failures} "
          f"TTFT_p50={med('ttftMs')/1000:.2f}s gen_tps_p50={med('generationTps'):.1f} "
          f"tps_p50={med('tokensPerSecond'):.1f} prefill_tps_p50={med('prefillTps'):.1f}")
    for r in reqs:
        if not r.get("ok"):
            print(f"[bench]   failed run: {r.get('error')}")
if failures == 0:
    raise SystemExit(0)
raise SystemExit(10 if any_ok else 11)
PY
}

attempt=0
while true; do
  attempt=$((attempt + 1))
  printf '[bench] attempt %s: omp %s\n' "$attempt" "${BENCH_ARGS[*]}"
  # omp bench 沒有內建逾時；比照 keepalive 的做法，外層套 perl alarm 硬砍。
  # omp bench 有 failure 時 exit code 非 0，不要讓 pipefail 直接殺掉腳本，成敗交給摘要判斷。
  perl -e 'alarm shift; exec @ARGV' "$BENCH_TIMEOUT" omp "${BENCH_ARGS[@]}" | tee "$BENCH_OUT" || true
  set +e
  summarize_bench
  rc=$?
  set -e
  if [ "$rc" -eq 0 ]; then
    printf '[bench] bench OK (attempt %s); JSON saved to %s\n' "$attempt" "$BENCH_OUT"
    break
  fi
  if [ "$attempt" -le "$BENCH_RETRIES" ]; then
    printf '[bench] bench attempt %s not clean (summarize rc=%s); waiting 10s and retrying...\n' "$attempt" "$rc" >&2
    sleep 10
    continue
  fi
  # 有成功紀錄仍有 failure（單槽伺服器 busy 等）：預設記 WARNING 放行並留證，
  # BENCH_STRICT=1 時改判失敗。
  if [ "$rc" -eq 10 ] && [ "${BENCH_STRICT:-0}" != "1" ]; then
    printf '[bench] WARNING: bench had failures but produced successful runs (attempt %s); JSON saved to %s. Set BENCH_STRICT=1 to gate on this.\n' "$attempt" "$BENCH_OUT" >&2
    break
  fi
  echo "[bench] bench FAILED (summarize rc=$rc, attempt=$attempt); see $BENCH_OUT" >&2
  exit 1
done
