#!/usr/bin/env python3
"""kv_sizer.py - 依模型架構與 context 需求，預估 Colab GPU 等級。

用法：
  ./kv_sizer.py Qwen/Qwen4-35B-A3B --ctx 524288 --weight-bits 4.5
  ./kv_sizer.py google/gemma-4-26B-A4B-it --ctx 131072 --kv fp8 --weight-bits 4.5
  ./kv_sizer.py --all                    # 跑內建基準模型組

只依賴標準函式庫；config 與參數總量直接向 Hugging Face 取。

主要觀念：
  1. KV 只長在「會保存歷史」的層上。full attention 每 token 都成長；
     sliding window 成長到 window 就封頂；linear / SSM 層只有固定狀態。
     用 num_hidden_layers 全部下去算會嚴重高估。
  2. 權重是 MoE 模型的主要成本，不是 KV。MoE 可以只把部分專家放在 VRAM，
     其餘 spill 到 host RAM（llama.cpp --n-cpu-moe / Seppia --vram-budget），
     代價是每個 token 要走 PCIe。
  3. 任何估算都要留 headroom：CUDA context、activation、drafter、
     prefill 暫存。預設 1.5 GiB。
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request

HF_API = "https://huggingface.co/api/models/{repo}"
HF_CONFIG = "https://huggingface.co/{repo}/raw/main/config.json"

# 本專案實測值；rate 為 colab usage 觀察到的 CU/hr。
GPUS = [
    # name, usable GiB, rate CU/hr, sm, seppia, llamacpp, note
    ("L4",        22.0,  2.73, 89,  True,  True,  "現役；實測 512K seal2 peak 21.08 GiB"),
    ("A100-40",   39.0,  9.59, 80,  False, True,  "實測配得到；Seppia fatbin 不支援 SM80"),
    ("A100-80",   78.0, 13.10, 80,  False, True,  "High-RAM shape；費率由總費率推得"),
    ("G4",        95.0,  9.50, 120, True,  True,  "RTX PRO 6000；本帳號連兩次 503"),
]

# 每元素位元數。fp16/bf16 都是 2 bytes；seal2 未公開，取保守 2.5 bit。
KV_BITS = {"fp16": 16, "bf16": 16, "fp8": 8, "int8": 8, "int4": 4, "seal2": 2.5}
KV_DEFAULT = "fp16"


def fetch_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=40) as r:
        return json.loads(r.read().decode())


def architecture(repo: str) -> dict:
    cfg = fetch_json(HF_CONFIG.format(repo=repo))
    text = cfg.get("text_config", cfg)

    layers = text.get("num_hidden_layers") or 0
    kvh = text.get("num_key_value_heads") or text.get("n_head") or 0
    hd = text.get("head_dim") or 0
    if not hd and text.get("hidden_size") and text.get("num_attention_heads"):
        hd = text["hidden_size"] // text["num_attention_heads"]

    layer_types = text.get("layer_types") or []
    window = text.get("sliding_window") or text.get("sliding_window_size") or 0
    local_ids = set(text.get("local_layer_ids") or [])

    if layer_types:
        full = sum(1 for t in layer_types if t == "full_attention")
        sliding = sum(1 for t in layer_types if t == "sliding_attention")
        linear = sum(1 for t in layer_types if "linear" in str(t))
    elif local_ids:
        # Inkling 風格：local_layer_ids 列的是 sliding 層，其餘為 full。
        sliding = len(local_ids)
        full = max(layers - sliding, 0)
        linear = 0
    else:
        full, sliding, linear = layers, 0, 0

    params = (fetch_json(HF_API.format(repo=repo)).get("safetensors") or {}).get("total")
    max_len = text.get("max_position_embeddings") or text.get("model_max_length")
    experts = text.get("num_experts") or text.get("n_routed_experts") or 0

    return {
        "repo": repo,
        "moe": bool(experts),
        "experts": experts,
        "active_experts": text.get("num_experts_per_tok") or 0,
        "layers": layers,
        "full": full,
        "sliding": sliding,
        "linear": linear,
        "kv_heads": kvh,
        "head_dim": hd,
        "window": window,
        "params": params,
        "max_len": max_len,
    }


def kv_bytes(arch: dict, ctx: int, bits: float) -> int:
    """回傳該 context 下的 KV 位元組總數。"""
    per_val = bits / 8.0
    full_kv = 2 * arch["kv_heads"] * arch["head_dim"] * per_val * arch["full"] * ctx
    sliding_kv = 0
    if arch["sliding"] and arch["window"]:
        sliding_kv = (
            2 * arch["kv_heads"] * arch["head_dim"] * per_val
            * arch["sliding"] * min(ctx, arch["window"])
        )
    # linear / SSM 層為固定遞迴狀態，本工具不計（列為已知低估）。
    return int(full_kv + sliding_kv)


def gib(b: float) -> float:
    return b / 2**30


def weight_gib(arch: dict, bits: float) -> float:
    if not arch["params"]:
        return float("nan")
    return gib(arch["params"] * bits / 8.0)


def recommend(need_gib: float, engine_seppia: bool) -> list[str]:
    out = []
    for name, usable, rate, _sm, seppia_ok, llama_ok, _note in GPUS:
        if need_gib <= usable:
            ok = seppia_ok if engine_seppia else llama_ok
            tag = "可" if ok else "可用但需換引擎"
            if engine_seppia and not seppia_ok:
                tag = "需走 llama.cpp"
            out.append(f"{name}({usable:.0f}G,{rate:.2f}CU/h,{tag})")
    return out


def report(arch: dict, ctx: int, weight_bits: float, headroom: float) -> None:
    a = arch
    print(f"模型 {a['repo']}")
    print(
        f"  層數 {a['layers']}（full {a['full']} / sliding {a['sliding']}"
        f" / linear {a['linear']}）"
        f"  kv_heads={a['kv_heads']} head_dim={a['head_dim']}"
        + (f"  window={a['window']}" if a["window"] else "")
    )
    if a["params"]:
        print(f"  參數總量 {a['params']/1e9:.1f} B → 權重 @ {weight_bits} bit = "
              f"{weight_gib(a, weight_bits):.1f} GiB")
    if a["max_len"]:
        print(f"  原生最大 context {a['max_len']:,}")

    per_tok = 2 * a["kv_heads"] * a["head_dim"] * 2 * a["full"]
    print(f"  KV 成長率（fp16，僅 full 層）= {per_tok/1024:.0f} KB/token")

    print(f"\n  KV 大小（GiB），目標 ctx={ctx:,}")
    print("    " + "".join(f"{k:>10}" for k in KV_BITS))
    row = [f"{gib(kv_bytes(a, ctx, b)):10.2f}" for b in KV_BITS.values()]
    print("    " + "".join(row))

    w = weight_gib(a, weight_bits)
    print(f"\n  總需求 = 權重 {w:.1f} + KV + headroom {headroom:.1f} GiB")
    print("    " + f"{'kv':>8}{'總計':>10}  可容納的 GPU")
    for k, b in KV_BITS.items():
        need = w + gib(kv_bytes(a, ctx, b)) + headroom
        cands = recommend(need, engine_seppia=True)
        fallback = recommend(need, engine_seppia=False)
        line = f"    {k:>8}{need:10.1f}  Seppia: {', '.join(cands) or '都裝不下'}"
        if not cands and fallback:
            line += f" | llama.cpp: {', '.join(fallback)}"
        print(line)

    # MoE 的專家可以只放一部分在 VRAM，其餘 spill 到 host RAM。
    # 經驗門檻取自本專案實測：L4 22 GiB 內放得下非專家權重 + KV 時可跑，
    # 512K/seal2 的 Qwen4 實測 peak 21.08 GiB。
    if a["moe"]:
        l4_usable = GPUS[0][1]
        kv_cheap = gib(kv_bytes(a, ctx, KV_BITS["seal2"]))
        kv_fp16 = gib(kv_bytes(a, ctx, KV_BITS["fp16"]))
        if w + kv_fp16 + headroom <= l4_usable:
            print(f"\n  MoE 小卡模式（L4）：不需要 spill，權重與 fp16 KV 都放得進 22 GiB")
        elif w + kv_cheap + headroom <= l4_usable:
            print(f"\n  MoE 小卡模式（L4）：權重放得下，但 KV 需降到 int4/seal2"
                  f"（fp16 KV {kv_fp16:.1f} GiB 會超預算）")
        elif w <= 40 and kv_cheap <= 3.0:
            spill = w + kv_cheap + headroom - l4_usable
            print(f"\n  MoE 小卡模式（L4）：可以，需把約 {spill:.1f} GiB 專家放 host RAM"
                  f"（速度受 PCIe 限制）")
            print(f"    {ctx//1024}K/seal2 的 KV 僅 {kv_cheap:.1f} GiB，權重 {w:.1f} GiB 才是主因")
        else:
            print(f"\n  MoE 小卡模式（L4）：不建議（權重 {w:.1f} GiB 或 KV 過大，spill 後會嚴重變慢）")
    print()


BASELINE = [
    ("Qwen/Qwen4-35B-A3B", 524288, 4.5),
    ("google/gemma-4-26B-A4B-it", 262144, 4.5),
    ("thinkingmachines/Inkling-2-Mini", 131072, 8.0),
]


def main() -> int:
    p = argparse.ArgumentParser(description="依模型架構與 context 預估 Colab GPU 需求")
    p.add_argument("repo", nargs="?", help="Hugging Face repo id")
    p.add_argument("--ctx", type=int, default=131072)
    p.add_argument("--weight-bits", type=float, default=4.5,
                   help="權重位元數：4.5≈IQ4_XS、4.83≈Q4_K_M、8=Q8_0")
    p.add_argument("--kv", choices=sorted(KV_BITS), help="只看某一種 KV 格式")
    p.add_argument("--headroom", type=float, default=1.5)
    p.add_argument("--all", action="store_true", help="跑內建基準模型組")
    args = p.parse_args()

    if args.all:
        targets = BASELINE
    elif args.repo:
        targets = [(args.repo, args.ctx, args.weight_bits)]
    else:
        p.print_help()
        return 1

    for repo, ctx, wb in targets:
        try:
            report(architecture(repo), ctx, wb, args.headroom)
        except Exception as e:  # noqa: BLE001
            print(f"{repo}: 取得失敗 {e}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
