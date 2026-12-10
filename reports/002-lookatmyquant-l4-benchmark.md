# LookAtMyQuant on Colab L4：3.5 GB flash split vs 14.7 GB 實測

> 日期：2026-12-11  
> 環境：Google Colab、NVIDIA L4（23,034 MiB）、driver 580.82.07、`/content` overlay 236 GB、12 vCPU、52 GiB RAM  
> 執行引擎：`lookatmyquant` 0.6.2（`torch 2.14.0+cu130`）、`lamq serve --device cuda --context 131072 --ple-ram-mb 8000`

## 結論

1. **指定部署的 `Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB` 可以跑，但只有 1.1–1.5 tok/s**，omp 端對端 **21 分 24 秒**。
2. 慢的原因不是磁碟、也不是 GPU：`read_bytes`（真正讀碟）為 0，4 KB 隨機 `pread` 有 1.2 GB/s，GPU 使用率只有 9–14%。瓶頸在 CPU 端逐 token 串流／攤平 cold expert——這個格式是為 8 GB 手機設計的。
3. **同系列的 14.7 GB 版本（權重全在 VRAM）在 L4 上快 17–25 倍**：解碼 20–35 tok/s、prefill 183–189 tok/s、omp 端對端 **2 分 44 秒**。
4. 兩個版本都已接進 `omp`（`qwen4-lamq-colab` / `qwen4-lamq14-colab`，共用本機 8099 → 遠端 30002）。

## 格式差異

| 項目 | 3.5 GB split | 14.7 GB |
| :--- | :--- | :--- |
| manifest `format` | `qwen4-packed-1-split` | `qwen4-packed-1` |
| split tag | `stage6_3p5_10p6gb` | `stage3_sweetspot` |
| 磁碟 | 18.56 GB（140 檔） | 21.69 GB（100 檔） |
| 常駐權重 | 2.90 GB（熱 expert 1,345 個） | 14.60 GB（全部） |
| cold expert | 8.55 GB，`os.pread` 串流 | 無 |
| n-gram 表 | 6.88 GB | 7.07 GB |
| 官方準確率 | `stock` 85.17% / `fast` 74.90% | 88.59% |

兩者都是「dense + 輸出頭 + 熱 expert 常駐，其餘從磁碟串流」的自訂格式，Seppia 與 llama.cpp 都不支援，只能用 `lamq`。

## 實測數據

### 3.5 GB split（`--router-mode stock`）

| 指標 | 值 |
| :--- | :--- |
| VRAM | 3,892 MiB |
| 解碼（run1/2/3，64 token） | 1.31 / 1.49 / 1.30 tok/s |
| `--router-mode fast` | 1.14–1.5 tok/s（幾乎沒改善） |
| GPU 使用率 | 9–14% |
| 行程 `rchar` | 234 MB/s（48 token 讀 2.84 GB ≈ 208 MB/token） |
| 實際讀碟 `read_bytes` | 0 |
| omp 端對端（32K prompt） | **21 分 24 秒**，正確回 `LAMQ_COLAB_OK 391` |

### 14.7 GB（`--prefill-chunk` 512 與 0 都測）

| 指標 | 值 |
| :--- | :--- |
| VRAM（載入後 / 含 ctx） | 14,952 / 15,606 MiB |
| 解碼 64 token | 20.0 / 9.7 / 22.8 tok/s |
| 解碼 256 token | **35.5 tok/s** |
| prefill（13,251 token） | 183 tok/s（TTFT 72.3 s）；`--prefill-chunk 0` 為 189 tok/s（70.1 s） |
| omp 端對端 | **2 分 44 秒**、重跑 2 分 45 秒 |

## 磁碟與 CPU 對照（排除「磁碟很慢」這個假設）

| 測試 | 結果 |
| :--- | :--- |
| `dd iflag=direct` 順序讀 | 4.6 GB/s |
| Python `os.pread` 隨機 4 KB × 4,000 次 | 1,238 MB/s |
| 3.5 GB split 生成期間 `read_bytes` | 0 MB（全在頁快取） |

因此 3.5 GB split 的 1.1 tok/s 是 runtime 的 CPU 工作（逐層取 cold expert、搬進 GPU），不是 I/O 也不是 GPU 算力。

## 安裝觀察

- `uv pip install "lookatmyquant[cuda] @ git+…"` 會釘 `torch==2.14.0` 並拉整套 cu130 wheel（約 6 GB）。Colab 對 PyPI 只有約 5 MB/s，**實測 25 分鐘**。
- **快路徑（同日補測，已採用）**：Colab 預裝 `torch 2.14.1+cu130`／`transformers 5.24.1`／`safetensors 0.8.0`，用 `uv venv --system-site-packages` 加 `uv pip install --no-deps "lookatmyquant[cuda] @ git+…"` 只裝本體（另補 `ninja pillow huggingface_hub`），**約 10 秒、venv 25–54 MB**。解碼與 omp 端對端與完整安裝一致（14.7 GB：36.2 vs 35.5 tok/s；omp 3m07s vs 2m44s），兩種打包格式都可生成，無 `FWHT unavailable` 警告。`setup_lamq_qwen4.sh` 現預設 `LAMQ_INSTALL_MODE=auto`，快路徑 smoke test 不過會自動退回完整安裝。
- Colab 的 `python3.13` 沒有可用 `ensurepip`，`python -m venv` 會失敗；改用 VM 預裝的 `uv venv`。
- 缺少 `ninja` 時 CUDA FWHT 會退回 Triton；`start_lamq_qwen4.sh` 把 venv 的 `bin` 加進 PATH 解決。
- 模型本身下載很快：18.56 GB 約 1.5 分鐘、21.69 GB 約 2 分鐘（HF → GCP）。

## 重現指令

```bash
# VM 上
bash setup_lamq_qwen4.sh                                     # 3.5 GB split
MODEL_REPO=shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.7GB \
MODEL_ROOT=/content/lamq-qwen4-14 RC_FILE=/content/lamq14-setup.rc \
  bash setup_lamq_qwen4.sh                                   # 14.7 GB

# 本機
./switch_model.sh lamq14    # 推薦
./switch_model.sh lamq      # 3.5 GB split
omp -p --no-session --model qwen4-lamq14-colab/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.7GB \
  "Reply with LAMQ14_COLAB_OK and the result of 17 * 23."
```
