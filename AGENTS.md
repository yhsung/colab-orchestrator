# qwen4-colab 專案作業規範與實戰經驗

本文件彙整於 Google Colab 部署 **Qwen4-35B-A3B** 並串接本地 **`omp`（oh-my-pi）** 的架構決策、實測數據、已知限制與避坑規範。所有在此專案工作的 Agent 應優先遵循本規範。

---

## 1. 專案概述與核心鐵律

- **模型權重一律由 Colab VM 直接向 Hugging Face 下載**：嚴禁先下載至本機再上傳（HF 權重動輒 20–60+ GB，Colab 機房直拉 GCP CDN 速度遠快於本機，且節省本機磁碟與流量）。
- **現有專案腳本清單**：
  - `setup_llama_qwen4.sh`：於 Colab VM 下載並解壓預編譯 `llama.cpp` `b12977`（Ubuntu CUDA 12.8）與 `cudart`，輸出執行檔／動態庫路徑至 `/opt/llama.cpp/` 並檢查裝置與可用參數。
  - `start_llama_qwen4.sh`：讀取環境變數或暫存憑證檔（隨讀隨刪），直接由 Colab VM 下載指定 GGUF 至 `/content/llama_cache` 並啟動 `llama-server`（監聽 `127.0.0.1:30000`）。
  - `setup_seppia_qwen4.sh`：下載固定版 Seppia v0.5.0 Linux x86_64 release，核對 SHA-256，檢查 SM86/SM89/SM120 與 NVIDIA driver，再直接下載 UD-IQ4_XS 兩個 shards 和 DFlash2 checkpoint。
  - `start_seppia_qwen4.sh`：解析下載後的兩個 GGUF shard 路徑，預設以 `seal2`、512K、22gb budget 啟動 Seppia；可設 `CTX_SIZE=262144 VRAM_BUDGET=20gb` 使用保守 fallback；stdout/stderr 寫入 `/content/seppia-server.log`、PID 寫入 `/content/seppia-server.pid`。
  - `setup_seppia_inkling.sh`：安裝同一版 Seppia 並下載 `thinkingmachines/Inkling-2-Mini`（20.2 GB safetensors），完成時寫 `/content/inkling-setup.rc`。
  - `start_seppia_inkling.sh`：以 `kv=seal2,dense=int8`、預設 512K 啟動 Inkling（監聽 `127.0.0.1:30001`）；`DRAFTER=hybrid CTX_SIZE=1048576` 可切 1M + Hybrid DSpark。
  - `switch_model.sh`：**單卡輪替入口**（`./switch_model.sh qwen4|inkling|lamq|lamq14`），停掉現有伺服器、啟動另一模型並等到 `/v1/models` 回 200。
  - `tunnel.sh`：本機 SSH 壓縮端口轉發腳本，一條 SSH 同時轉發 `8097→30000`（Qwen4）、`8098→30001`（Inkling）與 `8099→30002`（LookAtMyQuant）。
  - `setup_lamq_qwen4.sh`：用 uv 建 venv、裝 `lookatmyquant[cuda]`＋ninja，再下載 LookAtMyQuant 打包權重（預設 3.5 GB split；可用 `MODEL_REPO`/`MODEL_ROOT`/`RC_FILE` 覆寫成 14.7 GB 版）。
  - `start_lamq_qwen4.sh`：以 `lamq serve --device cuda` 啟動（監聽 `127.0.0.1:30002`、`--ple-ram-mb 8000`、`--prompt-cache 4`）。
  - `keepalive.sh`：本機 Colab Jupyter kernel 心跳防回收腳本（預設每 `180s` ping 一次、`MAX_MINUTES=60`；每次 ping 套 `PING_TIMEOUT=45` 硬性 alarm，連續失敗 5 次自動退出）。

---

## 2. Colab GPU、配額與推論引擎／量化選型（2026-12-04 實測）

### 2.1 Colab 機型配額與可用性觀察
- **`H100`（80 GB）**：此帳號無 H100 配額／權限（`Backend rejected accelerator 'H100'`），不要直接排入主路徑。
- **`G4`（RTX PRO 6000 96 GB）、`A100`（40/80 GB）、`L4`（24 GB）**：受限於區域庫存與時段，建機時可能回傳 `HTTP 503 Service Unavailable`。開機失敗應保留乾淨狀態（確認 `colab usage` 為 `0.00/hr`）再切換備案。
- **實測並行上限（2026-12-09）**：此帳號可同時持有 **2 台 VM**，但 **`L4` 只准一台**。
  - 已有 L4 在跑時再 `colab new --gpu L4`，連 5 次（跨 4 分鐘、15–75 秒間隔）都回 `Allocation refused (precondition failed)`。
  - 同一時段 `colab new --gpu T4` 一次就 `Session READY`，所以「帳號只能一台 VM」不成立，限制在加速器層級。
  - 錯誤碼語意不同：`HTTP 412`（Allocation refused）= 併發數或該 runtime 容量；`HTTP 400`（Backend rejected accelerator）= 無權限，重試無用；`HTTP 503` = 當下沒有空機。
  - **結論：不要設計「兩台 L4 並行」的流程**，一律走單卡輪替（見 2.8）。

### 2.2 推論引擎選型原則
- **Seppia v0.5.0 是 L4/G4 路線可選引擎**：
  - 預編譯 Linux fatbin 涵蓋 SM86、SM89、SM120，不涵蓋 A100 SM80；A100 保持 llama.cpp 路線。
  - `setup_seppia_qwen4.sh` 固定下載 v0.5.0 release，核對完整 SHA-256，要求 NVIDIA driver major 525 或以上。
  - L4 24GB 已實測 `seal2` 512K/22GB：ready 54.2s、peak 21624MiB（23034MiB 總量，約 1410MiB margin）。
  - 同卡已實測 262K/20GB fallback：peak 20542MiB、TTFT 0.540s、decode 83.4 tok/s、DFlash2 accept 2.10/rnd。
  - G4/RTX PRO 6000 可走 SM120；公開效能數據仍以 RTX 3090/4090 的測試為主要證據，不直接套用到 Colab。

### 2.3 各 GPU 對應模型／參數與實測數據

| GPU | 顯存 / RAM | 消耗速率 (CU/hr) | 推薦模型 Tag & 設定 | 狀態與實測效能 |
| :--- | :--- | :--- | :--- | :--- |
| **A100-40GB** | 40 GB HBM2e / ~83 GiB | ~9.59 | 歷史測試為 `Q4_K`、MTP `n-max 3`、`-c 65536 -np 1 -fa on --jinja` | 歷史測試已驗證：`24.3 / 40.0 GB` VRAM、預填 1,309 tok/s、解碼 114 tok/s、平均接受長度 2.57。保留 n-max 3 預設；若改為多 slot，先用 `MTP_N_MAX=1` 或停用 MTP，並參考 [llama.cpp#33673](https://github.com/ggml-org/llama.cpp/issues/33673)。 |
| **A100-80GB** | 80 GB HBM2e / ~83 GiB | ~13.10（由總費率推得） | `ggml-org/Qwen4-35B-A3B-GGUF:Q8_0`、`-c 131072` | 規劃配置（依 `nvidia-smi` 顯存判斷切換，尚未於 80 GB 機型實測）。2026-12-09 實測 `--high-mem` 可配到，Shape 顯示 High-RAM。 |
| **G4（RTX PRO 6000）** | 96 GB / 176 GiB | 公開約 8.9–10.05 | 尚未定案；可走 Seppia（SM120） | **本帳號連續兩次 `HTTP 503`**，公開資料顯示 2026-08 起僅 Pro+ 可選。不可視為隨時可得。 |
| **L4-24GB** | 24 GB GDDR6 / ~52 GiB | ~2.33 | llama.cpp `UD-IQ4_XS`、`-c 65536 -ctk q8_0 -ctv q8_0`、`ENABLE_MTP=0` | **尚未實機驗證**（若 OOM 退回 `-c 32768 --no-mmproj` 或 `-fit on`）。 |
| **L4-24GB (Seppia)** | 24 GB GDDR6 / SM89 | ~2.73（實測） | Seppia v0.5.0、UD-IQ4_XS、DFlash2、`seal2`、預設 `--ctx 524288 --vram-budget 22gb`；262K fallback `20gb` | 已在 Colab 實機驗證：512K ready 54.2s、peak 21624MiB；262K peak 20542MiB、TTFT 0.540s、decode 83.4 tok/s、accept 2.10/rnd；OMP tunnel 通過。 |
| **L4-24GB (Seppia + Inkling)** | 同上（單卡輪替） | ~2.73（實測） | Inkling-2-Mini safetensors、`--drafter none --quant kv=seal2,dense=int8 --ctx 524288` | 2026-12-09 實測：ready 36.3s、peak 19808MiB、parking 13.3GB、`max_model_len` 524288、omp E2E 23.7s。與 Qwen4 共用同一台 L4，以 `switch_model.sh` 輪替。 |
| **L4-24GB (lamq, 14.7 GB)** | 24 GB / SM89 | ~2.73（實測） | `Qwen4-35B-A3B-LookAtMyQuant-14.7GB`、`lamq serve --device cuda --ple-ram-mb 8000`、ctx 131072 | 2026-12-11 實測：VRAM 14952MiB（含 ctx 15606MiB）、解碼 20–35 tok/s、prefill 183–189 tok/s、omp E2E 2m44s。**本專案推薦的 LookAtMyQuant 版本。** |
| **L4-24GB (lamq, 3.5 GB split)** | 24 GB / SM89 | ~2.73（實測） | `Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB`、`--router-mode stock` | 2026-12-11 實測：VRAM 3892MiB、解碼僅 1.1–1.5 tok/s、omp E2E 21m24s。GPU 使用率 9–14%、`rchar` 234 MB/s、讀碟 0 → 瓶頸在 CPU 端的 cold-expert 串流，不是 GPU。 |

### 2.4 Seppia Colab 配置
- 固定採用 Seppia `v0.5.0` Linux x86_64 release；下載資產 SHA-256 為 `3106eb3d02ef6186514647e54aad433bde6ea62e775c91cc942f02b8b882d8a1`。
- 支援 SM86、SM89、SM120；A100 SM80 不使用 Seppia 預編譯 fatbin，保留 llama.cpp 路線。
- 預設 512K已實測：`--quant kv=seal2 --vram-budget 22gb --ctx 524288`，搭配 `--drafter dflash2 --embed-host`；peak 21624MiB。
- 262K保守 fallback：`--vram-budget 20gb --ctx 262144`；已實測 peak 20542MiB，TTFT 0.540s，decode 83.4 tok/s，DFlash2 accept 2.10/rnd。
- 權重與 draft checkpoint 必須由 Colab VM 直接下載；腳本以 `find` 在下載根目錄中解析主 shard 與 PLE shard，不假設單一 flat 或子目錄布局。
- `setup_seppia_qwen4.sh` 從 `/tmp/.hf_token` 讀取一次並隨即刪除；未提供 token 時走公開下載或 HF 命令既有登入狀態。
- `start_seppia_qwen4.sh` 將 log 寫入 `/content/seppia-server.log`、PID 寫入 `/content/seppia-server.pid`。
- Seppia 無 Authorization/API-key 介面；僅透過 loopback/SSH tunnel 使用，已由 OMP 驗證 `SEPPIA_512K_OMP_OK 391` 與 262K `SEPPIA_OMP_OK 391`。

### 2.5 冷啟動預熱（Warmup）要求
- 啟用 lazy PLE 後，**第一筆請求**會觸發 mmap 分頁與 CUDA graph 冷載入（實測 `35 tokens` prompt 耗時 ~90s、`0.89 tok/s`），第二筆起立即跳升至 ~114 tok/s。
- 每次部署驗收時**必須先送出至少一筆實測／預熱請求**，再交付給使用者手動使用。

### 2.6 模型 × context × KV → Colab GPU 估算（`kv_sizer.py`）

換模型（Inkling-2-Mini、gemma-4-26B-A4B 等）時，**先估再開機**，不要憑參數量猜。

```bash
./kv_sizer.py google/gemma-4-26B-A4B-it --ctx 131072 --weight-bits 4.5
./kv_sizer.py --all          # Qwen4-35B-A3B / gemma-4-26B-A4B / Inkling-2-Mini
```

工具直接向 HF 取 `config.json` 與參數總量，輸出三件事：KV 成長率、各 context × KV 格式的 KV 大小、以及每種組合可容納的 GPU。

**KV 只算「會保存歷史」的層。** 用 `num_hidden_layers` 全下去算會高估 2～6 倍：

| 層型 | 行為 | 計算 |
| :--- | :--- | :--- |
| `full_attention` | 每 token 成長 | `2(K+V) × kv_heads × head_dim × bytes × 層數 × ctx` |
| `sliding_attention` | 成長到 window 封頂 | 同上但 `min(ctx, window)` |
| `linear_attention` / SSM | 固定遞迴狀態 | 不隨 ctx 成長（工具未計，屬已知低估） |

**已驗證的三個基準模型**（權重位元與實測一致）：

| 模型 | 層型分布 | KV 成長率 | 權重 | 128K KV | 最大 ctx |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `Qwen/Qwen4-35B-A3B` | 10 full / 30 linear | 20 KB/tok | 29.8 GiB @4.5b | fp16 2.5 / fp8 1.3 GiB | 1,048,576 |
| `google/gemma-4-26B-A4B-it` | 5 full / 25 sliding(1024) | 40 KB/tok | 13.5 GiB @4.5b | fp16 5.0 / fp8 2.5 GiB | 262,144 |
| `thinkingmachines/Inkling-2-Mini` | 4 full / 20 sliding(1024) | 16 KB/tok | 24.6 GiB @8b | fp16 2.0 / fp8 1.0 GiB | 1,048,576 |

**GPU 選擇規則**（可用 VRAM 扣掉 1.5 GiB headroom 再比）：

1. **權重 + KV + 1.5 GiB ≤ 22 GiB** → L4（2.73 CU/hr，最划算）。
2. **裝不下但屬 MoE** → L4 仍可用，把專家 spill 到 host RAM；代價是每 token 走 PCIe。Qwen4 512K/seal2 實測 peak 21.08 GiB、decode 83.4 tok/s。
3. **要 fp16 KV 且總量 22–39 GiB** → A100-40（9.59 CU/hr），但 SM80 只能走 llama.cpp。
4. **要 fp16 KV 且超過 39 GiB** → A100-80（13.10 CU/hr，llama.cpp）或 G4（95 GiB，Seppia 可用）。
5. **G4 相容性注意**：SM120、Seppia 支援，但本帳號連續兩次 `HTTP 503`，公開資料顯示 2026-08 起僅 Pro+ 可選；不可視為隨時可得。

**與 KV 精度無關的成本**：MoE 的權重遠大於 KV。Qwen4 在 512K 時 KV（seal2）只佔 1.6 GiB，權重卻要 29.8 GiB——先看權重，再談 KV。

### 2.7 KV 精度：fp16 vs fp8 該怎麼選

| 格式 | 每元素 | 512K KV（Qwen4） | 品質 |
| :--- | ---: | ---: | :--- |
| `fp16`/`bf16` | 2 B | 10.0 GiB | 基準，無數化誤差 |
| `fp8`（q8_0） | 1 B | 5.0 GiB | 一般視為接近無損；長 context 下才有可測差異 |
| `int4`（q4_0） | 0.5 B | 2.5 GiB | 有可測退化，需 needle 測試驗證 |
| `seal2` | ~2.5 bit | 1.6 GiB | 記憶體吃緊時的保命選項，非預設 |

選擇順序：**能放 fp16 就用 fp16；放不下就 fp8；只有被 VRAM 逼到才降到 int4/seal2。** 具體判準是「在目標 context 下留 ≥1.5 GiB headroom 的最高精度」。

- **K 比 V 敏感**：K 直接進 softmax logits，量化誤差會放大到注意力權重。能分開設定時（llama.cpp `-ctk` / `-ctv`）優先保 K。
- **退化隨 context 放大**：短 prompt 幾乎測不出差異，長 context 的檢索任務才會現形。降到 int4 以下時必須做 needle-in-haystack 再上線。
- **降 KV 精度比降權重精度安全**：權重量化是全域影響，KV 量化只影響注意力聚合。

### 2.8 單卡輪替：一台 L4 依需求換模型

**為什麼不開兩台**：`L4` 每帳號只准一台（2.1），而 Qwen4（21.5 GiB）與 Inkling（19.8 GiB）加起來超過 24 GB，同一張卡也放不下。所以並行在硬體與配額兩層都不成立。

**做法**：同一台 L4、同一份 `/content`，兩個模型的權重都留在磁碟（Qwen4 31 GB + Inkling 20.2 GB ≈ 51 GB，`/content` 有 236 GB），切換只換伺服器程序。

```bash
./switch_model.sh inkling     # -> http://127.0.0.1:8098/v1
./switch_model.sh qwen4       # -> http://127.0.0.1:8097/v1
./switch_model.sh lamq14      # -> http://127.0.0.1:8099/v1（LookAtMyQuant 14.7 GB，推薦）
./switch_model.sh lamq        # -> http://127.0.0.1:8099/v1（LookAtMyQuant 3.5 GB split，很慢）
```

- 切換成本是**啟動時間**，不是下載時間：Qwen4 ready 65.3 s、Inkling ready 36.3 s、lamq 約 90 s（含 Triton/FWHT 編譯）。
- 每個模型**監聽不同埠**（30000 / 30001 / 30002），`tunnel.sh` 用同一條 SSH 同時轉發三者。沒在跑的那個埠會 `connection refused`，這是正常的，不是故障。
- 兩個 lamq 版本**共用 30002**：同一時間只會有一個在跑，omp 用兩組 provider（`qwen4-lamq14-colab`、`qwen4-lamq-colab`）區分。
- 每次開新 session 都要重跑 setup 腳本（`/content` 隨 stop 消失）：Qwen4 約 3 分鐘、Inkling 約 1 分鐘、LookAtMyQuant 3.5 GB split 約 1.5 分鐘、14.7 GB 約 2 分鐘（GCP 直拉實測）。lamq 安裝預設走快路徑約 10 秒（完整安裝約 25 分鐘，見 2.9）。

**Inkling-2-Mini 實測（2026-12-09，L4）**：

| 項目 | 值 |
| :--- | :--- |
| 啟動指令 | `--drafter none --quant kv=seal2,dense=int8 --ctx 524288` |
| ready | 36.3 s |
| VRAM | 19,808 MiB / 23,034 MiB |
| 權重 parking | 13.3 GB |
| model id | `thinkingmachines/Inkling-2-Mini` |
| `/v1/models` | `max_model_len: 524288` |
| omp E2E | `INKLING_COLAB_OK`、17 × 23 = 391、23.7 s（含推理） |

官方對照值：512K 純解碼 19.5 GiB、1M + Hybrid DSpark 22.4 GiB（後者尚未實測，指令為 `DRAFTER=hybrid CTX_SIZE=1048576`）。

**注意**：Inkling 是 reasoning model，`max_tokens` 太小（例如 128）會全部用在 `reasoning_content`，`content` 會是空的——不是伺服器壞了。

**omp 搭配 Inkling 的實測（2026-12-09）**：

- omp 送出的 prompt 達 **32,449 token**（自帶 system prompt 與工具定義），所以 prefill 時間不可忽略；這不是模型胖，是 harness 大。
- Seppia 是**單一生成槽**：請求在第一筆生成還沒結束時進來，會回 **HTTP 503 `server busy`（`retry-after-ms=1000`）**。omp 會自己重試，使用者只會覺得慢。
- 純解碼實測 **51–63 tok/s**（`--drafter none`）；prompt 重用有效（`reuse=parked reused=32193`）。
- 同樣一句「17 × 23」的 omp 端對端，實測出現 23.7 s 與 2–8 分鐘兩種結果：差別在 omp 讓它產生多少推理，不是伺服器快慢。因此 `inkling-colab` 在 omp 設定裡把 `maxTokens` 降到 **8192**、`thinking.defaultLevel` 設 `low`，避免單題燒掉數萬 token。

---

### 2.9 LookAtMyQuant（lamq）：自訂打包格式與實測瓶頸

**格式**：`shinmegamiboson/*-LookAtMyQuant-*` 不是 GGUF，也不是 safetensors 整檔，而是作者自訂的 `qwen4-packed-1` / `qwen4-packed-1-split`：

- `layer_XX_packed.safetensors`：dense 層、輸出頭、最熱門的 routed expert（常駐記憶體／VRAM）。
- `layer_XX_cold.bin`：cold expert，runtime 用 `os.pread` **每 token 從磁碟串流**，只有 256 MB LRU 快取。
- `ple_ngram.bin`：約 6.7 GB 的 Layer-1 n-gram 事實表，預設也從磁碟查；`--ple-ram-mb` 可釘在 RAM。

所以 Seppia、llama.cpp 都吃不下，只能用官方的 `lamq` runtime。

**安裝代價與快路徑**：`uv pip install "lookatmyquant[cuda] @ git+…"` 會釘 `torch==2.14.0` 與整套 NVIDIA CUDA wheel（cu130，約 6 GB）。Colab 對 PyPI 只有 ~5 MB/s，2026-12-11 實測完整安裝約 **25 分鐘**。
- **快路徑已驗證（2026-12-11）**：Colab 預裝 `torch 2.14.1+cu130`、`transformers 5.24.1`、`safetensors 0.8.0`。用 `uv venv --system-site-packages` 借系統 torch，再 `uv pip install --no-deps "lookatmyquant[cuda] @ git+…"` 只裝本體，另補 `ninja pillow huggingface_hub`，**實測約 10 秒、venv 25–54 MB**。`setup_lamq_qwen4.sh` 預設 `LAMQ_INSTALL_MODE=auto`：先試快路徑並跑 smoke test（`lamq --help`、`torch.cuda.is_available()`、`import runtime_cuda.qwen4.model`），不過就自動退回完整安裝；也可強制 `LAMQ_INSTALL_MODE=full`。
- 快路徑與完整安裝的效能一致（14.7 GB：解碼 18.9/36.2 tok/s vs 20.0/35.5，omp E2E 3m07s vs 2m44s），且兩種格式（`qwen4-packed-1`、`-split`）都實測可生成；FWHT 快路徑正常（log 無 `FWHT unavailable`）。
- 注意版本落差：系統 `transformers 5.24.1` 新於上游釘版 `5.16.1`，`lamq` 已升級到 0.7.0；日後若 import 或 serve 出現相容問題，smoke test 只擋「裝完就壞」，執行期壞掉要靠 `LAMQ_INSTALL_MODE=full` 保底。
- Colab 的 `python3.13` 沒有可用 `ensurepip`，所以**不能用 `python -m venv`**，必須用 `uv venv`（VM 已預裝 `/usr/local/bin/uv`）。
- `ninja` 必須在 PATH，否則 CUDA FWHT 會退回較慢的 Triton（`start_lamq_qwen4.sh` 會把 venv 的 `bin` 加進 PATH）。

**實測結論（2026-12-11，L4）**：

| 版本 | VRAM | 解碼 | prefill | omp E2E |
| :--- | ---: | ---: | ---: | ---: |
| 14.7 GB（`qwen4-packed-1`，14.6 GB 權重全在 VRAM） | 14,952 MiB | 20–35 tok/s | 183–189 tok/s | 2m44s |
| 3.5 GB split（`stage6_3p5_10p6gb`，mobile flash split） | 3,892 MiB | **1.1–1.5 tok/s** | — | **21m24s** |

- 3.5 GB split 慢的原因**不是磁碟**：`dd iflag=direct` 4.6 GB/s、隨機 4 KB `pread` 1.2 GB/s、`read_bytes`（真正讀碟）為 0（全在頁快取）。GPU 使用率只有 9–14%，`rchar` 約 234 MB/s → 瓶頸在 CPU 端逐 token 串流／攤平 cold expert。它是為 8 GB 手機設計的，雲端 GPU 反而閒著。
- `--router-mode fast`（59.3 MB/token）只讓它從 1.14 變成 1.3–1.5 tok/s，沒有實質幫助。
- 14.7 GB 版的 7 GB n-gram 表仍要查，`--ple-ram-mb 8000` 把它釘進 52 GiB 主機 RAM。
- omp 單輪 2–3 分鐘是 **32K prompt 的 prefill**（約 3 分鐘）造成，不是解碼；`--prefill-chunk 0` 與 512 量測幾乎相同（189 vs 183 tok/s）。
- 兩個版本的 4-bit 品質不同：14.7 GB 為 88.59%，3.5 GB split 的 `stock` 是 85.17%、`fast` 只有 74.90%。

**選型建議**：L4 有 24 GB，直接跑 14.7 GB 版；3.5 GB split 只在「單卡記憶體吃緊」或要重現行動裝置行為時才有意義。

---

## 3. 防 Colab 閒置回收（Keepalive）與 Detached 執行規範

1. **Detached 背景程序不會阻止 Colab 回收 VM**：
   - `llama-server`、`cloudflared` 等以 `start_new_session=True` 脫離啟動的 OS 程序，不會更新 Jupyter kernel 的活動狀態。
   - **實測結果**：Jupyter kernel 呈現 `IDLE` 約 **20 分鐘**後，Colab 會直接回收整台 VM（`trycloudflare` 回傳 HTTP `530`，`colab sessions` 歸零）。
   - **但 2026-12-09 觀察到反例**：keepalive 在 08:56 達上限退出後，VM 仍存活到 11:56（逾 3 小時），期間 kernel 完全閒置、`usage` 持續以 2.73 CU/hr 計費，`/v1/models` 仍回 200。當時有一條 SSH 隧道掛著。所以「20 分鐘必回收」不是通則，**但也不要靠它**——照樣開 keepalive，因為回收一旦發生就是整台消失。
2. **必須啟用本機心跳腳本 `keepalive.sh`**：
   - 每 3 分鐘（`INTERVAL_SEC=180`）透過 `colab exec -f .keepalive_probe.py --timeout 20` 執行輕量 `print("keepalive")` 以維持 kernel 活動。
   - **每次 ping 都套硬性超時**（`PING_TIMEOUT=45`，以 `perl -e 'alarm shift; exec @ARGV'` 實作）。`colab exec` 自己的 `--timeout` 不一定會砍掉卡住的請求，沒有外層 alarm 時心跳會永久停在那一行。
   - **安全上限硬性規定**：預設 **`MAX_MINUTES=60`（最多 1 小時）**，避免遺忘停機導致整晚燒毀 Compute Units；連續 `FAIL_LIMIT=5` 次失敗（或 VM 已 `colab stop`）時自動退出。
   - 啟動範例：`nohup bash /Volumes/Samsung970EVOPlus/dev-projects/qwen4-colab/keepalive.sh >/dev/null 2>&1 &`
3. **禁止阻塞 `colab exec`**：
   - 所有安裝、模型下載、推論伺服器與隧道啟動，一律使用 `subprocess.Popen(..., start_new_session=True)` 寫入獨立 `.log` 與 `.pid` 檔，以短命令或定時器查看進度，避免 WebSocket 斷線卡死。
   - **遠端 kernel 是單執行緒**：只要有一個 cell 在跑長迴圈，後續所有 `colab exec` 全部排在它後面，看起來就像「WebSocket 卡住」。這是本專案實際踩過的坑——`watch_setup.py` 的 45 分鐘等待迴圈把整個 kernel 佔死，連 keepalive 都被拖住。**永遠不要在 `exec` 裡寫等待迴圈**，要等待就等「狀態檔」。
4. **開機階段用 SSH 當控制通道**：
   - `colab exec` 走 Jupyter WebSocket，容易卡；`ssh colab-qwen4 '<cmd>'` 單發命令穩定得多，且不受 kernel 忙碌影響。
   - 但 Colab 每個 runtime **只允許 1 條並行 SSH**：`tunnel.sh` 啟動後 SSH 槽被佔用，之後的維運就只剩 `colab exec`（配硬性超時）。因此順序固定為 **SSH 完成 setup / 啟動 / 等到 ready → 最後才開 tunnel**。
   - 遇到 `HTTP 429 another colab ssh is connected` 時，先確認沒有殘留的探測連線，等待數十秒再重試；不要立刻改用 Quick Tunnel。
5. **完成訊號只認狀態檔與 HTTP，不認 PID**：
   - `os.kill(pid, 0)` 對殭屍程序仍會成功，用「PID 還活著」判斷 setup 是否結束會誤判。改為讓任務收尾時寫 `/content/setup.rc`（`echo $? >`），等待端只等該檔出現。
   - 服務是否可用一律以外部行為判定：`curl 127.0.0.1:8097/v1/models` 回 `200`，以及 `omp -p ...` 真的回得出答案。程序在不在只是輔助資訊。

---

## 4. 網路隧道策略（SSH 優先、嚴禁依賴免費 Quick Tunnel）

1. **首選：比照 `colab-comfyui-deployer` 使用 SSH `-C -L` 壓縮本地轉發**：
   - 使用 `/Users/yhsung/.agents/skills/colab-comfyui-deployer/scripts/setup_ssh_config.sh --session qwen4 --port 8097 --remote-port 30000` 寫入 `~/.ssh/config`（`Host colab-qwen4`，共用 `~/.ssh/colab_ed25519`），並透過 `./tunnel.sh` 用**同一條 SSH 同時轉發** 遠端 `30000 → 本機 8097`（Qwen4）、`30001 → 本機 8098`（Inkling）與 `30002 → 本機 8099`（LookAtMyQuant）。
   - **macOS 沒有 `setsid`**：`nohup ./tunnel.sh &` 會在啟動它的 shell 結束時一起被收掉（日誌空白、`lsof` 看不到 `8097`）。要脫離請用 `python3 -c 'import subprocess; subprocess.Popen(["/bin/bash","tunnel.sh"], start_new_session=True, stdout=open("tunnel.log","ab"), stderr=subprocess.STDOUT)'`。
   - **開機後先單測 SSH 權限**：執行 `/Users/yhsung/.local/bin/colab ssh -s qwen4 -- echo ok`。
   - **單連線限制**：Colab 同一運行時通常限制最多 **1 條**並發 SSH 連線（開第二條會回 HTTP `429`）；唯一的 SSH 連線專留給 `./tunnel.sh`，遠端維運與檢查一律走 `colab exec -s qwen4`。
2. **已知坑：`colab ssh` 可能遇到 `HTTP 403 Forbidden`**：
   - 稍早於 `us-east1` A100（`sub: 2, subTier: 1`）實測 `colab ssh` 遭到代理拒絕：
     `[colab] Forbidden (HTTP 403): the server refused this request; the runtime-proxy token may lack permission for this action.`
   - 若重開機仍遇 403，不可直接改回免費 Quick Tunnel 作為長期方案。
3. **嚴禁把 `trycloudflare.com` Quick Tunnel 當作主力方案**：
   - 免費 `trycloudflare.com` Quick Tunnel 有 **最多 200 次請求** 等速率／次數限制，Agentic 多輪工具呼叫極易觸頂斷線，僅可作為單次臨時煙霧測試。
   - 若 SSH 確認不可用，應改用：
     - **Tailscale（ephemeral auth key）**：私網點對點直連、無請求上限、不暴露公網；或
     - **Cloudflare Named Tunnel（需自備 Tunnel Token）**：固定網域、無 Quick Tunnel 200 req 限制。
4. **公網暴露安全強制要求**：
   - 凡透過非本機回環方式暴露 `llama-server`，**必須**於啟動參數帶入隨機生成的 `--api-key`，並於驗收時確認未帶金鑰請求 `/v1/models` 回傳 `401`。

---

## 5. OMP（oh-my-pi）設定、驗收與安全收尾規範

### 5.1 正確的設定檔路徑與格式
- `omp` 實際讀取 **`~/.omp/agent/models.yml`**（注意目錄為單數 **`agent`**，並非 `agents`）。
- 編輯時保留既有 provider（`kev`、`strata`、`inkling`），權限維持 `0600`，`id` 須與 `/v1/models` 回傳的 `--alias`（`Qwen/Qwen4-35B-A3B`）完全一致：
  ```yaml
    qwen4-colab:
      baseUrl: http://127.0.0.1:8097/v1   # 若改走 TLS 隧道則填對應 HTTPS /v1
      api: openai-completions
      auth: none                           # 若啟用 --api-key 改用 apiKey: <KEY>
      models:
        - id: Qwen/Qwen4-35B-A3B
          name: Qwen4-35B-A3B (Colab llama.cpp)
          input: [text, image]             # 若未載入 mmproj 改為 [text]
          contextWindow: 65536
          maxTokens: 32768
          reasoning: true
          supportsTools: true
  ```

- **單卡輪替需要四組 provider**，分別指向對應的埠。`id` 必須與該模型伺服器 `/v1/models` 回的 `id` 一致，否則 omp 會找不到模型：
  ```yaml
    qwen4-colab:                          # 8097 -> 遠端 30000
      baseUrl: http://127.0.0.1:8097/v1
      api: openai-completions
      auth: none
      models:
        - id: Qwen/Qwen4-35B-A3B
          name: Qwen4-35B-A3B (Seppia Colab L4)
          input: [text]
          contextWindow: 524288           # 實測 max_model_len
          maxTokens: 32768
          reasoning: true
          supportsTools: true
    inkling-colab:                        # 8098 -> 遠端 30001
      baseUrl: http://127.0.0.1:8098/v1
      api: openai-completions
      auth: none
      models:
        - id: thinkingmachines/Inkling-2-Mini
          name: Inkling-2-Mini (Seppia Colab L4)
          input: [text]
          contextWindow: 524288
          maxTokens: 32768
          reasoning: true
          supportsTools: true
    qwen4-lamq14-colab:                   # 8099 -> 遠端 30002（14.7 GB 版）
      baseUrl: http://127.0.0.1:8099/v1
      api: openai-completions
      auth: none
      models:
        - id: shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.7GB
          name: Qwen4-35B-A3B LookAtMyQuant 14.7GB (lamq Colab L4)
          input: [text]
          contextWindow: 131072
          maxTokens: 8192
          reasoning: true
          supportsTools: true
    qwen4-lamq-colab:                     # 8099 -> 遠端 30002（3.5 GB split，與上者互斥）
      baseUrl: http://127.0.0.1:8099/v1
      api: openai-completions
      auth: none
      models:
        - id: shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB
          name: Qwen4-35B-A3B LookAtMyQuant 3.5GB split (lamq Colab L4)
          input: [text]
          contextWindow: 131072
          maxTokens: 8192
          reasoning: true
          supportsTools: true
  ```
- 沒在服務的那一組 provider，呼叫時會 `connection refused`（該埠沒有伺服器）。這是輪替的正常狀態，不是設定錯誤。
- **這份設定也納入版控**：`profiles/omp-models.yml` 是完整 profile，`profiles/install_omp_profile.sh install|restore` 負責安裝與還原（安裝前備份成 `models.yml.bak`，一律 0600）。
  - `omp` 只讀 `~/.omp/agent/models.yml`；改了 provider 要同步回 profile，反之亦然。
  - **repo 是 public，金鑰不得進版控**：profile 內只放 `REPLACE_WITH_STRATA_API_KEY`，安裝時依序取 `$STRATA_API_KEY` → `profiles/.env`（未版控、0600、只逐行解析不 `source`）注入；兩者都沒有才中止，避免裝出「看起來正常、其實 401」的設定。
  - `strata-colab` 的 `baseUrl` 是 Quick Tunnel，每次重開都變；貼新 URL 後先確認 `/v1/models` 回 200。

### 5.2 端到端驗收清單
1. 本機檢查 `GET /v1/models` 回傳 `200` 且包含 `Qwen/Qwen4-35B-A3B`（若啟用 `--api-key`，未帶金鑰須回 `401`）。
2. 送出測試請求驗證 `reasoning_content` 與最終 `content` 正確分離，同時完成冷啟動預熱。
3. 執行 `omp` 非互動端對端測試確認整合無誤：
   ```bash
   omp -p --no-session --model qwen4-colab/Qwen/Qwen4-35B-A3B "Reply with QWEN4_COLAB_OK and the result of 17 * 23."
   omp -p --no-session --model inkling-colab/thinkingmachines/Inkling-2-Mini "Reply with INKLING_COLAB_OK and the result of 17 * 23."
   omp -p --no-session --model qwen4-lamq14-colab/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.7GB "Reply with LAMQ14_COLAB_OK and the result of 17 * 23."
   ```
   - lamq 的 14.7 GB 版單輪約 **2 分 44 秒**（32K prompt 的 prefill 佔大部分），屬正常，不要當成卡住。
   - 3.5 GB split 的同一條命令實測 **21 分 24 秒**，只建議當格式驗證用。
4. **數學題之外還要跑 `omp bench`**：用 `./bench_omp.sh qwen4|inkling|lamq|lamq14` 一次做完數學題與 bench（chat profile 預設 3 runs、JSON 存 `bench-<name>.json`）。判讀規則：數學題是硬門檻；bench 至少一筆成功才算過，單槽伺服器 busy 的 failure 先自動重試 1 次，仍有 failure 但有成功紀錄時記 WARNING 放行（`BENCH_STRICT=1` 可收緊成硬門檻）。
   - lamq 14.7 GB 實測基準（2026-12-11，L4）：`generationTps` 約 **40 tok/s** 且穩定；但 chat bench 連續請求有固定模式——第 1 筆 TTFT 約 1.0 秒、第 2 筆約 16.8 秒、第 3 筆回 `503 model is busy`（關閉 `--prompt-cache` 後一樣，不是快取造成）。看 lamq 數字以 `generationTps` 為準，`TTFT_p50`/`prefillTps` 會被這個模式污染，不要直接跟 Seppia 數字比。
   - 需要更細的量測時直接用 `omp bench` 的其他 profile（`generation` 看持續解碼、`prefill` 看輸入處理、`mix` 輪替三者），`bench_omp.sh` 也接受 `PROFILE=`/`RUNS=`/`MAX_TOKENS=` 覆寫。
5. **輪替後只驗「當前模型」那一組**：`./switch_model.sh inkling` 成功時會自己印出 8098 的 `/v1/models`；另一埠 `connection refused` 屬正常。
6. **切換要當成會失敗的動作**：`colab exec` 偶發 `RuntimeError: Connection was lost.`，此時遠端完全沒執行（2026-12-09 實測一次，Inkling 原封不動還在跑）。`switch_model.sh` 因此內建 3 次重試，且只用外部的 `/v1/models` 200 判定成功，不信 exec 的輸出。

### 5.3 憑證零留存與停機止費
- **憑證衛生**：`HF_TOKEN` 與 `LLAMA_API_KEY` **嚴禁硬編碼**於專案腳本或文件中；應寫入權限 `0600` 的遠端 `/tmp/.hf_token`／`/tmp/.llama_api_key`，由 `start_llama_qwen4.sh` 讀入環境後立刻 `rm -f` 刪除。
- **停機止費**：測試結束務必執行以下指令釋放 Colab GPU 並確認計費歸零（`keepalive.sh` 亦會於連續 3 次失敗後自動結束）：
  ```bash
  /Users/yhsung/.local/bin/colab stop -s qwen4
  /Users/yhsung/.local/bin/colab usage
  ```
