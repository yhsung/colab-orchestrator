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
  - `tunnel.sh`：本機 SSH 壓縮端口轉發腳本（`ssh -C -N -L 127.0.0.1:8097:127.0.0.1:30000 -o ExitOnForwardFailure=yes colab-qwen4`）。
  - `keepalive.sh`：本機 Colab Jupyter kernel 心跳防回收腳本（預設每 `240s` ping 一次、實測 VM 使用時已設 `MAX_MINUTES=240`；連續失敗 3 次自動退出）。

---

## 2. Colab GPU、配額與推論引擎／量化選型（2026-12-04 實測）

### 2.1 Colab 機型配額與可用性觀察
- **`H100`（80 GB）**：此帳號無 H100 配額／權限（`Backend rejected accelerator 'H100'`），不要直接排入主路徑。
- **`G4`（RTX PRO 6000 96 GB）、`A100`（40/80 GB）、`L4`（24 GB）**：受限於區域庫存與時段，建機時可能回傳 `HTTP 503 Service Unavailable`。開機失敗應保留乾淨狀態（確認 `colab usage` 為 `0.00/hr`）再切換備案。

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
| **A100-80GB** | 80 GB HBM2e / ~83 GiB | ~5.4–10.6 | `ggml-org/Qwen4-35B-A3B-GGUF:Q8_0`、`-c 131072` | 規劃配置（依 `nvidia-smi` 顯存判斷切換，尚未於 80 GB 機型實測）。 |
| **L4-24GB** | 24 GB GDDR6 / ~52 GiB | ~2.33 | llama.cpp `UD-IQ4_XS`、`-c 65536 -ctk q8_0 -ctv q8_0`、`ENABLE_MTP=0` | **尚未實機驗證**（若 OOM 退回 `-c 32768 --no-mmproj` 或 `-fit on`）。 |
| **L4-24GB (Seppia)** | 24 GB GDDR6 / SM89 | ~2.33 | Seppia v0.5.0、UD-IQ4_XS、DFlash2、`seal2`、預設 `--ctx 524288 --vram-budget 22gb`；262K fallback `20gb` | 已在 Colab 實機驗證：512K ready 54.2s、peak 21624MiB；262K peak 20542MiB、TTFT 0.540s、decode 83.4 tok/s、accept 2.10/rnd；OMP tunnel 通過。 |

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

---

## 3. 防 Colab 閒置回收（Keepalive）與 Detached 執行規範

1. **Detached 背景程序不會阻止 Colab 回收 VM**：
   - `llama-server`、`cloudflared` 等以 `start_new_session=True` 脫離啟動的 OS 程序，不會更新 Jupyter kernel 的活動狀態。
   - **實測結果**：Jupyter kernel 呈現 `IDLE` 約 **20 分鐘**後，Colab 會直接回收整台 VM（`trycloudflare` 回傳 HTTP `530`，`colab sessions` 歸零）。
2. **必須啟用本機心跳腳本 `keepalive.sh`**：
   - 每 4 分鐘（`INTERVAL_SEC=240`）透過 `colab exec -s qwen4 --timeout 30` 執行輕量 `print("keepalive")` 以維持 kernel 活動。
   - **安全上限硬性規定**：預設 **`MAX_MINUTES=60`（最多 1 小時）**，避免遺忘停機導致整晚燒毀 Compute Units；當 `colab stop -s qwen4` 或 VM 消失導致連續 3 次失敗時自動退出。
   - 啟動範例：`nohup bash /Volumes/Samsung970EVOPlus/dev-projects/qwen4-colab/keepalive.sh >/dev/null 2>&1 &`
3. **禁止阻塞 `colab exec`**：
   - 所有安裝、模型下載、推論伺服器與隧道啟動，一律使用 `subprocess.Popen(..., start_new_session=True)` 寫入獨立 `.log` 與 `.pid` 檔，以短命令或定時器查看進度，避免 WebSocket 斷線卡死。

---

## 4. 網路隧道策略（SSH 優先、嚴禁依賴免費 Quick Tunnel）

1. **首選：比照 `colab-comfyui-deployer` 使用 SSH `-C -L` 壓縮本地轉發**：
   - 使用 `/Users/yhsung/.agents/skills/colab-comfyui-deployer/scripts/setup_ssh_config.sh --session qwen4 --port 8097 --remote-port 30000` 寫入 `~/.ssh/config`（`Host colab-qwen4`，共用 `~/.ssh/colab_ed25519`），並透過 `./tunnel.sh` 將遠端 `127.0.0.1:30000` 轉發至本機 `127.0.0.1:8097`。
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

### 5.2 端到端驗收清單
1. 本機檢查 `GET /v1/models` 回傳 `200` 且包含 `Qwen/Qwen4-35B-A3B`（若啟用 `--api-key`，未帶金鑰須回 `401`）。
2. 送出測試請求驗證 `reasoning_content` 與最終 `content` 正確分離，同時完成冷啟動預熱。
3. 執行 `omp` 非互動端對端測試確認整合無誤：
   ```bash
   omp -p --no-session --model qwen4-colab/Qwen/Qwen4-35B-A3B "Reply with QWEN4_COLAB_OK and the result of 17 * 23."
   ```

### 5.3 憑證零留存與停機止費
- **憑證衛生**：`HF_TOKEN` 與 `LLAMA_API_KEY` **嚴禁硬編碼**於專案腳本或文件中；應寫入權限 `0600` 的遠端 `/tmp/.hf_token`／`/tmp/.llama_api_key`，由 `start_llama_qwen4.sh` 讀入環境後立刻 `rm -f` 刪除。
- **停機止費**：測試結束務必執行以下指令釋放 Colab GPU 並確認計費歸零（`keepalive.sh` 亦會於連續 3 次失敗後自動結束）：
  ```bash
  /Users/yhsung/.local/bin/colab stop -s qwen4
  /Users/yhsung/.local/bin/colab usage
  ```
