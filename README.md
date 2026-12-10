# colab-orchestrator

在 Google Colab 的**一台 L4（24 GB）**上跑大型 MoE 模型，並透過 SSH 隧道接到本機的 [`omp`](https://github.com/yhsung)（oh-my-pi）。

目前支援四個後端（Seppia ×2、LookAtMyQuant ×2），以**單卡輪替**共用同一張卡：

| 模型 | 引擎 / 量化 | Context | 實測 VRAM | 本機埠 |
| :--- | :--- | ---: | ---: | ---: |
| `Qwen/Qwen4-35B-A3B` | Seppia v0.5.0、UD-IQ4_XS、DFlash2、`seal2` | 524,288 | 21,624 MiB | 8097 |
| `thinkingmachines/Inkling-2-Mini` | Seppia v0.5.0、safetensors、`dense=int8`、`seal2` | 524,288 | 19,808 MiB | 8098 |
| `…LookAtMyQuant-14.7GB` | lamq（CUDA）、權重全在 VRAM | 131,072 | 14,952 MiB | 8099 |
| `…LookAtMyQuant-3.5-10.6GB` | lamq（CUDA）、mobile flash split | 131,072 | 3,892 MiB | 8099 |

**LookAtMyQuant 那兩個是「自訂打包格式」，不是 GGUF 也不是 safetensors 整檔**：每層 `layer_XX_packed.safetensors`（dense + 熱門 expert）加上 `layer_XX_cold.bin`（cold expert，用 `os.pread` 從磁碟串流），另有 6.71 GB 的 Layer-1 n-gram 表。要用作者自己的 `lamq` runtime，Seppia/llama.cpp 都吃不下。

兩者的實測差距很大，選型時直接看這張表：

| 版本 | 解碼 | omp 端對端（32K prompt） | 備註 |
| :--- | ---: | ---: | :--- |
| **14.7 GB**（全在 VRAM） | 20–35 tok/s | **2 分 44 秒** | prefill 183–189 tok/s；本專案推薦 |
| **3.5 GB flash split** | 1.1–1.5 tok/s | 21 分 24 秒 | GPU 使用率只有 9–14%，卡在 CPU 串流 cold expert |

## 為什麼是「輪替」而不是「兩台」

- 這個帳號**可以同時持有 2 台 VM**，但 **L4 每帳號只准一台**：已有 L4 時再 `colab new --gpu L4` 會連回 `Allocation refused (precondition failed)`；同一時段 `--gpu T4` 卻一次就配置成功，所以限制在加速器層級。
- 兩個模型加起來 41 GiB，24 GB 一張卡也放不下。

所以設計成：**同一台 VM、兩份權重都留在 `/content`**，切換只換伺服器程序（Qwen4 ready 65 s、Inkling ready 36 s），不重下權重。

## 檔案

| 檔案 | 用途 |
| :--- | :--- |
| `setup_seppia_qwen4.sh` | 裝 Seppia v0.5.0（驗 SHA-256、SM86/89/120、driver ≥ 525）＋下載 Qwen4 UD-IQ4_XS 與 DFlash2 |
| `start_seppia_qwen4.sh` | 啟動 Qwen4（512K、`seal2`、`--vram-budget 22gb`），監聽 `127.0.0.1:30000` |
| `setup_seppia_inkling.sh` | 裝同一版 Seppia ＋下載 Inkling-2-Mini（20.2 GB），完成寫 `/content/inkling-setup.rc` |
| `start_seppia_inkling.sh` | 啟動 Inkling（`kv=seal2,dense=int8`、512K），監聽 `127.0.0.1:30001` |
| `switch_model.sh` | **輪替入口**：`./switch_model.sh qwen4\|inkling\|lamq\|lamq14` |
| `setup_lamq_qwen4.sh` | 建 uv venv（預設借系統 torch 的快路徑，約 10 秒；失敗自動退回完整安裝）、下載 LookAtMyQuant 打包權重（預設 3.5 GB split） |
| `start_lamq_qwen4.sh` | 啟動 `lamq serve`（`--device cuda`、`--ple-ram-mb 8000`），監聽 `127.0.0.1:30002` |
| `tunnel.sh` | 一條 SSH 同時轉發 `8097→30000`、`8098→30001`、`8099→30002` |
| `keepalive.sh` | 本機心跳，防止 Colab 回收閒置 VM（硬性 timeout，避免卡死） |
| `kv_sizer.py` | 換模型前先估 VRAM：依層型、context、KV 格式推算可容納的 GPU |
| `setup_llama_qwen4.sh` / `start_llama_qwen4.sh` | A100（SM80，Seppia 不支援）的 llama.cpp 備援路線 |
| `tests/` | Seppia 安裝與啟動的契約測試 |
| `profiles/` | 版控用的 omp 測試 profile 與安裝腳本 |
| `reports/` | 實測報告 |

## 快速開始

```bash
# 1) 開一台 L4（session 名稱沿用 qwen4；它就是那唯一的 L4 槽）
colab new -s qwen4 --gpu L4

# 2) 在 VM 上裝引擎與權重（之後可自由輪替；完成看 /content/*-setup.rc）
#    透過 SSH 以 detached 方式執行；靠 SSH 的話要在最後才開 tunnel（單一 SSH 限制）
bash setup_seppia_qwen4.sh
bash setup_seppia_inkling.sh
bash setup_lamq_qwen4.sh          # 18.56 GB，3.5 GB flash split

# 同一個腳本可以換 repo 再跑一次，把 14.7 GB 版本也抓下來
MODEL_REPO=shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.7GB \
MODEL_ROOT=/content/lamq-qwen4-14 RC_FILE=/content/lamq14-setup.rc \
  bash setup_lamq_qwen4.sh        # 21.69 GB

# 3) 本機開隧道（macOS 沒有 setsid，用 python 脫離才不會被 shell 收掉）
python3 -c 'import subprocess; subprocess.Popen(["/bin/bash","tunnel.sh"], start_new_session=True,
  stdout=open("tunnel.log","ab"), stderr=subprocess.STDOUT)'

# 4) 選一個模型
./switch_model.sh inkling      # -> http://127.0.0.1:8098/v1
./switch_model.sh qwen4        # -> http://127.0.0.1:8097/v1
./switch_model.sh lamq14       # -> http://127.0.0.1:8099/v1（推薦）
./switch_model.sh lamq         # -> http://127.0.0.1:8099/v1（3.5 GB split，很慢）
```

`switch_model.sh` 會停掉現有 `seppia serve`、啟動目標模型，並**只以 `/v1/models` 回 200 判定成功**（`colab exec` 偶發斷線時那段其實沒執行，所以內建 3 次重試）。

## 接到 omp

`~/.omp/agent/models.yml`（目錄是單數 `agent`），兩組 provider 指向各自的埠：

```yaml
  qwen4-colab:
    baseUrl: http://127.0.0.1:8097/v1
    api: openai-completions
    auth: none
    models:
      - id: Qwen/Qwen4-35B-A3B
        name: Qwen4-35B-A3B (Seppia Colab L4)
        input: [text]
        contextWindow: 524288
        maxTokens: 32768
        reasoning: true
        supportsTools: true

  inkling-colab:
    baseUrl: http://127.0.0.1:8098/v1
    api: openai-completions
    auth: none
    models:
      - id: thinkingmachines/Inkling-2-Mini
        name: Inkling-2-Mini (Seppia Colab L4)
        input: [text]
        contextWindow: 524288
        maxTokens: 8192          # 推理模型，避免單題燒掉數萬 token
        reasoning: true
        supportsTools: true
        thinking:
          mode: effort
          efforts: [low, high]
          defaultLevel: low

  # 兩個 lamq provider 共用 8099，同一時間只會有一個在跑
  qwen4-lamq14-colab:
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
        thinking:
          mode: effort
          efforts: [low, high]
          defaultLevel: low

  qwen4-lamq-colab:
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
        thinking:
          mode: effort
          efforts: [low, high]
          defaultLevel: low
```

`id` 必須與該模型伺服器 `/v1/models` 回傳的 `id` 一致。沒在服務的那一組呼叫時會 `connection refused`，這是輪替的正常狀態。

```bash
omp -p --no-session --model qwen4-colab/Qwen/Qwen4-35B-A3B "Reply with QWEN4_COLAB_OK and 17 * 23."
omp -p --no-session --model inkling-colab/thinkingmachines/Inkling-2-Mini "Reply with INKLING_COLAB_OK and 17 * 23."
omp -p --no-session --model qwen4-lamq14-colab/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.7GB "Reply with LAMQ14_COLAB_OK and 17 * 23."
omp -p --no-session --model qwen4-lamq-colab/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB "Reply with LAMQ_COLAB_OK and 17 * 23."
```

佈建完成後的驗收除了上面任一一題數學題，再跑 `omp bench` 量 TTFT 與解碼速度。`bench_omp.sh` 把兩步包成一次指令（數學題是硬門檻，bench 至少一筆成功才算過；單槽 busy 的 failure 會自動重試 1 次，仍失敗記 WARNING）：

```bash
./bench_omp.sh lamq14    # 數學題 + omp bench（chat, 3 runs），JSON 存 bench-lamq14.json
./bench_omp.sh qwen4     # 換成任一目前在跑的後端：qwen4 | inkling | lamq | lamq14
```

lamq 的 bench 數字判讀要注意：連續請求第 2 筆 TTFT 固定約 16.8 秒、第 3 筆回 `503 busy`，但解碼速度穩定（14.7 GB 實測 `generationTps` 約 40 tok/s）。以 `generationTps` 為準，TTFT 數字大的那個值是伺服器特性不是模型變慢。

### 設定也納入版控

完整設定有一份在 [`profiles/omp-models.yml`](profiles/omp-models.yml)，當作特殊測試用的 profile。`omp` 本身仍只讀 `~/.omp/agent/models.yml`，兩者靠安裝腳本同步：

```bash
# 一次設定金鑰（未版控、0600），之後直接 install 就能用
printf 'STRATA_API_KEY=<key>\n' > profiles/.env && chmod 600 profiles/.env

./profiles/install_omp_profile.sh install    # 備份現有 -> models.yml.bak，權限 0600
./profiles/install_omp_profile.sh restore    # 還原備份
```

**金鑰不進版控**：repo 是 public，profile 裡只放 `REPLACE_WITH_STRATA_API_KEY` 佔位符。安裝時依序取 `$STRATA_API_KEY`（環境變數優先）→ `profiles/.env`，兩者都沒有才中止，避免裝出一份「看起來正常、其實 401」的設定。`.env` 只做逐行 `KEY=VALUE` 解析、不 `source`，所以裡面有別的東西也不會被執行。

## 換模型前先估 VRAM

```bash
./kv_sizer.py google/gemma-4-26B-A4B-it --ctx 131072 --weight-bits 4.5
./kv_sizer.py --all          # Qwen4 / gemma-4-26B-A4B / Inkling-2-Mini
```

關鍵觀念：**KV 只長在「會保存歷史」的層上**。用 `num_hidden_layers` 全下去算會高估 2–6 倍——Qwen4 是 40 層裡只有 10 層 full attention（20 KB/token），其餘是固定狀態的 linear attention。

## 成本與收尾

- L4 實測 **2.73 CU/hr**；A100-40 9.59、A100-80（High-RAM）約 13.10。
- **Detached 背景程序不算 kernel 活動**，所以要靠 `keepalive.sh`；但 `colab exec` 的 `--timeout` 不一定砍得掉卡住的請求，每次 ping 都套硬性 alarm。
- 用完務必停機並確認歸零：

```bash
kill $(pgrep -f keepalive.sh) $(pgrep -f '8099:127.0.0.1:30002')
colab stop -s qwen4
colab usage      # 應為 0.00/hr、Active assignments: 0
```

`/content` 在 stop 後清空，下次開機權重要重下（GCP 直拉：Qwen4 約 3 分、Inkling 約 1 分、LookAtMyQuant 3.5 GB split 約 1.5 分、14.7 GB 約 2 分）。

## 已知限制

- **只有一個生成槽**：Seppia 在生成中收到新請求會回 `503 server busy`，omp 會自動重試（表現為變慢）。
- **omp 的 prompt 很大**（實測 32,449 token），prefill 不可忽略。
- **Inkling 是 reasoning model**：`max_tokens` 太小（如 128）會全用在 `reasoning_content`，`content` 會是空的。
- **Seppia 只支援 SM86 / SM89 / SM120**：A100（SM80）與 T4（SM75）要走 llama.cpp，且 T4 16 GB 放不下這兩個模型。
- **LookAtMyQuant 的 3.5 GB flash split 在雲端 GPU 上很慢**：實測 1.1–1.5 tok/s，GPU 使用率只有 9–14%、VRAM 3.9 GiB，`rchar` 約 234 MB/s 而實際讀碟 0（全在頁快取）。也就是 CPU 在串流／攤平 cold expert，GPU 幾乎閒著——它原本是為 8 GB 手機與手機級 NVMe 設計的。
- **同系列的 14.7 GB 版本才是這張卡的正解**：權重 14.6 GB 全在 VRAM，只有 7 GB n-gram 表要查；解碼 20–35 tok/s。
- **lamq 的 prefill 只有 183–189 tok/s**：omp 的 32K prompt 光 prefill 就約 3 分鐘，`--prefill-chunk 0` 與 512 差異可以忽略。所以 omp 單輪 2–3 分鐘是 prefill 造成，不是解碼。
- **`lookatmyquant[cuda]` 安裝預設走快路徑**：完整安裝會釘 torch 2.14.0+cu130 與整套 CUDA wheel（約 6 GB），Colab 對 PyPI 只有 ~5 MB/s，實測約 25 分鐘。`setup_lamq_qwen4.sh` 預設 `LAMQ_INSTALL_MODE=auto`：用 `uv venv --system-site-packages` 借 Colab 預裝的 torch 2.14.1+cu130，只 `--no-deps` 裝 lamq 本體，實測約 10 秒；smoke test 不過會自動退回完整安裝，也可強制 `LAMQ_INSTALL_MODE=full`。
- **lamq 需要 ninja** 才能編 CUDA FWHT 快路徑；PATH 裡找不到時會退回較慢的 Triton，所以 `start_lamq_qwen4.sh` 會把 venv 的 `bin` 加進 PATH。

更完整的量測、配額觀察與避坑規範見 [AGENTS.md](AGENTS.md)；實測視覺化報告見 [reports/001-qwen4-colab-mapping.html](reports/001-qwen4-colab-mapping.html)，LookAtMyQuant 兩個版本的對照見 [reports/002-lookatmyquant-l4-benchmark.md](reports/002-lookatmyquant-l4-benchmark.md)。
