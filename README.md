# PDF-TOC-Cloud：零本地 OCR、轻薄本直跑的纯云端 PDF 智能目录工具

面向**轻薄本 / Mac / 无独立显卡设备**的批量 PDF 书签（Outline）自动识别与写入工具。

**PDF-TOC-Cloud** 彻底移除了 PaddleOCR、CUDA 与 NumPy 等重型依赖——仅需 `PyMuPDF + Pillow + requests` 三个轻量库（总计几十 MB），即可通过 **3×3 红底标签网格定位 + 双栏拆栏与长图 32 并发切分 + 双线流水线**，在任意普通电脑上以 **`20s–34s / 本`** 的速度为全彩扫描版教材自动写入精准多级书签。

---

## 系列三版本导航

| 版本 | 适用设备 | 适用书籍范围 | 核心技术路线 | 特点 |
| :--- | :--- | :--- | :--- | :--- |
| **[pdf-toc-cloud](https://github.com/yuanmyuanmyuan/pdf-toc-cloud)**（本仓库） | 轻薄本 / Mac / 无独显 | **标准单页横排单册书** | **纯云端**（零 Paddle / 零 CUDA），仅 3 个轻量依赖 | 装包几十 MB，开箱即用，多册自动拦截引导用 `ultra` |
| **[pdf-toc-ultra](https://github.com/yuanmyuanmyuan/pdf-toc-ultra)** | 有 NVIDIA 显卡（推荐 ≥ 6GB 显存） | **标准单页横排书（单册 + 多册合订本）** | 本地 GPU OCR（版心去白边+槽位学习）+ 云端 32 切片 VLM + DeepSeek S2 | **速度最快、精度最高**，支持多册自动分册与章节抽检 |
| **[pdf-toc-local](https://github.com/yuanmyuanmyuan/pdf-toc-local)** | 有 NVIDIA 显卡、追求极低 API 费 | **标准单页横排书（单册 + 多册合订本）** | 本地 GPU OCR + 本地 **PaddleOCR-VL-1.8** S1 + 异步 S2 | **省去云端视觉 Token 费**，支持多册与先缩窄目录范围 |

---

## 适用范围与入口安全门禁

- **适用书籍**：无 GPU 环境下的**标准单页从左到右横排单册 PDF**（单次 4 点前后锚点探针定位偏移 + 3×3 红底标签网格定位目录范围 + 32 切片并发提取）。
- **入口自动拦截（不硬扛、防静默错映）**：
  - 超限页数（`> 3500` 页）或异常超大内嵌位图；
  - **竖排排版书籍**（`detect_vertical_text_pdf`）；
  - **双排宽页扫描件**（`detect_2up_spread_pdf`）；
  - **页码倒序书籍**；
  - **多册合订本 / 大段缺页 / 正文首页异常靠后（`> 60` 页）**：通过 4 点前后锚点偏移对比自动拦截，并提示改用 `pdf-toc-ultra`；
  - **S1 目录页数 `> 32` 页**自动熔断中止。
- **输出目录结构**：成品 PDF 与失败时兜底复制的原版 PDF 均放在`<输出根目录>/<书名>.pdf`；所有过程件、报告、`toc_summary.md` 及失败原因 `error.txt` 统一放入`<输出根目录>/附件/<书名>/`。

---

## 核心特性

* **极简零重型依赖**：`requirements.txt` 仅包含 `PyMuPDF`、`Pillow`、`requests`，无需安装 CUDA / cuDNN / PaddlePaddle，Windows / macOS / Linux 轻薄本 10 秒配完环境。
* **纯云端双线流水线（CLI & GUI 统一）**：
  * **线 A（独立页码映射线）**：单线程独立通道（不与线 B 抢 32 信号量），抽取书本中部 3 页（`M-3, M, M+3`）经 VLM 推算 `offset` 与 `body_start`，单本仅 `~2.2s`，批处理时提前把后续所有书的页码映射全部算完。
  * **线 B（目录主干线）**：3×3 带红底大字 `P = N` 标签拼图一次性定位详细目录起止页（带越界自动钳位与末页 1–2 页稀疏目录自动补齐） → 独占满血 **32 切片并发 S1** → S2 审查 → 汇合写书签。
* **双栏自动拆栏 + 长图空白带安全切分（`cloud_locator.py`）**：
  * 纯 Pillow 毫秒级识别双栏目录中缝并拆成左/右条带，将全部目录页纵向拼接为一张长图，按可控并发上限（默认 `32`）在纯白行间距处无损切分，单本 S1 识别耗时稳定压至 **`~11s–12s`**。
* **非思考模式 JSON `PATCH` 增量审查 + 容错降级**：
  * 二阶段轻量文本模型（如 `deepseek-flash` / `qwen3.7-flash`）关闭思考模式快速纠偏，耗时仅 `2s–4s`；空切片自动跳过，PATCH 异常或删减过大时自动回滚保留一阶段预对齐目录；网格定位异常时兜底同样走长图并发 S1。

---

## 系统架构与双线流水线

```mermaid
flowchart TB
    IN["输入：单本 PDF / 文件夹"] --> CHK["0. 清单预判 (attachments.py)<br/>检测现有书签数与纯数字乱码占比"]
    CHK -->|"已有正常书签"| SKIP["跳过：不创建输出目录"]
    CHK -->|"需处理 / --force"| SPLIT{"双线流水线调度 (main.py)"}

    subgraph LINEA["线 A：云端页码映射线 (独立通道，1 线程常驻)"]
        direction TB
        A1["抽取书本中部 3 页 (M-3, M, M+3)"]
        A2["VLM 识别印刷页码 (~2.2s/本)<br/>生成 offset 与 body_start"]
        A1 --> A2
    end

    subgraph LINEB["线 B：目录定位与 32 并发识别线 (全局 Semaphore 32)"]
        direction TB
        B1["3×3 拼图渲染 (顶部红底 P = N)<br/>VLM 跳过简目定位详细目录起止页"]
        B2["越界钳位 + 末页补齐<br/>(未命中则直接并发 S1 兜底)"]
        B3["双栏拆栏 + 长图纵向拼接<br/>空白带安全切分 ≤ 32 片"]
        B4["S1：32 并发 VLM 提取 (标题 | 页码)<br/>+ S2 非思考模式 JSON PATCH 审查"]
        B1 --> B2 --> B3 --> B4
    end

    SPLIT --> LINEA
    SPLIT --> LINEB
    LINEA -->|"body_start / offset 就绪"| B2
    LINEB --> MERGE["汇合落盘 (toc_apply.py)<br/>PyMuPDF set_toc 写入标准书签"]
    MERGE --> OUT["输出成品 PDF + .toc_summary.md<br/>+ process_manifest.json"]
```

---

## 实测性能（纯云端，无任何本地 OCR）

测试配置：一阶段 `qwen3-vl-plus`（全局并发池 `32`，HTTP 连接池 `36`）+ 二阶段 `deepseek-flash`（非思考模式）。

### 1. 《地理学与生活（全彩插图第11版）》三代并发策略对比（`10-23` 共 14 页详目）

| 策略演进 | 并发组/切片数 | 长图切分 | S1 识别耗时 | S2 审查 | 单本总耗时 | 识别条目数 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 初版（整页 10 组打包） | `10` 组 | — | `32.9s` | `2.9s` | `44.3s` | `459` |
| 二版（单页智能二切分） | `28` 切片 | — | `17.5s` | `4.4s` | `29.4s` | `454` |
| **现版（长图拼接 + 32 等分）** | **`32` 切片** | **`0.7s`** | **`11.7s`** | **`2.1s`** | **`25.8s`** | **`470`** |

### 2. 越界钳位 + 并发兜底修复对比

| 书名 | 优化前（串行全页兜底） | 优化后（钳位 + 并发 S1） | 条目数 | 提速 |
| :--- | :---: | :---: | :---: | :---: |
| 《气象学与生活》 | `187.0s` | **`26.7s`** | `419` | **7.0×** |
| 《物理学与生活》 | `236.4s` | **`34.1s`** | `507` | **6.9×** |

---

## 环境要求与安装

仅需 Python 3.10+，**无需 GPU / CUDA / PaddlePaddle**：

```bash
git clone https://github.com/yuanmyuanmyuan/pdf-toc-cloud.git
cd pdf-toc-cloud
python -m venv .venv
# Windows 激活（macOS/Linux 用 source .venv/bin/activate）
.\.venv\Scripts\activate

pip install -r requirements.txt
```

`requirements.txt` 仅包含：
* `PyMuPDF>=1.24.0`
* `Pillow>=10.0.0`
* `requests>=2.31.0`

---

## 配置与使用

### 1. API 配置（`llm.json`）

复制 `llm.example.json` 为 `llm.json` 并填入你的 API Key：

```json
{
  "api_base": "https://dashscope.aliyuncs.com/compatible-mode/v1",
  "api_key": "sk-your-vlm-key",
  "model": "qwen3-vl-plus",
  "content_api_base": "https://api.deepseek.com/v1",
  "content_api_key": "sk-your-deepseek-key",
  "content_model": "deepseek-flash",
  "global_concurrency": 32,
  "llm_timeout_sec": 900
}
```

### 2. 启动图形界面（GUI）

```bash
python -m pdf_toc_cloud
```

### 3. 命令行批处理（CLI）

```bash
# 处理单本 PDF
python -m pdf_toc_cloud --input "E:\books\demo.pdf" --output "E:\out" --config llm.json

# 批量处理整个文件夹（自动启用双线流水线）
python -m pdf_toc_cloud --input "E:\books" --output "E:\out" --config llm.json --force
```

---

## 目录结构

```text
pdf-toc-cloud/
├── pdf_toc_cloud/
│   ├── __main__.py           # python -m pdf_toc_cloud 入口
│   ├── main.py               # GUI + CLI 双线流水线主程序
│   ├── cloud_locator.py      # 云端 3 点锚点、3×3 网格定位、双栏拆栏与长图 32 切分
│   ├── toc_recognition.py    # 32 并发 S1 提取与 JSON PATCH S2 审查
│   ├── toc_apply.py          # Markdown 书签解析与 PyMuPDF 写入
│   ├── llm_client.py         # 全局 Semaphore(32)、HTTP 连接池(36) 与 JPEG 压缩
│   └── attachments.py        # 书签统计预判与附件清理
├── llm.example.json          # 配置模板
└── requirements.txt          # 仅 PyMuPDF + Pillow + requests
```

## 贡献者（Contributors）

- **[yuanmyuanmyuan](https://github.com/yuanmyuanmyuan)** — 项目发起人、需求设计与架构决策
- **Antigravity (Google DeepMind)** — 跨平台 WebView 前端、双线自动路由架构重构、边缘能量拆栏与文件安全加固、三端自动构建发布
- **ChatGPT (OpenAI)** — 多区间页码骨架、双候选目录定位、整页目录树拓扑对齐等核心算法探索与原型实现

## License

MIT License
