# PDF-TOC-Two-Stage：基于 OCR + 两阶段大模型的 PDF 智能目录生成工具

一个面向**无目录 / 目录混乱 / 扫描版电子书与技术文档**的批量 PDF 书签（Outline）自动识别与写入工具。

结合 **GPU 加速 PaddleOCR（PP-OCRv4）**、**视觉大模型（VLM）并发分组识别** 与 **二阶段快速审查修正**，自动完成「待处理预判 → 正文页码偏移锚定 → 目录页初筛与首页定位 → 两阶段目录提取与兜底 → 标准 PDF 书签写入与清单回迁」全流程，并提供 Tkinter 桌面 GUI 界面。

---

## 核心特性

* **智能预判（清单判断）**：支持单文件或整目录递归扫描，仅在「无任何书签」或「纯数字标题书签 ≥ 20 条且占比 ≥ 80%」时触发处理，避免误伤已有正常大型目录的书籍；支持只输出预判清单而不调用 OCR/大模型。
* **印刷页码 ↔ 物理页码自动偏移锚定（`page_map.py`）**：通过末尾/中部采样页 OCR + 视觉大模型多页交叉验证，自动计算正文首页物理页与印刷页码偏移量，解决扫描书封面/序言导致的页码错位问题。
* **规则初筛 + 大模型定位目录首页（`toc_scan.py`）**：结合目录结构信号（「目录 / CONTENTS / 第一章 / Chapter 1」等）与页面右侧/底部页码数字密度（合并去重 > 5）筛选候选页，交由视觉模型综合判定真正目录起点。
* **两阶段识别与并发加速（`toc_recognition.py`）**：
  * **一阶段（VLM 并发识别）**：将目录页均衡拆分为最多 6 个连续页码组并发请求视觉模型（单组失败自动重试 3 次），兼顾长目录上下文与处理速度。
  * **二阶段（非思考模式快速审查）**：拼接后由轻量模型快速校验层级与起始条目；无误直接返回 `OK` 零改写，有问题时输出完整修正版，并同步生成目录摘要 `.pdf.toc_summary.md`。
* **正文前全页自动兜底 + 容错解析**：当初筛无候选或首页回复异常时，自动将第 1 页至正文首页前一页打包送入视觉模型，支持不连续目录页识别，并内置已知标签错写（如起始标签误写为 `</TOC_CONTENT>`）的安全恢复逻辑。
* **工程化产物与一键回迁**：每本处理的 PDF 独立落盘至 `输出根目录/书名/`，完整记录 `process_manifest.json`、`process_report.txt`、`llm_trace.md`、`toc_clean.md`；支持按处理清单将成功件整批回迁至源目录。

---

## 处理流程

```mermaid
flowchart TD
    A[单本 PDF / 文件夹] --> B[清单预判：页数与现有书签检测]
    B -->|无需处理| S[Skipped：不创建输出目录]
    B -->|需要处理 / 强制重做| C[正文页码偏移锚定 page_map.py]
    C --> D[OCR + 规则初筛目录候选页 toc_scan.py]
    D --> E{目录首页判定成功?}
    E -->|是| F[一阶段：目录页拆 ≤6 组并发 VLM 识别]
    F --> G[二阶段：快速审查拼接目录 + 生成摘要]
    E -->|否：自动兜底| H[正文前全页 VLM 一次性识别目录]
    G --> I[解析层级与页码偏移校正]
    H --> I
    I --> J[PyMuPDF 写入 PDF 书签 + 输出清单报告]
```

---

## 目录结构

```text
pdf-toc-two-stage/
├── README.md
├── LICENSE
├── requirements.txt
├── llm.example.json               # 两阶段大模型 API 配置模板
├── reorganize_toc_two_stage/
│   ├── __init__.py
│   ├── __main__.py                # python -m reorganize_toc_two_stage 入口
│   ├── main.py                    # Tkinter GUI、批处理调度与清单回迁
│   ├── ocr_runtime.py             # PaddleOCR (PP-OCRv4) GPU/CPU 自动初始化
│   ├── page_map.py                # 正文首页物理页与印刷页码偏移定位
│   ├── toc_scan.py                # 目录候选页扫描与语种/版式检测
│   ├── toc_recognition.py         # 一阶段分组并发识别、二阶段审查与正文前兜底
│   ├── llm_client.py              # OpenAI 兼容视觉/文本接口客户端与 Trace 记录
│   ├── toc_apply.py               # 目录 Markdown 解析与 PyMuPDF 书签写入
│   └── attachments.py             # PDF 书签统计、清理与附件清理工具
└── tests/
    └── test_fallback.py           # 正文前兜底与容错解析单元测试
```

---

## 快速开始

### 1. 环境准备

建议使用 Python 3.10+ 虚拟环境：

```bash
git clone https://github.com/yuanmyuanmyuan/pdf-toc-two-stage.git
cd pdf-toc-two-stage

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

安装 PaddlePaddle（**强烈推荐 NVIDIA GPU 版本**，RTX 3060 实测比 CPU 版快 10 倍以上；不同显卡/驱动对应不同 CUDA 源，可先运行 `nvidia-smi` 查看右上角 `CUDA Version`）：

```bash
# 1) RTX 20/30/40 系等（CUDA Version >= 12.6，推荐默认，自带 CUDA/cuDNN 运行库）：
pip install paddlepaddle-gpu -i https://www.paddlepaddle.org.cn/packages/stable/cu126/

# 2) RTX 50 系（Blackwell 架构，CUDA Version >= 12.8）：
pip install paddlepaddle-gpu -i https://www.paddlepaddle.org.cn/packages/stable/cu129/

# 3) 老驱动/老卡（CUDA Version 11.x）：
pip install paddlepaddle-gpu -i https://www.paddlepaddle.org.cn/packages/stable/cu118/

# 4) 无 NVIDIA 独显（AMD / 核显 / macOS）：
pip install paddlepaddle
```

> **使用 AI 编程助手（Antigravity / Cursor / Claude Code / Codex 等）一键部署**：
> 仓库根目录已内置 [`AGENTS.md`](AGENTS.md)。直接把下面这句话发给你的 AI 助手即可自动适配显卡完成安装：
>
> ```text
> 请阅读本仓库的 AGENTS.md 和 README.md：先用 nvidia-smi 检查我的显卡型号和 CUDA 版本，创建虚拟环境，安装 requirements.txt 以及匹配我显卡架构的 paddlepaddle-gpu（若无 NVIDIA 显卡则装 CPU 版），验证 GPU 可用并运行单元测试。
> ```

### 2. 配置大模型 API

复制配置模板并填入你的 OpenAI 兼容 API Key（例如阿里云百炼 DashScope）：

```bash
cp llm.example.json llm.json
```

编辑 `llm.json`（该文件已被 `.gitignore` 忽略，不会被提交到仓库）：

```json
{
  "api_base": "https://dashscope.aliyuncs.com/compatible-mode/v1",
  "api_key": "YOUR_STAGE1_VLM_API_KEY",
  "model": "qwen3-vl-plus",
  "content_api_base": "https://dashscope.aliyuncs.com/compatible-mode/v1",
  "content_api_key": "YOUR_STAGE2_LLM_API_KEY",
  "content_model": "qwen3.7-flash",
  "llm_timeout_sec": 900,
  "retain_intermediates": true
}
```

* **一阶段（视觉模型）**：使用 `api_base`、`api_key`、`model`（推荐 `qwen3-vl-plus` 或同级别多模态视觉模型）。
* **二阶段（审查模型）**：使用 `content_api_base`、`content_api_key`、`content_model`（默认 `qwen3.7-flash`，关闭思考模式快速审查）。

### 3. 启动程序

#### 方式一：桌面图形界面（GUI 模式）

```bash
python -m reorganize_toc_two_stage
```

在弹出的界面中：
1. 选择单本 PDF 或包含多本 PDF 的根目录；
2. 可先点击 **「清单判断」** 预览待处理书单与原因（不调用 OCR/API）；
3. 指定输出目录，点击开始批量处理（如需重写已有目录，勾选「强制清除现有目录并重新处理」）；
4. 处理完成后，可通过 **「回迁成功件」** 按 `process_manifest.json` 整批覆盖回迁。

#### 方式二：无界面命令行（CLI 模式，适合 SSH / 批处理脚本）

```bash
# 处理单本 PDF 或整个文件夹
python -m reorganize_toc_two_stage --input ./books --output ./out --config ./llm.json

# 强制清除已有目录并重新识别，且不保留中间目录
python -m reorganize_toc_two_stage -i ./books -o ./out --force --no-keep-intermediates
```

---

## 实测效果（RTX 3060 Laptop GPU）

在全彩扫描版教材（清空原书全部书签至 0 条）上的端到端实测表现（`qwen3-vl-plus` + `qwen3.7-flash` + `PP-OCRv4 GPU`）：

| 测试书籍 | 总页数 | 原书书签 | 自动识别书签 | 页码偏移 | 总耗时 | 效果说明 |
| --- | :-: | :-: | :-: | :-: | :-: | --- |
| 《心理学与生活（第19版）》 | 679 页 | 24 条（仅一级） | **398 条**（三级） | `offset=34` | 194.4s | 精准命中第 1 章物理页 35，还原完整三级目录 |
| 《气象学与生活》 | 394 页 | 427 条 | **420 条**（三级） | `offset=12` | 214.3s | 抽查第 1 章前 15 条含知识窗，层级与页码 100% 对齐 |
| 《生物学与生活 原书第10版》 | 506 页 | 492 条 | **596 条**（三级） | `offset=19` | 269.8s | 15 页目录拆 6 组并发识别，第 1 章物理页 20 精准命中 |

---

## 运行单元测试

```bash
python -m unittest discover -s tests -v
```

---

## 输出产物说明

每本实际处理的 PDF 会保存在 `输出根目录/<书名>/` 下：

* `<书名>.pdf`：已写入标准书签目录的成品 PDF
* `<书名>.pdf.toc_summary.md`：二阶段生成的目录内容概括与审查状态
* `process_report.txt` / `process_manifest.json`：处理耗时、状态与回迁清单
* `.work_*/`（开启 `retain_intermediates` 时保留）：`toc_page_results/`、`toc_pages_joined.md`、`toc_clean.md`、`toc_fallback.json`、`llm_trace.md` 等完整调试中间件

## License

[MIT](LICENSE)
