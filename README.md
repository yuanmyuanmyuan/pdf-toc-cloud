# PDF-TOC-Two-Stage：基于 OCR + 两阶段大模型的 PDF 智能目录生成工具

一个面向**无目录 / 目录混乱 / 扫描版电子书与技术文档**的批量 PDF 书签（Outline）自动识别与写入工具。

结合 **GPU 加速 PaddleOCR（PP-OCRv4）**、**视觉大模型（VLM）并发分组识别** 与 **二阶段快速审查修正**，自动完成「待处理预判 → 正文页码偏移锚定 → 目录页初筛与首页定位 → 两阶段目录提取与兜底 → 标准 PDF 书签写入与清单回迁」全流程，并提供 Tkinter 桌面 GUI 界面。

---

## 核心特性

* **智能预判（清单判断）**：支持单文件或整目录递归扫描，仅在「无任何书签」或「纯数字标题书签 ≥ 20 条且占比 ≥ 80%」时触发处理，避免误伤已有正常大型目录的书籍；支持只输出预判清单而不调用 OCR/大模型。
* **印刷页码 ↔ 物理页码二分偏移锚定（`page_map.py`）**：结合视觉大模型中间页锚点（含 OCR 交叉校验）与页眉/页脚窄带二分 OCR 观测，自动定位扫描书封面/序言偏移以及缺页/插页导致的分段偏移变化；内置公式单位与图表编号噪点过滤，并对无页码彩图/篇章隔页执行邻近锚点分段插值。
* **单次全页 OCR 初筛 + 物理页码水印选页（`toc_scan.py`）**：单次全页 OCR 同时复用文本框几何坐标统计右侧/底部页码密度，对长目录连续候选段自动裁剪，并在候选图顶部加盖红底白字 `PHYSICAL_PAGE = <N>` 物理页码横幅，引导视觉模型跳过「简明目录」直达「详细目录」首页，彻底杜绝将图片序号误判为物理页码。
* **两阶段识别与并发加速（`toc_recognition.py`）**：
  * **一阶段（VLM 密度均衡并发识别）**：基于目录页行数密度动态规划拆分最多 `max_workers`（默认 10）个连续页码组并发请求视觉模型，采用紧凑 `标题 | 页码` 格式 + JPEG 压缩传输（单组失败自动重试 3 次），大幅降低输出 Token 与网络延迟。
  * **二阶段（非思考模式 PATCH 增量审查）**：拼接后由轻量文本模型以 JSON `PATCH` 增量补丁方式快速校验层级与错漏（自带破坏性补丁自动回滚保护）；无误直接返回 `OK` 零改写，耗时仅 1~6 秒，并同步生成目录摘要 `.pdf.toc_summary.md`。
* **正文前全页自动兜底 + 多页防截断补全**：当初筛无候选或首页回复异常时，自动将第 1 页至正文首页前一页打包送入视觉模型定位实际目录页；若检测到多页长目录单次输出发生“简目截断”，自动切换回两阶段并发分组提取完整详目。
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
    E -->|是| F[一阶段：目录页按密度拆 ≤10 组并发 VLM 识别]
    F --> G[二阶段：非思考模式 PATCH 增量审查 + 生成摘要]
    E -->|否：自动兜底| H[正文前全页 VLM 一次性识别目录]
    G --> I[解析层级与页码偏移校正]
    H --> I
    I --> J[PyMuPDF 写入 PDF 书签 + 输出清单报告]
```

---

## 目录结构

```text
pdf-toc-two-stage/
├── AGENTS.md                      # AI 编程助手环境适配与部署指引
├── README.md
├── LICENSE
├── requirements.txt
├── llm.example.json               # 两阶段大模型 API 配置模板
├── reorganize_toc_two_stage/
│   ├── __init__.py
│   ├── __main__.py                # python -m reorganize_toc_two_stage 入口
│   ├── main.py                    # Tkinter GUI、CLI 无头批处理与清单回迁
│   ├── ocr_runtime.py             # PaddleOCR (PP-OCRv4) GPU/CPU 自动初始化与实例缓存
│   ├── page_map.py                # 页眉页脚二分 OCR 观测、缺页分段映射与邻近插值
│   ├── toc_scan.py                # 单次全页 OCR 目录候选扫描与语种检测
│   ├── toc_recognition.py         # 一阶段分组并发识别、二阶段审查与正文前兜底
│   ├── llm_client.py              # OpenAI 兼容视觉/文本接口客户端与线程安全 Trace 记录
│   ├── toc_apply.py               # 目录 Markdown 解析与 PyMuPDF 书签写入
│   └── attachments.py             # PDF 书签统计、清理与附件清理工具
└── tests/
    ├── test_fallback.py           # 正文前兜底、多页防截断与容错解析单元测试
    ├── test_optimizations.py      # 页眉页脚去噪、分段插值、候选裁剪与水印单元测试
    └── test_path_safety.py        # Windows 路径末尾空格/句点安全处理测试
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
  "max_workers": 10,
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

## 实测效果

测试配置：一阶段视觉模型 `qwen3-vl-plus`（百炼）+ 二阶段文本审查 `deepseek-flash`（关闭思考模式，JSON PATCH 增量审查）+ `max_workers=10` + `PP-OCRv4 GPU`。所有测试书均预先清空原书全部书签至 0 条后进行端到端测试。

### 1. 双显卡端到端实测汇总

| 测试显卡 | 测试书籍 | 总页数 | 原书书签 | 自动识别书签 | 页码偏移 | 总耗时 | 效果说明 |
| --- | --- | :-: | :-: | :-: | :-: | :-: | --- |
| **RTX 5070 Ti**（台式机） | 《地理学与生活：全彩插图第11版》 | 542 页 | 406 条 | **425 条**（三级） | `offset=23` | **38.8s** | 跳过第 12 页简目直达详目，全书 13 章物理页码零误差，二阶段自动纠正错位小节与错别字 |
| **RTX 5070 Ti**（台式机） | 《物理学与生活》 | 400 页 | 纯数字乱码 | **515 条**（三级） | `offset=14` | **45.2s** | 跳过简目提取完整 8 页详目，正文首页 15 零误差，缺页数 0 |
| **RTX 3060 Laptop**（野兽模式） | 《心理学与生活（第19版）》 | 679 页 | 24 条（仅一级） | **399 条**（三级） | `offset=34` | **56.4s** | 精准命中第 1 章物理页 35，还原完整三级目录，缺页数 0 |
| **RTX 3060 Laptop**（野兽模式） | 《气象学与生活》 | 394 页 | 427 条 | **421 条**（三级） | `offset=12` | **56.5s** | 完整识别 6 页详目（含知识窗），层级与页码精准对齐，缺页数 0 |
| **RTX 3060 Laptop**（野兽模式） | 《生物学与生活 原书第10版》 | 506 页 | 492 条 | **595 条**（三级） | `offset=19` | **75.2s** | 14 页高密度目录按密度拆 10 组并发识别，第 1 章物理页 20 精准命中，缺页数 0 |

### 2. 分阶段耗时明细

| 测试显卡 | 测试书籍 | 语种探测 `profile` | 页码映射 `page_map` | 目录初筛 `toc_scan` | 首页判定 `start_sel` | 一阶段识图 `S1` | 二阶段审查 `S2` | 写入书签 `write` | 总耗时 |
| --- | --- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **RTX 5070 Ti** | 《地理学与生活》 | 5.0s* | 7.2s | 4.1s | 2.1s | 17.4s | 2.8s | 0.2s | **38.8s** |
| **RTX 5070 Ti** | 《物理学与生活》 | 1.3s | 6.8s | 3.1s | 1.6s | 31.0s | 1.2s | 0.2s | **45.2s** |
| **RTX 3060 Laptop** | 《心理学与生活》 | 3.3s | 11.9s | 13.4s | 3.8s | 17.4s | 6.3s | 0.2s | **56.4s** |
| **RTX 3060 Laptop** | 《气象学与生活》 | 3.0s | 12.3s | 6.2s | 1.6s | 32.0s | 1.3s | 0.1s | **56.5s** |
| **RTX 3060 Laptop** | 《生物学与生活》 | 3.6s | 13.6s | 10.2s | 1.5s | 44.7s | 1.5s | 0.2s | **75.2s** |

> \* 注：批量首本的 `profile` 阶段包含一次性 PaddleOCR GPU 模型冷启动加载时间；后续书籍复用进程内模型缓存。笔记本端建议插电并开启高性能/野兽模式以释放完整 GPU 算力（实测较安静模式本地 OCR 提速 2.3x）。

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
