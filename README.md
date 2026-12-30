# PDF-TOC-Cloud

纯云端 PDF 目录识别与书签自动写入工具，无需本地显卡，支持 Windows / macOS / Linux。

---

## 一、安装与启动

### 方式一：直接下载免安装包（推荐）

前往 [Releases](https://github.com/yuanmyuanmyuan/pdf-toc-cloud/releases) 页面，下载对应系统的压缩包（Windows `.zip` / macOS `.zip` / Linux `.tar.gz`），解压后双击运行 `PDF-TOC-Cloud` 即可打开界面。

### 方式二：Python 安装

需要 Python 3.10+：

```bash
pip install git+https://github.com/yuanmyuanmyuan/pdf-toc-cloud.git
pdf-toc-cloud
```

或克隆源码运行：

```bash
git clone https://github.com/yuanmyuanmyuan/pdf-toc-cloud.git
cd pdf-toc-cloud
pip install -r requirements.txt
python -m pdf_toc_cloud
```

---

## 二、配置模型 API

启动界面后，点击右上角 **「模型配置」**，填入以下信息并保存即可：

- **API 地址**：OpenAI 兼容接口（默认 DashScope：`https://dashscope.aliyuncs.com/compatible-mode/v1`）
- **API 密钥**：你的 API Key
- **识别模型**：视觉模型名称（默认 `qwen3-vl-plus`）
- **全局并发 / 超时**：按接口限额调整（默认并发 `32`、超时 `900` 秒）

> 配置文件模板可参考 `pdf_toc_cloud/core/default_llm.jsonc`。

---

## 三、使用方法

### 1. 图形界面（默认启动）

1. 选择 **单个 PDF** 或 **整个目录** 作为输入来源；
2. 选择一个**不同于输入目录**的 **输出根目录**；
3. 选择处理模式：
   - **自动（推荐）**：不确定书籍排版情况时默认选此项，自动适配常规单册书与多册/缺页等复杂书；
   - **简单（快速单册）**：确认是规范单册扫描书时可选，速度更快；
4. 点击 **「开始处理」**。处理完成后可在右侧预览书签树与各阶段耗时；若单本书效果不理想，点击详情栏右上角 **「用复杂版重做」** 即可单本重跑。

### 2. 命令行模式（CLI）

```bash
# 处理单本 PDF（默认自动模式）
python -m pdf_toc_cloud -i "E:\books\demo.pdf" -o "E:\out"

# 批量处理目录（指定简单模式，强制覆盖已有目录）
python -m pdf_toc_cloud -i "E:\books" -o "E:\out" --mode simple --force

# 指定配置文件或强制使用复杂模式
python -m pdf_toc_cloud -i "E:\books\demo.pdf" -o "E:\out" -c llm.json --mode complex
```

> 无桌面/远程环境可加 `--no-open --port 8765` 仅启动 Web 服务。

---

## 四、实测耗时参考（云端 vs 本地）

以下为同一批 5 本不同类型 PDF 在 **`--mode auto`**（自动分流）下的端到端实测数据：

- **云端配置**：`qwen3-vl-plus`（DashScope API，关闭思考模式，全局并发 `32`）
- **本地配置**：`qwen4`（本地 OpenAI 兼容服务，关闭深度思考 `reasoning_effort=none`，单卡 `NVIDIA RTX 5070 Ti 16GB`，全局并发 `8`）

| 书籍类型 | 页数 | 云端耗时（路线 / 书签 / 分阶段） | 本地耗时（路线 / 书签 / 分阶段） |
| --- | ---: | --- | --- |
| 深灰/拼色双栏中文单册<br>《数学大师：从芝诺到庞加莱》 | 745 | **11.7s**（`simple` · 26 条）<br>`探针 5.1s \| 定位 2.6s \| 提取 3.5s` | **28.7s**（`simple` · 29 条）<br>`探针 11.3s \| 定位 5.9s \| 提取 11.0s` |
| 多级目录中文教材<br>《泛函分析讲义（下册）》 | 326 | **24.4s**（`complex` · 53 条）<br>`探针 2.9s \| 骨架 3.7s \| 定位 0.8s \| 提取 16.9s` | **21.1s**（`simple` · 63 条）<br>`探针 6.8s \| 定位 1.2s \| 提取 12.9s` |
| 英文学术专著<br>《The Intersection of History and Mathematics》 | 271 | **28.1s**（`complex` · 34 条）<br>`探针 3.3s \| 骨架 6.8s \| 定位 2.2s \| 提取 15.3s` | **28.0s**（`complex` · 33 条，2 条未映射跳过）<br>`探针 6.1s \| 骨架 12.0s \| 定位 2.4s \| 提取 7.2s` |
| 含大段缺页扫描书<br>《19世纪数学发展（第一卷）》 | 287 | **33.5s**（`complex` · 27 条，1 缺页跳过）<br>`探针 4.0s \| 骨架 17.8s \| 定位 1.9s \| 提取 9.6s` | **55.6s**（`complex` · 27 条，1 缺页跳过）<br>`探针 7.4s \| 骨架 35.4s \| 定位 6.0s \| 提取 6.5s` |
| 三册合订本（3 段独立页码）<br>《数学分析（徐森林）》 | 1188 | **40.4s**（`complex` · 110 条）<br>`探针 4.6s \| 骨架 17.5s \| 定位 1.9s \| 提取 15.2s` | **41.0s**（`complex` · 107 条）<br>`探针 8.3s \| 骨架 12.4s \| 定位 3.7s \| 提取 15.9s` |
| **合计 / 均值** | **2,817** | **138.1s**（均值 **27.6s / 本**） | **174.4s**（均值 **34.9s / 本**） |

> 备注：本地预检（`triage`）、图像渲染与书签写入（`apply_toc`）单本合计均在 `0.2s–0.6s` 内，主要耗时在视觉模型推理；关闭本地深度思考并修复罗马页码容错后，总耗时由 `447.1s` 降至 `174.4s`（提速 `2.6×`），本地部署即可获得接近云端的处理速度且零 API 费用。

---

## 贡献者（Contributors）

- **[yuanmyuanmyuan](https://github.com/yuanmyuanmyuan)** — 项目发起人、需求设计与架构决策
- **Antigravity (Google DeepMind)** — 跨平台 WebView 前端、双线自动路由架构重构、边缘能量拆栏与文件安全加固、三端自动构建发布
- **ChatGPT (OpenAI)** — 多区间页码骨架、双候选目录定位、整页目录树拓扑对齐等核心算法探索与原型实现

## License

MIT License
