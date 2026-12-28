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

## 贡献者（Contributors）

- **[yuanmyuanmyuan](https://github.com/yuanmyuanmyuan)** — 项目发起人、需求设计与架构决策
- **Antigravity (Google DeepMind)** — 跨平台 WebView 前端、双线自动路由架构重构、边缘能量拆栏与文件安全加固、三端自动构建发布
- **ChatGPT (OpenAI)** — 多区间页码骨架、双候选目录定位、整页目录树拓扑对齐等核心算法探索与原型实现

## License

MIT License
