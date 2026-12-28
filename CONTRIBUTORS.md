# PDF TOC Cloud 贡献记录

[yuanmyuanmyuan](https://github.com/yuanmyuanmyuan) 发起并维护本项目，负责需求设计、架构决策和实际书籍测试。

## AI 辅助开发

| 工具 | 参与的工作 | 相关实现 |
| --- | --- | --- |
| [OpenAI Codex](https://github.com/codex) 与 ChatGPT | 探索多卷页码映射、目录候选区间定位和跨页层级对齐，审查算法与测试结果 | [页码映射](pdf_toc_cloud/core/models.py) · [目录层级](pdf_toc_cloud/processing/page_tree.py) |
| [Google Antigravity](https://antigravity.google/) 中的 Gemini | 开发跨平台界面，整合自动分流、双栏切分、文件保护与三平台发布流程 | [自动分流](pdf_toc_cloud/processing/router.py) · [目录切片](pdf_toc_cloud/processing/simple_line.py) · [发布流程](.github/workflows/release.yml) |

本仓库沿用 [Gemini Code Assist](https://github.com/apps/gemini-code-assist) 的机器人头像代表 Gemini。实际使用的开发工具是 Google Antigravity。

## 从原型到主线

[早期原型](https://github.com/yuanmyuanmyuan/pdf-toc-cloud/tree/12c3c1968d5fe712d1789f44a1a402c2e927eba1/pdf_toc_cloud-chatgpt) 保留了页码区间和目录树的实现及测试。
[双路径整合提交](https://github.com/yuanmyuanmyuan/pdf-toc-cloud/commit/8991bc258ac82a6e30c3182818f0d439f7f31472) 将这些实现与单册切片识别接入同一套处理流程。
