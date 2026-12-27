from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from ..frontend.config import (
    DEFAULT_API_BASE,
    DEFAULT_LLM_TIMEOUT_SEC,
    DEFAULT_STAGE1_MODEL,
    DEFAULT_STAGE2_MODEL,
    VALID_S2_MODES,
    load_api_config,
    make_llm_callers,
    normalize_s2_mode,
    resolve_concurrency,
)
from ..frontend.reporting import (
    book_work_dir,
    find_duplicate_output_names,
    output_pdf_path,
)
from ..core.scheduler import run_batch


def ensure_utf8_runtime() -> None:
    os.environ["PYTHONUTF8"] = "1"
    os.environ["PYTHONIOENCODING"] = "utf-8"
    if os.name == "nt":
        try:
            import ctypes

            ctypes.windll.kernel32.SetConsoleCP(65001)
            ctypes.windll.kernel32.SetConsoleOutputCP(65001)
        except Exception:
            pass
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        try:
            if stream is not None and hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pdf_toc_cloud-chatgpt",
        description="PDF 目录两阶段识别工具（不传参数时启动图形界面，传入 --input/--output 时以无界面命令行模式运行）",
    )
    parser.add_argument("--input", "-i", help="单本 PDF 路径或待处理 PDF 根目录（CLI 模式）")
    parser.add_argument("--output", "-o", help="输出根目录（CLI 模式必填）")
    parser.add_argument("--config", "-c", help="llm.json 配置文件路径（默认读取当前目录或包目录的 llm.json）")
    parser.add_argument("--force", action="store_true", help="强制清除已有目录并重新识别")
    parser.add_argument("--triage-only", action="store_true", help="仅运行阶段一（安全预检与 BookSpec 输出，0 大模型调用）")
    parser.add_argument("--toc-mode", choices=("slices", "pages"), default="slices",
                        help="slices 默认长图切片；pages 整页并发，本地对齐层级，忽略 --s2-mode")
    parser.add_argument("--s2-mode", choices=VALID_S2_MODES, help="二阶段审查模式：off（跳过）、auto（按需）、always（必跑）")
    parser.add_argument("--no-keep-intermediates", action="store_true", help="处理完成后不保留附件中间件目录")
    parser.add_argument("--browser", action="store_true", help="在系统浏览器中打开新版 Web 界面")
    parser.add_argument("--no-open", action="store_true", help="仅启动本地 Web 服务不自动打开窗口（适合无桌面/SSH 远程）")
    parser.add_argument("--port", type=int, default=0, help="Web 界面监听端口，默认自动分配")
    return parser


def run_cli(args: argparse.Namespace) -> int:
    input_path = Path(args.input).resolve()
    out_root = Path(args.output).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    triage_only = bool(getattr(args, "triage_only", False))
    if args.config:
        cfg_path = Path(args.config).resolve()
        if not cfg_path.exists():
            print(f"[错误] 配置文件不存在: {cfg_path}", file=sys.stderr)
            return 2
        cfg = load_api_config(cfg_path)
    else:
        cfg = load_api_config()

    if not triage_only and not str(cfg.get("api_key", "")).strip():
        print("[错误] 未找到有效的 api_key，请通过 --config 指定 llm.json 或在工作目录放置 llm.json", file=sys.stderr)
        return 2

    if input_path.is_file() and input_path.suffix.lower() == ".pdf":
        pdfs = [input_path]
        base_dir = input_path.parent
    elif input_path.is_dir():
        pdfs = sorted(input_path.rglob("*.pdf"))
        base_dir = input_path
    else:
        print(f"[错误] 无效的输入路径: {input_path}", file=sys.stderr)
        return 2

    if not pdfs:
        print(f"[提示] 未找到任何 PDF 文件: {input_path}")
        return 0

    duplicate_groups = find_duplicate_output_names(pdfs)
    if duplicate_groups:
        duplicate_text = "\n".join(str(path) for paths in duplicate_groups for path in paths)
        print(
            "[错误] 不同位置存在同名PDF，统一放在输出根目录时会互相覆盖：\n" + duplicate_text,
            file=sys.stderr,
        )
        return 2

    api_base = str(cfg.get("api_base", DEFAULT_API_BASE))
    api_key = str(cfg.get("api_key", ""))
    model = str(cfg.get("model", DEFAULT_STAGE1_MODEL))
    content_api_base = str(cfg.get("content_api_base", api_base))
    content_api_key = str(cfg.get("content_api_key", api_key))
    content_model = str(cfg.get("content_model", DEFAULT_STAGE2_MODEL))
    timeout_sec = int(cfg.get("llm_timeout_sec", DEFAULT_LLM_TIMEOUT_SEC) or DEFAULT_LLM_TIMEOUT_SEC)
    concurrency = resolve_concurrency(cfg)
    toc_range_mode = str(cfg.get("toc_range_mode", "auto") or "auto")
    s2_mode = normalize_s2_mode(getattr(args, "s2_mode", None) or cfg.get("s2_mode"))
    retain = not args.no_keep_intermediates

    def _callers(work_dir: Path):
        return make_llm_callers(
            work_dir,
            api_base=api_base,
            api_key=api_key,
            model=model,
            content_api_base=content_api_base,
            content_api_key=content_api_key,
            content_model=content_model,
            timeout_sec=timeout_sec,
        )

    targets = [
        (
            pdf,
            str(pdf.relative_to(base_dir)),
            output_pdf_path(out_root, str(pdf.relative_to(base_dir))),
            book_work_dir(out_root, str(pdf.relative_to(base_dir))),
        )
        for pdf in pdfs
    ]

    jobs = run_batch(
        targets,
        call_llm_factory=lambda wd: _callers(wd)[0],
        call_content_llm_factory=lambda wd: _callers(wd)[1],
        force=bool(args.force),
        toc_range_mode=toc_range_mode,
        toc_mode=getattr(args, "toc_mode", "slices"),
        s2_mode=s2_mode,
        triage_only=triage_only,
        retain_intermediates=retain,
        max_workers=concurrency,
        clean_attachments=False,
        logger=lambda msg: print(msg, flush=True),
        on_book_start=lambda idx, total, pdf: print(f"\n[{idx}/{total}] 处理: {pdf.name}", flush=True),
        on_book_skip=lambda _i, _t, pdf, spec: print(f"[跳过] {pdf.name}: {spec.reason}，如需重做请加 --force", flush=True),
        on_book_done=lambda _i, _t, pdf, out_pdf, summary, sec: print(
            f"[成功] {pdf.name}" + ("" if triage_only else f" -> {out_pdf}") + f" ({summary}, {sec:.1f}s)",
            flush=True,
        ),
        on_book_fail=lambda _i, _t, pdf, exc: print(
            f"[失败] {pdf.name}: {type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        ),
    )
    failed = sum(1 for j in jobs if j.status == "failed")
    return 1 if failed else 0
