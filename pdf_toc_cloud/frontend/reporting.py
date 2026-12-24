from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from pdf_toc_cloud.core.models import PdfJobResult


def format_elapsed(seconds: float) -> str:
    total = max(0.0, float(seconds))
    whole = int(total)
    hours, rem = divmod(whole, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def bool_zh(value: bool) -> str:
    return "是" if value else "否"


def status_zh(status: str) -> str:
    return {
        "processed": "已处理",
        "preprocessed": "已预处理",
        "skipped": "跳过",
        "failed": "失败",
    }.get(status, status)


def reason_zh(reason: str) -> str:
    return {
        "no_toc": "无目录",
        "toc_too_many": "目录条目接近或超过PDF页数",
        "toc_mostly_numeric": "目录中大量条目标题为纯数字",
        "toc_too_few": "目录条目太少",
        "ok": "目录正常",
        "forced": "已启用强制重新处理",
    }.get(reason, reason)


def _write_text(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _safe_dir_name(stem: str) -> str:
    cleaned = stem.rstrip(" .")
    return cleaned or "untitled"


def output_pdf_path(out_root: Path, relative_pdf: str) -> Path:
    return out_root / Path(relative_pdf).name


def book_work_dir(out_root: Path, relative_pdf: str) -> Path:
    return out_root / "附件" / _safe_dir_name(Path(relative_pdf).stem)


def find_duplicate_output_names(pdfs: list[Path]) -> list[list[Path]]:
    output_names: dict[str, list[Path]] = {}
    for pdf in pdfs:
        output_names.setdefault(pdf.stem.casefold(), []).append(pdf)
    return [paths for paths in output_names.values() if len(paths) > 1]


def write_reports(
    summary_path: Path,
    manifest_path: Path,
    jobs: list[PdfJobResult],
    out_root: Path,
    task_name: str = "处理",
    elapsed_seconds: float | None = None,
) -> None:
    status_counts: dict[str, int] = {}
    for job in jobs:
        status_counts[job.status] = status_counts.get(job.status, 0) + 1
    attachments_removed = sum(j.attachments_removed for j in jobs)
    needs_process = sum(1 for j in jobs if j.needs_process)
    no_need_process = sum(1 for j in jobs if j.status != "failed" and not j.needs_process)
    detail_jobs = jobs
    if task_name == "预处理":
        detail_jobs = [j for j in jobs if j.needs_process or j.status == "failed"]

    lines = [
        f"任务={task_name}",
        f"输出根目录={out_root}",
        f"文件总数={len(jobs)}",
        f"需要处理数量={needs_process}",
        f"无需处理数量={no_need_process}",
        f"清理附件数量={attachments_removed}",
        "",
        "统计:",
    ]
    if elapsed_seconds is not None:
        lines.extend(
            [
                f"总耗时秒数={elapsed_seconds:.1f}",
                f"总耗时={format_elapsed(elapsed_seconds)}",
                "",
            ]
        )
    for status, count in sorted(status_counts.items()):
        lines.append(f"{status_zh(status)}={count}")
    lines.append("")
    lines.append("需要处理文件:" if task_name == "预处理" else "文件明细:")
    for j in detail_jobs:
        lines.append(
            f"- 状态={status_zh(j.status)} 源文件={j.source} 相对路径={j.relative} "
            f"页数={j.page_count} 目录条目={j.toc_count}/{j.toc_threshold} "
            f"清理附件数量={j.attachments_removed} 需要处理={bool_zh(j.needs_process)}"
        )
        if j.error:
            lines.append(f"  错误={j.error}")
        if j.work_dir:
            lines.append(f"  中间件目录={j.work_dir}")
    _write_text(summary_path, lines)

    chinese_jobs = [
        {
            "状态": status_zh(j.status),
            "源文件": j.source,
            "输出文件": j.output,
            "相对路径": j.relative,
            "页数": j.page_count,
            "目录条目数": j.toc_count,
            "目录条目阈值": j.toc_threshold,
            "清理附件数量": j.attachments_removed,
            "需要处理": j.needs_process,
            "错误": j.error,
            "中间件目录": j.work_dir,
        }
        for j in jobs
    ]
    now_iso = datetime.now().isoformat(timespec="seconds")
    manifest_path.write_text(
        json.dumps(
            {
                "created_at": now_iso,
                "root": str(out_root),
                "elapsed_seconds": round(elapsed_seconds, 1) if elapsed_seconds is not None else None,
                "elapsed_hms": format_elapsed(elapsed_seconds) if elapsed_seconds is not None else None,
                "jobs": [asdict(j) for j in jobs],
                "创建时间": now_iso,
                "任务": task_name,
                "输出根目录": str(out_root),
                "文件总数": len(jobs),
                "需要处理数量": needs_process,
                "无需处理数量": no_need_process,
                "清理附件数量": attachments_removed,
                "总耗时秒数": round(elapsed_seconds, 1) if elapsed_seconds is not None else None,
                "总耗时": format_elapsed(elapsed_seconds) if elapsed_seconds is not None else None,
                "文件明细": chinese_jobs,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
