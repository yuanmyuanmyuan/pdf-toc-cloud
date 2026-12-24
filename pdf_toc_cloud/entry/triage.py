from __future__ import annotations

from pathlib import Path
from typing import Callable

try:
    import pymupdf as fitz
except ImportError:
    import fitz  # type: ignore[no-redef]

from pdf_toc_cloud.core.models import BookSpec, RenderProfile, VolumeSpec
from pdf_toc_cloud.entry.attachments import toc_item_stats_doc
from pdf_toc_cloud.entry.pdf_normalizer import (
    TARGET_TOC_LONG_SIDE,
    check_pdf_safety_doc,
    detect_2up_spread_doc,
    detect_vertical_text_doc,
)
from pdf_toc_cloud.processing.cloud_locator import build_cloud_page_map


Logger = Callable[[str], None]
ShouldStop = Callable[[], bool]
LlmCallable = Callable[[str, str, list[Path]], str]


def default_toc_threshold(total_pages: int) -> int:
    return 10 if total_pages < 200 else 20


def should_process_toc(
    page_count: int,
    toc_count: int,
    numeric_toc_count: int = 0,
    toc_threshold: int | None = None,
) -> tuple[bool, str, int]:
    threshold = toc_threshold if toc_threshold is not None else default_toc_threshold(page_count)
    if toc_count <= 0:
        return True, "no_toc", threshold
    if numeric_toc_count >= threshold and numeric_toc_count / max(1, toc_count) >= 0.8:
        return True, "toc_mostly_numeric", threshold
    return False, "ok", threshold


def run_triage(
    pdf_path: Path,
    work_dir: Path,
    *,
    call_llm: LlmCallable | None = None,
    force: bool = False,
    toc_threshold: int | None = None,
    logger: Logger | None = None,
    should_stop: ShouldStop | None = None,
) -> BookSpec:
    """Stage 1 for cloud edition: hard safety filters + optional cloud mid-anchor page map."""
    log = logger or (lambda _m: None)
    work_dir.mkdir(parents=True, exist_ok=True)
    spec_path = work_dir / "book_spec.json"
    render_profile = RenderProfile(max_long_side=int(TARGET_TOC_LONG_SIDE), max_width=1400, scale=1.3)

    def _reject(reason: str, total_pages: int = 0, toc_count: int = 0, numeric_toc_count: int = 0, threshold: int = 20) -> BookSpec:
        spec = BookSpec(
            pdf_path=str(pdf_path),
            total_pages=total_pages,
            status="REJECT",
            reason=reason,
            render_profile=render_profile,
            toc_count=toc_count,
            numeric_toc_count=numeric_toc_count,
            toc_threshold=threshold,
        )
        spec.save(spec_path)
        return spec

    with fitz.open(pdf_path) as doc:
        total_pages = int(doc.page_count)
        toc_count, numeric_toc_count = toc_item_stats_doc(doc)
        needs_process, _reason, threshold = should_process_toc(
            total_pages, toc_count, numeric_toc_count, toc_threshold=toc_threshold
        )
        if not force and not needs_process:
            spec = BookSpec(
                pdf_path=str(pdf_path),
                total_pages=total_pages,
                status="SKIP",
                reason=f"已有正常目录({toc_count}条)",
                render_profile=render_profile,
                toc_count=toc_count,
                numeric_toc_count=numeric_toc_count,
                toc_threshold=threshold,
            )
            spec.save(spec_path)
            return spec

        if total_pages < 7:
            return _reject("PDF页数过少(<7页)", total_pages, toc_count, numeric_toc_count, threshold)

        ok_safe, safe_reason, _ = check_pdf_safety_doc(doc)
        if not ok_safe:
            return _reject(f"安全保险拦截: {safe_reason}", total_pages, toc_count, numeric_toc_count, threshold)

        if detect_vertical_text_doc(doc):
            return _reject("入口预检拦截: 暂不支持竖排排版书籍", total_pages, toc_count, numeric_toc_count, threshold)

        if detect_2up_spread_doc(doc):
            return _reject("入口预检拦截: 暂不支持双排宽页扫描书籍", total_pages, toc_count, numeric_toc_count, threshold)

    if should_stop and should_stop():
        raise RuntimeError("用户请求停止")

    if call_llm is None:
        vol = VolumeSpec(1, 1, max(1, min(total_pages - 1, 24)), 1, total_pages, 0)
        spec = BookSpec(
            pdf_path=str(pdf_path),
            total_pages=total_pages,
            status="PASS",
            reason="本地安全预检通过(未调用云端锚点)",
            is_multivolume=False,
            learned_slots=("CLOUD",),
            render_profile=render_profile,
            volumes=[vol],
            toc_count=toc_count,
            numeric_toc_count=numeric_toc_count,
            toc_threshold=threshold,
        )
        spec.save(spec_path)
        return spec

    try:
        pm_data, body_start, default_offset = build_cloud_page_map(
            pdf_path=pdf_path,
            total_pages=total_pages,
            out_dir=work_dir,
            call_llm=call_llm,
            logger=log,
        )
    except Exception as exc:
        return _reject(str(exc), total_pages, toc_count, numeric_toc_count, threshold)

    vol = VolumeSpec(
        volume_index=1,
        toc_start=1,
        toc_end=max(1, body_start - 1),
        body_start=body_start,
        body_end=total_pages,
        anchor_offset=default_offset,
    )
    is_multi = any(g.get("kind") == "next_volume_front" for g in (pm_data.get("gaps") or []))
    spec = BookSpec(
        pdf_path=str(pdf_path),
        total_pages=total_pages,
        status="PASS",
        reason=f"云端锚点建模完成(body_start={body_start}, offset={default_offset})",
        is_multivolume=is_multi,
        learned_slots=("CLOUD",),
        render_profile=render_profile,
        volumes=[vol],
        page_map_file="",
        page_map_data=pm_data,
        toc_count=toc_count,
        numeric_toc_count=numeric_toc_count,
        toc_threshold=threshold,
    )
    spec.save(spec_path)
    return spec
