from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from pdf_toc_cloud.attachments import pdf_page_count, toc_item_stats
from pdf_toc_cloud.cloud_locator import build_cloud_page_map
from pdf_toc_cloud.models import BookSpec, RenderProfile, VolumeSpec
from pdf_toc_cloud.pdf_normalizer import (
    TARGET_TOC_LONG_SIDE,
    check_pdf_safety,
    detect_2up_spread_pdf,
    detect_vertical_text_pdf,
)


Logger = Callable[[str], None]
ShouldStop = Callable[[], bool]
LlmCallable = Callable[[str, str, list[Path]], str]


def default_toc_threshold(total_pages: int) -> int:
    return 10 if total_pages < 200 else 20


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

    total_pages = pdf_page_count(pdf_path)
    threshold = toc_threshold if toc_threshold is not None else default_toc_threshold(total_pages)
    toc_count, numeric_toc_count = toc_item_stats(pdf_path)

    mostly_numeric = numeric_toc_count >= threshold and numeric_toc_count / max(1, toc_count) >= 0.8
    if not force and toc_count > 0 and not mostly_numeric:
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

    ok_safe, safe_reason, _ = check_pdf_safety(pdf_path)
    if not ok_safe:
        return _reject(f"安全保险拦截: {safe_reason}", total_pages, toc_count, numeric_toc_count, threshold)

    if detect_vertical_text_pdf(pdf_path):
        return _reject("入口预检拦截: 暂不支持竖排排版书籍", total_pages, toc_count, numeric_toc_count, threshold)

    if detect_2up_spread_pdf(pdf_path):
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
        pm_path, body_start, default_offset = build_cloud_page_map(
            pdf_path=pdf_path,
            total_pages=total_pages,
            out_dir=work_dir,
            call_llm=call_llm,
            logger=log,
        )
    except Exception as exc:
        return _reject(str(exc), total_pages, toc_count, numeric_toc_count, threshold)

    pm_data = json.loads(pm_path.read_text(encoding="utf-8"))
    vol = VolumeSpec(
        volume_index=1,
        toc_start=1,
        toc_end=max(1, body_start - 1),
        body_start=body_start,
        body_end=total_pages,
        anchor_offset=default_offset,
    )
    spec = BookSpec(
        pdf_path=str(pdf_path),
        total_pages=total_pages,
        status="PASS",
        reason=f"云端锚点建模完成(body_start={body_start}, offset={default_offset})",
        is_multivolume=False,
        learned_slots=("CLOUD",),
        render_profile=render_profile,
        volumes=[vol],
        page_map_file=pm_path.name,
        page_map_data=pm_data,
        toc_count=toc_count,
        numeric_toc_count=numeric_toc_count,
        toc_threshold=threshold,
    )
    spec.save(spec_path)
    return spec
