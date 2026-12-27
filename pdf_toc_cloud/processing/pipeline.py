from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Callable

try:
    import pymupdf as fitz  # PyMuPDF
except ImportError:
    import fitz  # type: ignore[no-redef]
from PIL import Image

from pdf_toc_cloud.entry.pdf_normalizer import normalized_scale
from pdf_toc_cloud.core.models import (
    BookSpec,
    PdfJobResult,
    RenderProfile,
    StageTimer,
    extract_physical_gaps,
    extract_spans_from_page_map,
    map_toc_items_to_physical,
)
from pdf_toc_cloud.processing.cloud_locator import (
    locate_toc_pages_across_gaps,
    stitch_and_split_toc_pages,
)
from pdf_toc_cloud.processing.toc_apply import apply_toc
from pdf_toc_cloud.processing.toc_recognition import fold_brief_toc_if_present, recognize_two_stage


Logger = Callable[[str], None]
ShouldStop = Callable[[], bool]
LlmCallable = Callable[[str, str, list[Path]], str]


def render_toc_pages_in_memory(
    pdf_path: Path,
    physical_pages: list[int],
    profile: RenderProfile,
    should_stop: ShouldStop | None = None,
) -> list[tuple[int, Image.Image]]:
    """Render target physical pages directly into RGB PIL Images in memory."""
    rendered: list[tuple[int, Image.Image]] = []
    doc = fitz.open(pdf_path)
    try:
        for pno in physical_pages:
            if should_stop and should_stop():
                raise RuntimeError("用户请求停止")
            pg = doc.load_page(pno - 1)
            eff_scale = min(
                normalized_scale(pg, float(profile.max_long_side)),
                float(profile.max_width) / max(1.0, float(pg.rect.width)),
            )
            pix = pg.get_pixmap(matrix=fitz.Matrix(eff_scale, eff_scale), alpha=False)
            if pix.n > 3:
                pix = fitz.Pixmap(fitz.csRGB, pix)
            img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            rendered.append((pno, img))
    finally:
        doc.close()
    return rendered


def check_toc_quality(
    toc_items: list[tuple[int, str, int]],
    total_pages: int,
) -> tuple[bool, list[str]]:
    """Minimum quality floor check before writing bookmarks into output PDF."""
    if not toc_items:
        return False, ["未识别出有效目录条目"]
    warnings: list[str] = []
    out_of_range = sum(1 for _lvl, _t, p in toc_items if not (1 <= int(p) <= total_pages))
    if out_of_range / len(toc_items) > 0.10:
        return False, [f"页码越界比例过高({out_of_range}/{len(toc_items)})"]
    if out_of_range > 0:
        warnings.append(f"存在 {out_of_range} 条越界页码将被自动裁剪")
    return True, warnings


def run_pipeline(
    spec: BookSpec,
    *,
    out_pdf: Path,
    work_dir: Path,
    call_llm: LlmCallable,
    call_content_llm: LlmCallable,
    toc_range_mode: str = "auto",
    s2_mode: str = "auto",
    max_toc_pages: int = 32,
    max_workers: int = 32,
    logger: Logger | None = None,
    should_stop: ShouldStop | None = None,
    relative_path: str = "",
    attachments_removed: int = 0,
    timer: StageTimer | None = None,
) -> tuple[PdfJobResult, str]:
    """Stage 2 for cloud edition: grid-locate TOC range (unless direct), recognize via JSON, verify floor, and write PDF."""
    if spec.status != "PASS":
        raise RuntimeError(f"BookSpec 状态为 {spec.status}，无法进入阶段二: {spec.reason}")

    log = logger or (lambda _m: None)
    stage_timer = timer if timer is not None else StageTimer()
    pdf_path = Path(spec.pdf_path)
    work_dir.mkdir(parents=True, exist_ok=True)
    vol = spec.volumes[0]

    spans = extract_spans_from_page_map(spec.page_map_data)
    rmode = (toc_range_mode or "auto").strip().lower()
    if rmode == "direct":
        toc_pages = list(range(vol.toc_start, vol.toc_end + 1))
        toc_ranges = [[vol.toc_start, vol.toc_end]] if toc_pages else []
        log(f"[目录范围] 直通模式 (direct): pages={vol.toc_start}-{vol.toc_end}")
    else:
        gaps = extract_physical_gaps(spans, spec.total_pages) or [(1, max(1, vol.body_start - 1))]
        if spans:
            last_span_end = spans[-1].phys_end
            gaps = [g for g in gaps if g[0] <= last_span_end] or gaps
        with stage_timer.stage("grid_locate"):
            toc_pages, toc_ranges = locate_toc_pages_across_gaps(
                pdf_path=pdf_path,
                gaps=gaps,
                out_dir=work_dir,
                call_llm=call_llm,
            )
        log(f"[云端网格定位] 扫描空洞={gaps} -> 目录范围={toc_ranges} (共 {len(toc_pages)} 页)")

    if not toc_pages:
        raise RuntimeError("未定位到有效目录页范围")
    effective_max_toc_pages = max(max_toc_pages, 32 * max(1, len(spans)))
    if len(toc_pages) > effective_max_toc_pages:
        raise RuntimeError(f"目录页数过多({len(toc_pages)}>{effective_max_toc_pages})，已拦截")

    log(f"[两阶段目录识别] 共 {len(toc_pages)} 页（内存渲染直连长图切片，并发上限={max_workers}）")
    with stage_timer.stage("render_slice"):
        rendered_pages = render_toc_pages_in_memory(
            pdf_path, toc_pages, spec.render_profile, should_stop=should_stop
        )
        target_slices = max(1, max_workers)
        slice_specs = stitch_and_split_toc_pages(
            rendered_pages,
            work_dir / "toc_slices",
            target_slices=target_slices,
        )
    parsed, review_meta = recognize_two_stage(
        slice_specs=slice_specs,
        call_llm=call_llm,
        call_content_llm=call_content_llm,
        max_attempts=3,
        s2_mode=s2_mode,
        timer=stage_timer,
    )
    if not parsed:
        raise RuntimeError("目录解析为空")
    toc_phys_pages: list[int | None] | None = review_meta.get("toc_phys_pages")
    orig_len = len(parsed)
    parsed = fold_brief_toc_if_present(parsed)
    if toc_phys_pages is not None and len(parsed) == orig_len + 1:
        toc_phys_pages = [toc_phys_pages[0] if toc_phys_pages else None] + list(toc_phys_pages)

    mapped_for_check = (
        map_toc_items_to_physical(spans, parsed, toc_phys_pages=toc_phys_pages)
        if spans
        else [(lvl, t, spec.map_printed_to_physical(1, p) or 0) for lvl, t, p in parsed]
    )
    ok, warnings = check_toc_quality(mapped_for_check, spec.total_pages)
    if not ok:
        raise RuntimeError("; ".join(warnings))

    attachment_pdf = work_dir / out_pdf.name
    with stage_timer.stage("apply_toc"):
        apply_toc(
            pdf_path=pdf_path,
            output_pdf=attachment_pdf,
            toc_items=parsed,
            offset=vol.anchor_offset,
            page_map=spec.page_map_data or None,
            toc_phys_pages=toc_phys_pages,
        )

        final_output = attachment_pdf
        if attachment_pdf.resolve() != out_pdf.resolve():
            try:
                out_pdf.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(attachment_pdf, out_pdf)
                final_output = out_pdf
            except OSError as exc:
                log(f"[警告] 无法覆盖输出根目录同名文件 {out_pdf} ({exc})，成品已保留在附件目录：{attachment_pdf}")

    (work_dir / "toc_result.json").write_text(
        json.dumps(
            {
                "source": str(pdf_path),
                "output": str(final_output),
                "attachment_output": str(attachment_pdf),
                "total_pages": spec.total_pages,
                "toc_range": [toc_pages[0], toc_pages[-1]],
                "toc_ranges": toc_ranges,
                "offset": vol.anchor_offset,
                "review_status": review_meta.get("status", "OK"),
                "summary": review_meta.get("summary", ""),
                "patches": review_meta.get("patches", []),
                "timings": dict(stage_timer.timings),
                "toc_items_count": len(parsed),
                "items": [[lvl, title, page] for lvl, title, page in parsed],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    stage_timer.save(work_dir / "timings.json", source=str(pdf_path), status="processed")

    summary = f"toc_items={len(parsed)}, offset={vol.anchor_offset}, review={review_meta.get('status', 'OK')}"
    job = PdfJobResult(
        source=str(pdf_path),
        output=str(final_output),
        relative=relative_path or pdf_path.name,
        status="processed",
        page_count=spec.total_pages,
        toc_count=spec.toc_count,
        toc_threshold=spec.toc_threshold,
        attachments_removed=attachments_removed,
        needs_process=True,
        work_dir=str(work_dir),
    )
    return job, summary
