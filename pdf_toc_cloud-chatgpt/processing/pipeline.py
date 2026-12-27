from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Callable, Iterator

try:
    import pymupdf as fitz  # PyMuPDF
except ImportError:
    import fitz  # type: ignore[no-redef]
from PIL import Image

from ..entry.pdf_normalizer import normalized_scale
from ..core.models import (
    BookSpec,
    PageSpan,
    PdfJobResult,
    RenderProfile,
    StageTimer,
    extract_physical_gaps,
    extract_spans_from_page_map,
    map_toc_items_to_physical,
)
from ..processing.cloud_locator import (
    locate_toc_pages_across_gaps,
    merge_ranges,
    stitch_and_split_toc_pages,
)
from ..processing.toc_apply import apply_toc
from ..processing.toc_recognition import fold_brief_toc_if_present, recognize_two_stage


Logger = Callable[[str], None]
ShouldStop = Callable[[], bool]
LlmCallable = Callable[[str, str, list[Path]], str]


def _iter_toc_pages(
    pdf_path: Path,
    physical_pages: list[int],
    profile: RenderProfile,
    should_stop: ShouldStop | None = None,
) -> Iterator[tuple[int, Image.Image]]:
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
            yield pno, img
    finally:
        doc.close()


def render_toc_pages_in_memory(
    pdf_path: Path,
    physical_pages: list[int],
    profile: RenderProfile,
    should_stop: ShouldStop | None = None,
) -> list[tuple[int, Image.Image]]:
    return list(_iter_toc_pages(pdf_path, physical_pages, profile, should_stop))


def check_toc_quality(
    toc_items: list[tuple[int, str, int]],
    total_pages: int,
) -> tuple[bool, list[str]]:
    """Minimum quality floor check before writing bookmarks into output PDF."""
    if not toc_items:
        return False, ["未识别出有效目录条目"]
    warnings: list[str] = []
    out_of_range = sum(1 for _lvl, _t, p in toc_items if not (1 <= int(p) <= total_pages))
    if out_of_range >= len(toc_items):
        return False, [f"全部 {len(toc_items)} 条目录均未映射到有效物理页"]
    if out_of_range > 0:
        warnings.append(f"存在 {out_of_range}/{len(toc_items)} 条越界页码或未映射条目将被跳过")
    return True, warnings


def _bookmark_spans(spans: list[PageSpan], toc_ranges: list[list[int]]) -> list[PageSpan]:
    """Remove only confirmed TOC pages, keeping the numbering of both sides."""
    result = []
    for span in spans:
        start = span.phys_start
        for a, b in toc_ranges:
            if b < start:
                continue
            if a > span.phys_end:
                break
            if start < a:
                result.append(PageSpan(start, a-1, start-span.offset, a-1-span.offset))
            start = b + 1
        if start <= span.phys_end:
            result.append(PageSpan(start, span.phys_end, start-span.offset, span.printed_end))
    return result


def run_pipeline(
    spec: BookSpec,
    *,
    out_pdf: Path,
    work_dir: Path,
    call_llm: LlmCallable,
    call_content_llm: LlmCallable,
    toc_range_mode: str = "auto",
    toc_mode: str = "slices",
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
    spans = extract_spans_from_page_map(spec.page_map_data)
    candidates = spec.page_map_data.get("toc_candidates")
    if candidates is None:  # Older book_spec files only recorded gaps.
        candidates = extract_physical_gaps(spans, spec.total_pages)
    if not candidates:
        raise RuntimeError("未发现目录标记或物理空洞，抽样可能漏掉连续编号的目录")
    rmode = (toc_range_mode or "auto").strip().lower()
    if rmode == "direct":
        toc_ranges = [list(g) for g in candidates]
        toc_pages = [p for a, b in candidates for p in range(a, b + 1)]
        log(f"[目录范围] 直通全部候选区间: {toc_ranges}")
    else:
        with stage_timer.stage("grid_locate"):
            toc_pages, toc_ranges = locate_toc_pages_across_gaps(
                pdf_path=pdf_path,
                gaps=candidates,
                out_dir=work_dir,
                call_llm=call_llm,
                max_workers=max_workers,
            )
        log(f"[云端网格定位] 扫描候选区间={candidates} -> 目录范围={toc_ranges} (共 {len(toc_pages)} 页)")

    if not toc_pages:
        raise RuntimeError("未定位到有效目录页范围")
    effective_max_toc_pages = max(max_toc_pages, 32 * max(1, len(spans)))
    if len(toc_pages) > effective_max_toc_pages:
        raise RuntimeError(f"目录页数过多({len(toc_pages)}>{effective_max_toc_pages})，已拦截")

    if toc_mode == "pages":
        from .page_tree import recognize_pages

        log(f"[整页目录识别] 共 {len(toc_pages)} 页，本地对齐层级")
        image_dir = work_dir / "toc_pages"
        image_dir.mkdir(exist_ok=True)
        images = []
        with stage_timer.stage("render_pages"):
            for physical, image in _iter_toc_pages(
                pdf_path, toc_pages, spec.render_profile, should_stop=should_stop
            ):
                path = image_dir / f"page_{physical:05d}.jpg"
                image.save(path, format="JPEG", quality=85, optimize=True)
                images.append((physical, path))
        with stage_timer.stage("page_tree"):
            parsed, review_meta = recognize_pages(
                images, toc_ranges, call_llm, max_workers, should_stop
            )
        if review_meta["empty_pages"]:
            log(f"[整页目录识别] 未返回条目的物理页 {review_meta['empty_pages']}")
    elif toc_mode == "slices":
        log(f"[两阶段目录识别] 共 {len(toc_pages)} 页（内存渲染直连长图切片，并发上限={max_workers}）")
        with stage_timer.stage("render_slice"):
            slice_specs = []
            for index, (start, end) in enumerate(toc_ranges):
                rendered_pages = render_toc_pages_in_memory(
                    pdf_path, list(range(start, end + 1)), spec.render_profile, should_stop=should_stop
                )
                # A slice cannot inherit a source page from another physical block.
                slice_specs.extend(stitch_and_split_toc_pages(
                    rendered_pages, work_dir / "toc_slices" / str(index),
                    target_slices=max(1, round(max_workers * len(rendered_pages) / len(toc_pages))),
                ))
        parsed, review_meta = recognize_two_stage(
            slice_specs=slice_specs,
            call_llm=call_llm,
            call_content_llm=call_content_llm,
            max_attempts=3,
            max_workers=max_workers,
            s2_mode=s2_mode,
            timer=stage_timer,
        )
    else:
        raise ValueError(f"未知目录识别模式: {toc_mode}")
    if not parsed:
        raise RuntimeError("目录解析为空")
    toc_phys_pages: list[int | None] | None = review_meta.get("toc_phys_pages")
    orig_len = len(parsed)
    if toc_mode == "slices" and len(toc_ranges) == 1:
        parsed = fold_brief_toc_if_present(parsed)
    if toc_phys_pages is not None and len(parsed) == orig_len + 1:
        toc_phys_pages = [toc_phys_pages[0] if toc_phys_pages else None] + list(toc_phys_pages)

    if toc_mode == "pages":
        empty_set = set(review_meta.get("empty_pages") or [])
        confirmed_pages = [p for p in toc_pages if p not in empty_set]
        confirmed_ranges = merge_ranges([(p, p) for p in confirmed_pages]) if confirmed_pages else toc_ranges
    else:
        confirmed_ranges = toc_ranges

    mapped_for_check = map_toc_items_to_physical(
        _bookmark_spans(spans, confirmed_ranges), parsed, total_pages=spec.total_pages, toc_phys_pages=toc_phys_pages,
    )
    ok, warnings = check_toc_quality(mapped_for_check, spec.total_pages)
    if not ok:
        raise RuntimeError("; ".join(warnings))

    for warning in warnings:
        log(f"[书签] {warning}")
    unresolved = [list(item) for item, mapped in zip(parsed, mapped_for_check) if not mapped[2]]
    attachment_pdf = work_dir / out_pdf.name
    with stage_timer.stage("apply_toc"):
        try:
            apply_toc(
                pdf_path=pdf_path,
                output_pdf=attachment_pdf,
                toc_items=mapped_for_check,
                is_physical=True,
            )
        except (OSError, RuntimeError) as exc:
            if not attachment_pdf.exists():
                raise
            fallback_pdf = work_dir / f"{out_pdf.stem}_{int(time.time())}.pdf"
            log(f"[警告] 附件成品 {attachment_pdf} 被占用 ({exc})，改存至备用路径：{fallback_pdf}")
            attachment_pdf = fallback_pdf
            apply_toc(
                pdf_path=pdf_path,
                output_pdf=attachment_pdf,
                toc_items=mapped_for_check,
                is_physical=True,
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
                "unresolved": unresolved,
                "physical_items": [list(item) for item in mapped_for_check if item[2]],
                **({"alignment": review_meta["alignment"], "empty_pages": review_meta["empty_pages"]}
                   if toc_mode == "pages" else {}),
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

    summary = f"toc_items={len(parsed)}, unresolved={len(unresolved)}, review={review_meta.get('status', 'OK')}"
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
