"""Unified pipeline orchestrator: Auto Router -> Simple Line (slices) or Complex Line (multi-span + page_tree)."""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Iterator

try:
    import pymupdf as fitz
except ImportError:
    import fitz  # type: ignore[no-redef]
from PIL import Image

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
from ..entry.pdf_normalizer import normalized_scale
from .complex_locator import build_cloud_page_map, locate_toc_pages_across_gaps, merge_ranges
from .page_tree import recognize_pages
from .router import probe_and_route
from .simple_line import (
    fold_brief_toc_if_present,
    locate_simple_toc_range,
    map_simple_toc_items,
    probe_simple_offset,
    recognize_slices_concurrent,
    stitch_and_split_toc_pages,
)
from .toc_apply import apply_toc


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
            yield pno, Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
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
    result: list[PageSpan] = []
    for span in spans:
        start = span.phys_start
        for a, b in toc_ranges:
            if b < start:
                continue
            if a > span.phys_end:
                break
            if start < a:
                result.append(PageSpan(start, a - 1, start - span.offset, a - 1 - span.offset))
            start = b + 1
        if start <= span.phys_end:
            result.append(PageSpan(start, span.phys_end, start - span.offset, span.printed_end))
    return result


def run_pipeline(
    spec: BookSpec,
    *,
    out_pdf: Path,
    work_dir: Path,
    call_llm: LlmCallable,
    pipeline_mode: str = "auto",
    max_toc_pages: int = 32,
    max_workers: int = 32,
    logger: Logger | None = None,
    should_stop: ShouldStop | None = None,
    relative_path: str = "",
    attachments_removed: int = 0,
    timer: StageTimer | None = None,
) -> tuple[PdfJobResult, str]:
    """Stage 2 orchestrator: route (auto/simple/complex) -> execute chosen line -> apply bookmarks."""
    if spec.status != "PASS":
        raise RuntimeError(f"BookSpec 状态为 {spec.status}，无法进入处理阶段: {spec.reason}")

    log = logger or (lambda _m: None)
    stage_timer = timer if timer is not None else StageTimer()
    pdf_path = Path(spec.pdf_path)
    if pdf_path.resolve() == out_pdf.resolve():
        raise ValueError(f"输入与输出路径相同，已拦截以保护源文件: {pdf_path}")
    work_dir.mkdir(parents=True, exist_ok=True)
    pmode = (pipeline_mode or "auto").strip().lower()
    if pmode not in ("auto", "simple", "complex"):
        pmode = "auto"

    simple_offset: int | None = None
    complex_seed: dict[str, Any] | None = None
    if pmode == "auto":
        with stage_timer.stage("route_probe"):
            decision = probe_and_route(
                pdf_path,
                spec.total_pages,
                work_dir,
                call_llm,
                max_workers=max_workers,
                logger=log,
                should_stop=should_stop,
            )
        route = decision.route
        route_reason = decision.reason
        simple_offset = decision.offset
        complex_seed = decision.seed
    elif pmode == "simple":
        route = "simple"
        route_reason = "用户指定简单模式"
    else:
        route = "complex"
        route_reason = "指定复杂模式"

    toc_pages: list[int] = []
    toc_ranges: list[list[int]] = []
    parsed: list[tuple[int, str, int]] = []
    mapped_for_check: list[tuple[int, str, int]] = []
    review_meta: dict[str, Any] = {}
    reported_offset: int | None = None

    # ------------------------------------------------------------------
    # Simple Line (with automatic fallback to Complex Line when pmode == "auto")
    # ------------------------------------------------------------------
    if route == "simple":
        if simple_offset is None:
            with stage_timer.stage("simple_probe"):
                simple_offset = probe_simple_offset(
                    pdf_path, spec.total_pages, work_dir, call_llm, logger=log
                )
        with stage_timer.stage("grid_locate"):
            toc_pages, toc_ranges = locate_simple_toc_range(
                pdf_path, simple_offset, spec.total_pages, work_dir, call_llm, max_workers=max_workers
            )
        if not toc_pages:
            if pmode == "auto":
                log("[自动路由] 简单线前置区未发现目录，自动转入复杂线兜底")
                route = "complex"
                route_reason = "前置区未定位到目录，自动转复杂线"
            else:
                raise RuntimeError("简单模式未在前置区定位到目录页，请改用「自动」模式或点击「用复杂版重做」")
        else:
            log(f"[简单网格定位] 前置区 [1, {simple_offset}] -> 目录范围={toc_ranges} (共 {len(toc_pages)} 页)")
            if len(toc_pages) > max_toc_pages:
                raise RuntimeError(f"目录页数过多({len(toc_pages)}>{max_toc_pages})，已拦截")

            log(f"[切片目录识别] 共 {len(toc_pages)} 页（长图切片高并发，并发上限={max_workers}）")
            with stage_timer.stage("render_slice"):
                slice_specs = []
                for index, (start, end) in enumerate(toc_ranges):
                    rendered_pages = render_toc_pages_in_memory(
                        pdf_path, list(range(start, end + 1)), spec.render_profile, should_stop=should_stop
                    )
                    slice_specs.extend(
                        stitch_and_split_toc_pages(
                            rendered_pages,
                            work_dir / "toc_slices" / str(index),
                            target_slices=max(1, round(max_workers * len(rendered_pages) / len(toc_pages))),
                        )
                    )
            parsed, review_meta = recognize_slices_concurrent(
                slice_specs=slice_specs,
                call_llm=call_llm,
                max_attempts=3,
                max_workers=max_workers,
                timer=stage_timer,
            )
            if not parsed:
                raise RuntimeError("目录解析为空")
            if len(toc_ranges) == 1:
                parsed = fold_brief_toc_if_present(parsed)
            mapped_for_check = map_simple_toc_items(parsed, simple_offset, spec.total_pages)
            reported_offset = simple_offset
            spec.route = "simple"
            spec.route_reason = route_reason
            spec.page_map_data = {
                "mode": "simple_offset",
                "total_pages": spec.total_pages,
                "offset": simple_offset,
                "spans": [[[simple_offset + 1, spec.total_pages], [1, spec.total_pages - simple_offset]]]
                if simple_offset < spec.total_pages
                else [],
                "gaps": [],
            }
            spec.save(work_dir / "book_spec.json")

    # ------------------------------------------------------------------
    # Complex Line (multi-span skeleton + dual candidates + whole-page page_tree + piecewise LNDS)
    # ------------------------------------------------------------------
    if route == "complex":
        with stage_timer.stage("complex_skeleton"):
            pm_data = build_cloud_page_map(
                pdf_path,
                spec.total_pages,
                work_dir,
                call_llm,
                max_workers=max_workers,
                logger=log,
                should_stop=should_stop,
                initial_seed=complex_seed,
            )
        spec.route = "complex"
        spec.route_reason = route_reason
        spec.page_map_data = pm_data
        spec.save(work_dir / "book_spec.json")

        spans = extract_spans_from_page_map(pm_data)
        candidates = pm_data.get("toc_candidates")
        if candidates is None:
            candidates = extract_physical_gaps(spans, spec.total_pages)
        if not candidates:
            raise RuntimeError("未发现目录标记或物理空洞，抽样可能漏掉连续编号的目录")

        with stage_timer.stage("grid_locate"):
            toc_pages, toc_ranges = locate_toc_pages_across_gaps(
                pdf_path=pdf_path,
                gaps=candidates,
                out_dir=work_dir,
                call_llm=call_llm,
                max_workers=max_workers,
                known_toc_pages=pm_data.get("toc_marks"),
            )
        # Safety-net: extend each located TOC range by +1 page if still inside the same candidate gap,
        # so sparse last TOC pages missed by thumbnail grids are still inspected by page_tree.
        if toc_ranges and candidates:
            toc_page_set = set(toc_pages)
            extended_ranges: list[tuple[int, int]] = []
            for s, e in toc_ranges:
                nxt = e + 1
                if nxt not in toc_page_set and any(cs <= e and nxt <= ce for cs, ce in candidates):
                    toc_page_set.add(nxt)
                    extended_ranges.append((s, nxt))
                else:
                    extended_ranges.append((s, e))
            toc_pages = sorted(toc_page_set)
            toc_ranges = merge_ranges(extended_ranges)
        log(f"[云端网格定位] 扫描候选区间={candidates} -> 目录范围={toc_ranges} (共 {len(toc_pages)} 页)")
        if not toc_pages:
            raise RuntimeError("未定位到有效目录页范围")
        effective_max_toc_pages = max(max_toc_pages, 32 * max(1, len(spans)))
        if len(toc_pages) > effective_max_toc_pages:
            raise RuntimeError(f"目录页数过多({len(toc_pages)}>{effective_max_toc_pages})，已拦截")

        log(f"[整页目录识别] 共 {len(toc_pages)} 页，本地对齐层级")
        image_dir = work_dir / "toc_pages"
        image_dir.mkdir(exist_ok=True)
        images: list[tuple[int, Path]] = []
        with stage_timer.stage("render_pages"):
            for physical, image in _iter_toc_pages(
                pdf_path, toc_pages, spec.render_profile, should_stop=should_stop
            ):
                path = image_dir / f"page_{physical:05d}.jpg"
                image.save(path, format="JPEG", quality=85, optimize=True)
                images.append((physical, path))
        with stage_timer.stage("page_tree"):
            parsed, review_meta = recognize_pages(images, toc_ranges, call_llm, max_workers, should_stop)
        if review_meta.get("empty_pages"):
            log(f"[整页目录识别] 未返回条目的物理页 {review_meta['empty_pages']}")
        if not parsed:
            raise RuntimeError("目录解析为空")

        empty_set = set(review_meta.get("empty_pages") or [])
        confirmed_pages = [p for p in toc_pages if p not in empty_set]
        confirmed_ranges = merge_ranges([(p, p) for p in confirmed_pages]) if confirmed_pages else toc_ranges
        toc_phys_pages: list[int | None] | None = review_meta.get("toc_phys_pages")
        mapped_for_check = map_toc_items_to_physical(
            _bookmark_spans(spans, confirmed_ranges),
            parsed,
            total_pages=spec.total_pages,
            toc_phys_pages=toc_phys_pages,
        )
        reported_offset = spans[0].offset if spans else None

    # ------------------------------------------------------------------
    # Shared quality check & bookmark application
    # ------------------------------------------------------------------
    ok, warnings = check_toc_quality(mapped_for_check, spec.total_pages)
    if not ok:
        raise RuntimeError("; ".join(warnings))
    for warning in warnings:
        log(f"[书签] {warning}")

    unresolved = [list(item) for item, mapped in zip(parsed, mapped_for_check) if not mapped[2]]
    attachment_pdf = work_dir / out_pdf.name
    with stage_timer.stage("apply_toc"):
        try:
            apply_toc(pdf_path=pdf_path, output_pdf=attachment_pdf, toc_items=mapped_for_check, is_physical=True)
        except (OSError, RuntimeError) as exc:
            if not attachment_pdf.exists():
                raise
            fallback_pdf = work_dir / f"{out_pdf.stem}_{int(time.time())}.pdf"
            log(f"[警告] 附件成品 {attachment_pdf} 被占用 ({exc})，改存至备用路径：{fallback_pdf}")
            attachment_pdf = fallback_pdf
            apply_toc(pdf_path=pdf_path, output_pdf=attachment_pdf, toc_items=mapped_for_check, is_physical=True)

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
                "route": route,
                "route_reason": route_reason,
                "offset": reported_offset,
                "toc_range": [toc_pages[0], toc_pages[-1]],
                "toc_ranges": toc_ranges,
                "unresolved": unresolved,
                "physical_items": [list(item) for item in mapped_for_check if item[2]],
                **(
                    {
                        "alignment": review_meta["alignment"],
                        "empty_pages": review_meta["empty_pages"],
                        "failed_pages": review_meta.get("failed_pages", []),
                    }
                    if route == "complex" and "alignment" in review_meta
                    else {}
                ),
                "review_status": review_meta.get("status", "OK"),
                "summary": review_meta.get("summary", ""),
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

    summary = f"route={route}, toc_items={len(parsed)}, unresolved={len(unresolved)}"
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
        route=route,
    )
    return job, summary
