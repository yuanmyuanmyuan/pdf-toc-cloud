from __future__ import annotations

from pathlib import Path
from typing import Callable

try:
    import pymupdf as fitz  # PyMuPDF
except ImportError:
    import fitz  # type: ignore[no-redef]

from pdf_toc_cloud.cloud_locator import locate_toc_range_via_grid
from pdf_toc_cloud.llm_client import extract_toc_block
from pdf_toc_cloud.models import BookSpec, PdfJobResult, RenderProfile
from pdf_toc_cloud.pdf_normalizer import normalized_scale
from pdf_toc_cloud.toc_apply import apply_toc, parse_toc_markdown
from pdf_toc_cloud.toc_recognition import fold_brief_toc_if_present, recognize_two_stage


Logger = Callable[[str], None]
ShouldStop = Callable[[], bool]
LlmCallable = Callable[[str, str, list[Path]], str]


def render_toc_pages(
    pdf_path: Path,
    physical_pages: list[int],
    out_dir: Path,
    profile: RenderProfile,
    should_stop: ShouldStop | None = None,
) -> list[Path]:
    """Render target physical pages as width-capped JPEGs for cloud VLM recognition."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rendered: list[Path] = []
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
            out_path = out_dir / f"toc_{pno:04d}.jpg"
            pix.pil_save(str(out_path), format="JPEG", quality=88)
            rendered.append(out_path)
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
    max_toc_pages: int = 32,
    max_workers: int = 32,
    logger: Logger | None = None,
    should_stop: ShouldStop | None = None,
    relative_path: str = "",
    attachments_removed: int = 0,
) -> tuple[PdfJobResult, str]:
    """Stage 2 for cloud edition: grid-locate TOC range (unless direct), recognize, verify floor, and write PDF."""
    if spec.status != "PASS":
        raise RuntimeError(f"BookSpec 状态为 {spec.status}，无法进入阶段二: {spec.reason}")

    log = logger or (lambda _m: None)
    pdf_path = Path(spec.pdf_path)
    work_dir.mkdir(parents=True, exist_ok=True)
    pm_path = work_dir / spec.page_map_file
    vol = spec.volumes[0]

    rmode = (toc_range_mode or "auto").strip().lower()
    if rmode == "direct":
        toc_start, toc_end = vol.toc_start, vol.toc_end
        log(f"[目录范围] 直通模式 (direct): pages={toc_start}-{toc_end}")
    else:
        toc_start, toc_end, _grid_reply = locate_toc_range_via_grid(
            pdf_path=pdf_path,
            body_start_physical=vol.body_start,
            out_dir=work_dir,
            call_llm=call_llm,
            total_pages=spec.total_pages,
        )
        log(f"[云端网格定位] 目录范围={toc_start}-{toc_end}")

    toc_pages = list(range(toc_start, toc_end + 1))
    if not toc_pages:
        raise RuntimeError("未定位到有效目录页范围")
    if len(toc_pages) > max_toc_pages:
        raise RuntimeError(f"目录页数过多({len(toc_pages)}>{max_toc_pages})，已拦截")

    log(f"[两阶段目录识别] 共 {len(toc_pages)} 页（长图拼接自适应切分，全局并发池={max_workers}）")
    toc_images = render_toc_pages(pdf_path, toc_pages, work_dir, spec.render_profile, should_stop=should_stop)
    toc_raw = recognize_two_stage(
        toc_images=toc_images,
        work_dir=work_dir,
        call_llm=call_llm,
        call_content_llm=call_content_llm,
        max_workers=max_workers,
        max_attempts=3,
        page_densities={},
        global_concurrency=max_workers,
    )
    toc_clean = extract_toc_block(toc_raw) or toc_raw
    toc_md_path = work_dir / "toc_clean.md"
    toc_md_path.write_text(toc_clean, encoding="utf-8")

    parsed = parse_toc_markdown(toc_md_path)
    if not parsed:
        raise RuntimeError("目录解析为空")
    parsed = fold_brief_toc_if_present(parsed)

    ok, warnings = check_toc_quality(
        [(lvl, t, spec.map_printed_to_physical(1, p) or 0) for lvl, t, p in parsed],
        spec.total_pages,
    )
    if not ok:
        raise RuntimeError("; ".join(warnings))

    apply_toc(
        pdf_path=pdf_path,
        output_pdf=out_pdf,
        toc_items=parsed,
        offset=vol.anchor_offset,
        page_map_path=pm_path if pm_path.exists() else None,
        front_page_texts={},
        toc_physical_pages=set(toc_pages),
    )

    (work_dir / "process_meta.txt").write_text(
        f"source={pdf_path}\n"
        f"output={out_pdf}\n"
        f"page_count={spec.total_pages}\n"
        f"toc_range={toc_start}-{toc_end}\n"
        f"toc_items={len(parsed)}\n",
        encoding="utf-8",
    )
    summary = f"toc_items={len(parsed)}, page_map={pm_path.name}, offset={vol.anchor_offset}"
    job = PdfJobResult(
        source=str(pdf_path),
        output=str(out_pdf),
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
