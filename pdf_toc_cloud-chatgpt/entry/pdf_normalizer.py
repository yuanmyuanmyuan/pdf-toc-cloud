from __future__ import annotations

from pathlib import Path

try:
    import pymupdf as fitz
except ImportError:
    import fitz  # type: ignore[no-redef]


TARGET_TOC_LONG_SIDE = 1800.0
TARGET_PAGENO_LONG_SIDE = 2400.0
SPREAD_ASPECT_THRESHOLD = 1.15
MAX_SAFE_PAGES = 3500
MAX_SAFE_NATIVE_IMAGE_SIDE = 16000


def normalized_scale(page: fitz.Page, target_long_side: float = TARGET_TOC_LONG_SIDE) -> float:
    """Compute a normalized zoom factor so the rendered page's longest side equals target_long_side."""
    max_dim = max(1.0, float(max(page.rect.width, page.rect.height)))
    return target_long_side / max_dim


def check_pdf_safety_doc(
    doc: fitz.Document,
    *,
    max_pages: int = MAX_SAFE_PAGES,
    max_native_side: int = MAX_SAFE_NATIVE_IMAGE_SIDE,
) -> tuple[bool, str, int]:
    """Quick pre-check safety fuse on an already-open fitz.Document."""
    n = doc.page_count
    if n <= 0:
        return False, "PDF 页数为 0", 0
    if n > max_pages:
        return False, f"PDF 总页数 {n} 超过安全上限 {max_pages}", n
    sample_idxs = sorted({0, n // 2, n - 1})
    for idx in sample_idxs:
        pg = doc.load_page(idx)
        for img in pg.get_images(full=True):
            w, h = int(img[2] or 0), int(img[3] or 0)
            if max(w, h) > max_native_side:
                return False, f"第 {idx + 1} 页内嵌位图尺寸异常过大 ({w}x{h} > {max_native_side})", n
    return True, "", n


def check_pdf_safety(
    pdf_path: Path,
    *,
    max_pages: int = MAX_SAFE_PAGES,
    max_native_side: int = MAX_SAFE_NATIVE_IMAGE_SIDE,
) -> tuple[bool, str, int]:
    """Quick pre-check safety fuse against absurdly huge PDFs or extreme raw bitmaps."""
    doc = fitz.open(pdf_path)
    try:
        return check_pdf_safety_doc(doc, max_pages=max_pages, max_native_side=max_native_side)
    finally:
        doc.close()


def detect_2up_spread_doc(doc: fitz.Document, sample_pages: int = 24) -> bool:
    """Return True if a significant proportion of sampled pages are horizontal 2-up spreads."""
    n = doc.page_count
    if n <= 0:
        return False
    if n <= sample_pages:
        indices = list(range(n))
    else:
        step = (n - 1) / (sample_pages - 1)
        indices = sorted({int(round(i * step)) for i in range(sample_pages)})
    spread_count = sum(
        1
        for i in indices
        if (float(doc.load_page(i).rect.width) / max(1.0, float(doc.load_page(i).rect.height))) >= SPREAD_ASPECT_THRESHOLD
    )
    return spread_count >= max(2, int(len(indices) * 0.15))


def detect_2up_spread_pdf(pdf_path: Path) -> bool:
    """Return True if the PDF contains a significant proportion of horizontal 2-up spread pages."""
    doc = fitz.open(pdf_path)
    try:
        return detect_2up_spread_doc(doc)
    finally:
        doc.close()


def detect_vertical_text_doc(doc: fitz.Document, sample_pages: int = 5) -> bool:
    """Fast pixel-projection check (<5ms/page, 0 OCR) on an already-open fitz.Document."""
    n = doc.page_count
    if n <= 0:
        return False
    ratios = [0.25, 0.40, 0.55, 0.70, 0.85][: max(1, sample_pages)]
    indices = sorted({max(0, min(n - 1, int(n * r))) for r in ratios})
    vertical_votes = 0
    valid_pages = 0
    for idx in indices:
        pg = doc.load_page(idx)
        max_dim = max(1.0, float(max(pg.rect.width, pg.rect.height)))
        sc = 240.0 / max_dim
        pix = pg.get_pixmap(matrix=fitz.Matrix(sc, sc), colorspace=fitz.csGRAY, alpha=False)
        w_s, h_s = pix.width, pix.height
        if w_s < 40 or h_s < 40:
            continue
        data = pix.samples
        r_top, r_bot = int(0.15 * h_s), int(0.88 * h_s)
        c_lo, c_hi = int(0.12 * w_s), int(0.88 * w_s)
        body_rows = max(1, r_bot - r_top)
        body_cols = max(1, c_hi - c_lo)
        col_dark = [0] * w_s
        row_dark = [0] * h_s
        for r in range(r_top, r_bot):
            row_start = r * w_s
            for c in range(c_lo, c_hi):
                if data[row_start + c] < 230:
                    col_dark[c] += 1
                    row_dark[r] += 1
        total_ink = sum(col_dark[c_lo:c_hi])
        if total_ink < body_rows * body_cols * 0.01:
            continue
        valid_pages += 1

        def _count_transitions(counts: list[int], start: int, end: int, denom: int) -> tuple[int, int]:
            ink_runs = 0
            gaps = 0
            in_ink = False
            gap_len = 0
            for i in range(start, end):
                if (counts[i] / denom) >= 0.015:
                    if not in_ink:
                        ink_runs += 1
                        in_ink = True
                    gap_len = 0
                else:
                    gap_len += 1
                    if gap_len >= 2:
                        if in_ink:
                            gaps += 1
                        in_ink = False
            return ink_runs, gaps

        ink_cols, col_gaps = _count_transitions(col_dark, c_lo, c_hi, body_rows)
        _ink_rows, row_gaps = _count_transitions(row_dark, r_top, r_bot, body_cols)
        if ink_cols >= 5 and col_gaps > row_gaps:
            vertical_votes += 1
    return valid_pages > 0 and vertical_votes * 2 >= valid_pages


def detect_vertical_text_pdf(pdf_path: Path, sample_pages: int = 5) -> bool:
    """Fast pixel-projection check (<5ms/page, 0 OCR) to detect traditional vertical-column typesetting."""
    doc = fitz.open(pdf_path)
    try:
        return detect_vertical_text_doc(doc, sample_pages=sample_pages)
    finally:
        doc.close()
