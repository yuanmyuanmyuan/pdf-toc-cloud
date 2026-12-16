from __future__ import annotations

import re
from pathlib import Path
from typing import Callable

try:
    import pymupdf as fitz
except ImportError:
    import fitz  # type: ignore[no-redef]
import numpy as np

MU_VARIANTS = ["目", "录", "錄", "彔"]
TAIL_VARIANTS = ["录", "錄", "彔"]
PREFIX_PATTERNS = [r"总", r"第", r"章节", r"章節", r"全书", r"全書"]

SIMPLIFIED_HINT_CHARS = set("书术体后发复页录节总这边广东龙")
TRADITIONAL_HINT_CHARS = set("書術體後發複頁錄節總這邊廣東龍")

PAGE_NO_RE = re.compile(r"(?<!\d)(\d{1,4})(?!\d)")
CJK_CHAR_RE = re.compile(r"[\u3400-\u9fff]")
LATIN_WORD_RE = re.compile(r"\b[A-Za-z]{2,}\b")
MIN_TOC_EDGE_PAGE_NOS = 6
CHAPTER_SIGNAL_PATTERNS = [
    re.compile(r"第\s*[0-9零〇一二两三四五六七八九十百千两]+\s*[章篇部卷]"),
    re.compile(r"\b(?:CHAPTER|PART)\s+(?:\d+|[IVXLCDM]+|ONE|TWO|THREE|FOUR|FIVE)\b", re.I),
]

TOC_PAGE_NO_REGIONS = {
    "horizontal": [
        ("right", (0.68, 0.05, 1.00, 0.95)),
        ("bottom", (0.00, 0.70, 1.00, 1.00)),
    ],
    "vertical": [
        ("bottom", (0.05, 0.70, 0.95, 1.00)),
        ("right", (0.70, 0.00, 1.00, 1.00)),
    ],
}


def find_toc_keyword_matches(text: str) -> list[tuple[str, str]]:
    hits: list[tuple[str, str]] = []
    if not text:
        return hits
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for ln in lines:
        m_en = re.search(r"\bCONTENTS\b", ln, flags=re.I) or re.search(r"TABLE\s+OF\s+CONTENTS", ln, flags=re.I)
        if m_en:
            hits.append((ln, m_en.group(0)))
            continue
        chapter_match = next((pattern.search(ln) for pattern in CHAPTER_SIGNAL_PATTERNS if pattern.search(ln)), None)
        if chapter_match:
            hits.append((ln, chapter_match.group(0)))
            continue
        for m in MU_VARIANTS:
            for t in TAIL_VARIANTS:
                m_core = re.search(fr"{m}[\s\S]{{0,8}}{t}", ln)
                if m_core:
                    hits.append((ln, m_core.group(0)))
                    break
                found = False
                for pfx in PREFIX_PATTERNS:
                    m_pfx = re.search(fr"{pfx}[\s\S]{{0,8}}{m}[\s\S]{{0,8}}{t}", ln)
                    if m_pfx:
                        hits.append((ln, m_pfx.group(0)))
                        found = True
                        break
                if found:
                    break
            else:
                continue
            break
    return list(dict.fromkeys(hits))


def count_page_no_tokens(text: str) -> int:
    return len(page_no_values(text))


def page_no_values(text: str) -> set[int]:
    nums: set[int] = set()
    for m in PAGE_NO_RE.finditer(text or ""):
        v = int(m.group(1))
        if 1 <= v <= 5000:
            nums.add(v)
    return nums


def _ocr_pixmap_text(pix: fitz.Pixmap, ocr) -> str:
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 1:
        arr = np.repeat(arr, 3, axis=2)
    try:
        result = ocr.ocr(arr, cls=False)
    except TypeError:
        result = ocr.ocr(arr)

    if not result:
        return ""

    first = result[0]
    lines: list[str] = []
    if isinstance(first, dict):
        texts = first.get("rec_texts") or []
        lines = [str(t).strip() for t in texts if str(t).strip()]
    else:
        blocks = first if isinstance(first, list) else result
        for item in blocks:
            if item and len(item) >= 2 and item[1]:
                s = str(item[1][0]).strip()
                if s:
                    lines.append(s)
    return " ".join(lines)


def _ocr_page_text(page: fitz.Page, ocr, scale: float, layout: str) -> str:
    ocr_scale = max(1.5, scale * (0.9 if layout == "vertical" else 0.8))
    pix = page.get_pixmap(matrix=fitz.Matrix(ocr_scale, ocr_scale), alpha=False)
    return _ocr_pixmap_text(pix, ocr)


def count_toc_edge_page_no_tokens(page: fitz.Page, ocr, scale: float, layout: str) -> tuple[int, dict[str, int]]:
    rect = page.rect
    crop_scale = max(1.8, scale)
    counts: dict[str, int] = {}
    all_page_nos: set[int] = set()
    for region_name, region in TOC_PAGE_NO_REGIONS.get(layout, TOC_PAGE_NO_REGIONS["horizontal"]):
        x0, y0, x1, y1 = region
        clip = fitz.Rect(
            rect.x0 + rect.width * x0,
            rect.y0 + rect.height * y0,
            rect.x0 + rect.width * x1,
            rect.y0 + rect.height * y1,
        )
        pix = page.get_pixmap(matrix=fitz.Matrix(crop_scale, crop_scale), clip=clip, alpha=False)
        region_page_nos = page_no_values(_ocr_pixmap_text(pix, ocr))
        counts[region_name] = len(region_page_nos)
        all_page_nos.update(region_page_nos)
    return len(all_page_nos), counts


def is_toc_start_signal(page: fitz.Page, ocr, scale: float, layout: str) -> tuple[bool, str, str, int, dict[str, int]]:
    edge_page_no_count, edge_counts = count_toc_edge_page_no_tokens(page, ocr=ocr, scale=scale, layout=layout)
    ocr_text = _ocr_page_text(page, ocr=ocr, scale=scale, layout=layout)
    matches = find_toc_keyword_matches(ocr_text)
    matched_block = matches[0][1] if matches else ""
    if matched_block and edge_page_no_count >= MIN_TOC_EDGE_PAGE_NOS:
        reason = f"keyword={matched_block};edge_page_nos={edge_page_no_count}"
        return True, reason, matched_block, edge_page_no_count, edge_counts
    return False, "", matched_block, edge_page_no_count, edge_counts


def _page_layout_hint(page: fitz.Page) -> str:
    rect = page.rect
    return "vertical" if rect.height > rect.width * 1.2 else "horizontal"


def detect_doc_profile(
    pdf_path: Path,
    ocr,
    scale: float,
    sample_pages: int = 10,
    logger: Callable[[str], None] | None = None,
) -> dict[str, str]:
    def log(msg: str) -> None:
        print(msg)
        if logger:
            logger(msg)

    doc = fitz.open(pdf_path)
    try:
        n = min(doc.page_count, max(1, sample_pages))
        trad_cnt = 0
        simp_cnt = 0
        cjk_cnt = 0
        latin_word_cnt = 0
        vertical_cnt = 0
        horizontal_cnt = 0

        for i in range(n):
            page = doc.load_page(i)
            lay = _page_layout_hint(page)
            if lay == "vertical":
                vertical_cnt += 1
            else:
                horizontal_cnt += 1

            ocr_text = _ocr_page_text(page, ocr=ocr, scale=scale, layout=lay)
            trad_ocr = sum(1 for ch in ocr_text if ch in TRADITIONAL_HINT_CHARS)
            simp_ocr = sum(1 for ch in ocr_text if ch in SIMPLIFIED_HINT_CHARS)
            cjk_ocr = len(CJK_CHAR_RE.findall(ocr_text))
            latin_ocr = len(LATIN_WORD_RE.findall(ocr_text))
            trad_cnt += trad_ocr
            simp_cnt += simp_ocr
            cjk_cnt += cjk_ocr
            latin_word_cnt += latin_ocr

            log(
                f"[PROFILE][PAGE {i + 1}] layout_hint={lay}, "
                f"ocr(trad={trad_ocr}, simp={simp_ocr}, cjk={cjk_ocr}, latin_words={latin_ocr})"
            )

        if latin_word_cnt >= 20 and latin_word_cnt >= max(3 * cjk_cnt, cjk_cnt + 20):
            script = "english"
            language = "en"
        else:
            script = "traditional" if trad_cnt > simp_cnt else ("simplified" if simp_cnt > trad_cnt else "mixed")
            language = "zh"
        layout = "vertical" if vertical_cnt > horizontal_cnt else "horizontal"
        log(
            f"[PROFILE] script={script}, language={language} "
            f"(trad={trad_cnt}, simp={simp_cnt}, cjk={cjk_cnt}, latin_words={latin_word_cnt}), "
            f"layout={layout} (v={vertical_cnt}, h={horizontal_cnt})"
        )
        return {"script": script, "language": language, "layout": layout}
    finally:
        doc.close()


def scan_toc_start_first_keyword(
    pdf_path: Path,
    ocr,
    scale: float,
    search_end_idx: int,
    profile: dict[str, str] | None = None,
    logger: Callable[[str], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> int | None:
    def log(msg: str) -> None:
        print(msg)
        if logger:
            logger(msg)

    use_profile = profile or detect_doc_profile(pdf_path=pdf_path, ocr=ocr, scale=scale, logger=logger)
    doc = fitz.open(pdf_path)
    try:
        end_idx = min(doc.page_count - 1, max(0, search_end_idx))
        for idx in range(0, end_idx + 1):
            if should_stop and should_stop():
                raise RuntimeError("用户已请求停止")
            page = doc.load_page(idx)
            hit, reason, _block, edge_page_no_count, edge_counts = is_toc_start_signal(
                page,
                ocr=ocr,
                scale=scale,
                layout=use_profile["layout"],
            )
            log(
                f"[TOC_SCAN] page={idx + 1}/{end_idx + 1} "
                f"edge_page_no_count={edge_page_no_count} edge_counts={edge_counts} "
                f"keyword_and_number_hit={hit}"
            )
            if hit:
                log(f"[TOC_SCAN] hit by keyword-and-page-number rule, reason={reason}, toc_start_page={idx + 1}")
                return idx
    finally:
        doc.close()
    return None


def scan_toc_candidate_pages(
    pdf_path: Path,
    ocr,
    scale: float,
    search_end_idx: int,
    profile: dict[str, str] | None = None,
    logger: Callable[[str], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> list[dict[str, object]]:
    """检查从第 1 页到 search_end_idx 的所有页，返回全部目录规则命中页。"""
    def log(msg: str) -> None:
        print(msg)
        if logger:
            logger(msg)

    use_profile = profile or detect_doc_profile(pdf_path=pdf_path, ocr=ocr, scale=scale, logger=logger)
    candidates: list[dict[str, object]] = []
    doc = fitz.open(pdf_path)
    try:
        end_idx = min(doc.page_count - 1, max(0, search_end_idx))
        for idx in range(0, end_idx + 1):
            if should_stop and should_stop():
                raise RuntimeError("用户已请求停止")
            page = doc.load_page(idx)
            hit, reason, matched_block, edge_page_no_count, edge_counts = is_toc_start_signal(
                page,
                ocr=ocr,
                scale=scale,
                layout=use_profile["layout"],
            )
            log(
                f"[TOC_CANDIDATE_SCAN] page={idx + 1}/{end_idx + 1} "
                f"edge_page_no_count={edge_page_no_count} edge_counts={edge_counts} "
                f"keyword_and_number_hit={hit} reason={reason}"
            )
            if hit:
                candidates.append({
                    "page_index": idx,
                    "physical_page": idx + 1,
                    "reason": reason,
                    "matched_block": matched_block,
                    "edge_page_no_count": edge_page_no_count,
                    "edge_counts": edge_counts,
                })
    finally:
        doc.close()
    log(f"[TOC_CANDIDATE_SCAN] candidates={[c['physical_page'] for c in candidates]}")
    return candidates


def keep_first_candidates_per_consecutive_run(
    candidates: list[dict[str, object]],
    keep_count: int = 2,
) -> list[dict[str, object]]:
    """对连续物理页候选分组，每组只保留最前面的 keep_count 页。"""
    if keep_count <= 0:
        return []
    ordered = sorted(candidates, key=lambda row: int(row["physical_page"]))
    kept: list[dict[str, object]] = []
    previous_page: int | None = None
    position_in_run = 0
    for row in ordered:
        physical_page = int(row["physical_page"])
        if previous_page is None or physical_page != previous_page + 1:
            position_in_run = 1
        else:
            position_in_run += 1
        if position_in_run <= keep_count:
            kept.append(row)
        previous_page = physical_page
    return kept


def scan_toc_start_keyword_in_range(
    pdf_path: Path,
    ocr,
    scale: float,
    search_start_idx: int,
    search_end_idx: int,
    profile: dict[str, str] | None = None,
    logger: Callable[[str], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> int | None:
    def log(msg: str) -> None:
        print(msg)
        if logger:
            logger(msg)

    use_profile = profile or detect_doc_profile(pdf_path=pdf_path, ocr=ocr, scale=scale, logger=logger)
    doc = fitz.open(pdf_path)
    try:
        start_idx = max(0, search_start_idx)
        end_idx = min(doc.page_count - 1, max(start_idx, search_end_idx))
        for idx in range(start_idx, end_idx + 1):
            if should_stop and should_stop():
                raise RuntimeError("用户已请求停止")
            page = doc.load_page(idx)
            hit, reason, _block, edge_page_no_count, edge_counts = is_toc_start_signal(
                page,
                ocr=ocr,
                scale=scale,
                layout=use_profile["layout"],
            )
            log(
                f"[TOC_SCAN] page={idx + 1}/{end_idx + 1} "
                f"edge_page_no_count={edge_page_no_count} edge_counts={edge_counts} "
                f"keyword_and_number_hit={hit}"
            )
            if hit:
                log(f"[TOC_SCAN] hit by keyword-and-page-number rule, reason={reason}, toc_start_page={idx + 1}")
                return idx
    finally:
        doc.close()
    return None
