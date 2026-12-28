from __future__ import annotations

import re
from pathlib import Path
from typing import Any

try:
    import pymupdf as fitz  # PyMuPDF
except ImportError:
    import fitz  # type: ignore[no-redef]

from ..core.models import (
    extract_spans_from_page_map,
    load_page_map,
    map_toc_items_to_physical,
)


CHINESE_DIGITS = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
CHINESE_UNITS = {"十": 10, "百": 100, "千": 1000}
PAGE_TOKEN_CORE_RE = r"[0-9零〇一二两三四五六七八九十百千]{1,10}"
PAGE_TOKEN_WRAPPER_RE = re.compile(
    rf"^(?:"
    rf"\(\s*(?P<paren>{PAGE_TOKEN_CORE_RE})\s*\)"
    rf"|\[\s*(?P<brack>{PAGE_TOKEN_CORE_RE})\s*\]"
    rf"|（\s*(?P<cparen>{PAGE_TOKEN_CORE_RE})\s*）"
    rf"|【\s*(?P<cbrack>{PAGE_TOKEN_CORE_RE})\s*】"
    rf"|(?P<plain>{PAGE_TOKEN_CORE_RE})"
    rf")$"
)


def chinese_num_to_int(s: str) -> int | None:
    s = s.strip()
    if not s:
        return None

    if all(ch in CHINESE_DIGITS for ch in s):
        value = 0
        for ch in s:
            value = value * 10 + CHINESE_DIGITS[ch]
        return value

    total = 0
    cur = 0
    used_unit = False
    for ch in s:
        if ch in CHINESE_DIGITS:
            cur = CHINESE_DIGITS[ch]
        elif ch in CHINESE_UNITS:
            used_unit = True
            if cur == 0:
                cur = 1
            total += cur * CHINESE_UNITS[ch]
            cur = 0
        else:
            return None
    if used_unit:
        total += cur
        return total
    return None


def _unwrap_page_token(token: str) -> str:
    token = (token or "").strip()
    token = re.sub(r"[?？]+$", "", token).strip()
    m = PAGE_TOKEN_WRAPPER_RE.fullmatch(token)
    if not m:
        return token
    for name in ("paren", "brack", "cparen", "cbrack", "plain"):
        inner = m.group(name)
        if inner:
            return inner
    return token


def parse_page_token(token: str) -> int | None:
    inner = _unwrap_page_token(token)
    if not inner:
        return None
    if inner.isdigit():
        return int(inner)
    return chinese_num_to_int(inner)


def apply_toc(
    pdf_path: Path,
    toc_items: list[tuple[int, str, int]],
    output_pdf: Path,
    offset: int = 0,
    page_map_path: Path | None = None,
    page_map: dict[str, Any] | None = None,
    toc_phys_pages: list[int | None] | None = None,
    *,
    is_physical: bool = False,
) -> None:
    resolved_page_map = None if is_physical else (
        page_map if page_map is not None else (
            load_page_map(page_map_path) if page_map_path and page_map_path.exists() else None
        )
    )
    spans = extract_spans_from_page_map(resolved_page_map)
    doc = fitz.open(pdf_path)
    try:
        max_pages = doc.page_count
        if is_physical:
            resolved_items = [(level, title, int(page)) for level, title, page in toc_items]
        elif resolved_page_map is not None:
            resolved_items = map_toc_items_to_physical(
                spans, toc_items, total_pages=max_pages, toc_phys_pages=toc_phys_pages,
            )
        else:
            resolved_items = [(level, title, page + offset) for level, title, page in toc_items]

        toc_for_pdf: list[list[Any]] = []
        prev_level = 1
        first_item = True
        for level, title, physical_page in resolved_items:
            if not (1 <= physical_page <= max_pages):
                continue
            safe_level = max(1, int(level))
            if first_item:
                safe_level = 1
                first_item = False
            elif safe_level > prev_level + 1:
                safe_level = prev_level + 1
            toc_for_pdf.append([safe_level, title, physical_page])
            prev_level = safe_level
        if not toc_for_pdf:
            raise ValueError("没有可映射的书签")
        doc.set_toc(toc_for_pdf)
        output_pdf.parent.mkdir(parents=True, exist_ok=True)
        doc.save(output_pdf)
    finally:
        doc.close()
