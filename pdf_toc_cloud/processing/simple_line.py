"""Fast Simple Line: single offset probe -> 1-round front grid -> Approach-A concurrent slice recognition."""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
import json
from pathlib import Path
import re
import time
from typing import Any

try:
    import pymupdf as fitz
except ImportError:
    import fitz  # type: ignore[no-redef]
from PIL import Image, ImageDraw, ImageFont

from ..core.models import StageTimer, TocEntry, resolve_missing_pages_with_phys
from .complex_locator import _coerce_page_int, merge_ranges
from .llm_client import parse_json_object
from .toc_apply import parse_page_token


SIMPLE_OFFSET_PROMPT = (
    "每格顶部蓝条标有格号 #1、#2…，下方为该页页眉与页脚裁剪拼接。\n"
    "请严格按格号读取每格实际印刷的阿拉伯数字页码（忽略章节号、年份、公式）；若无印刷页码填 null，禁止推算或错位。\n"
    '仅返回 JSON 对象：{"pages": {"1": 正整数或null, "2": 正整数或null, ...}}。'
)

SIMPLE_GRID_PROMPT = (
    "每张拼图包含正文之前的页面缩略图，每格顶部红底标签“P = N”为真实 PDF 物理页码。\n"
    "请逐张检查全部拼图，找出真正的【章节详细目录】物理页码起止范围（按章节顺序、页码递增；若有简目与详目，选详目；不含扉页/版权/序言/正文）。\n"
    '严格返回 JSON：{"found": true, "ranges": [[起始物理页整数, 结束物理页整数]]}；'
    '若未找到目录返回 {"found": false, "ranges": []}。'
)

S1_PROMPT = (
    "按阅读顺序提取图片中的全部目录条目（双栏先左栏后右栏；保留原文语种与编号，合并跨行断句，去掉页眉页脚与非目录页）。\n"
    '如果此页不是目录页（如封面、扉页、版权页、序言、正文、空白页或索引等），直接返回 {"items": []}，不要强行提取。\n'
    '严格返回 JSON：{"items": [[层级整数(1起), "标题", 页码整数或null], ...]}。'
    '无目录条目时返回 {"items": []}。'
)

_PART_HEADING_RE = re.compile(
    r"^(?:第\s*[0-9零〇一二两三四五六七八九十百千]+\s*[篇部卷编单元]|"
    r"(?:Part|Unit|Section)\s+(?:[IVXLCDM]+|\d+|One|Two|Three|Four|Five|Six)\b)",
    re.I,
)
_CHAPTER_HEADING_RE = re.compile(
    r"^(?:第\s*[0-9零〇一二两三四五六七八九十百千]+\s*章|Chapter\s+(?:[IVXLCDM]+|\d+)\b)",
    re.I,
)
_BARE_CHAPTER_BADGE_RE = re.compile(
    r"^(?:第\s*[0-9零〇一二两三四五六七八九十百千]+\s*章|Chapter\s+(?:[IVXLCDM]+|\d+))$",
    re.I,
)
_SUB4_RE = re.compile(r"^\d+\.\d+\.\d+\.\d+(?:\s|$)")
_SUB3_RE = re.compile(r"^\d+\.\d+\.\d+(?:\s|$)")
_SUB2_RE = re.compile(r"^\d+\.\d+(?:\s|$)")
_CHAPTER_TAIL_RE = re.compile(
    r"^(?:小结|关键术语|关键词语|本章小结|思考题|习题|复习题|练习题|Summary|Key\s+Terms|Exercises|Review\s+Questions)\b",
    re.I,
)
_CONTAINER_OR_SPECIAL_RE = re.compile(
    r"^(?:第\s*[0-9零〇一二两三四五六七八九十百千]+\s*[篇部卷编单元章]|"
    r"(?:Part|Unit|Chapter|Appendix|Preface|Foreword|Introduction|Bibliography|References|Index)\b|"
    r"(?:附录|前言|序言|序|绪论|译者序|出版后记|译后记|参考文献|索引|重要词汇|专栏))",
    re.I,
)
_NEW_ENTRY_PREFIX_RE = re.compile(
    r"^(?:第\s*[0-9零〇一二两三四五六七八九十百千]+\s*[篇部卷编单元章节]|"
    r"\d+\.\d+|专栏|附录|小结|关键术语|关键词语|(?:Part|Unit|Chapter|Appendix)\b)",
    re.I,
)
_TOC_HEADER_NOISE_RE = re.compile(
    r"^(?:目\s*录|总\s*目\s*录|简\s*明\s*目\s*录|详\s*细\s*目\s*录|目\s*次|"
    r"CONTENTS|BRIEF\s+CONTENTS|DETAILED\s+CONTENTS|TABLE\s+OF\s+CONTENTS)$",
    re.I,
)


# ------------------------------------------------------------------
# Step 1: Lightweight 4-point single-offset probe (for manual simple mode)
# ------------------------------------------------------------------


def probe_simple_offset(
    pdf_path: Path,
    total_pages: int,
    out_dir: Path,
    call_llm: Callable[[str, str, list[Path]], str],
    *,
    logger: Callable[[str], None] | None = None,
) -> int:
    """Sample 4 body pages (top 18% + bottom 18%) in 1 collage to obtain a single consensus offset."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sample_pages = sorted(
        {max(1, min(total_pages, int(round(total_pages * r)))) for r in (0.20, 0.40, 0.60, 0.80)}
    )
    try:
        slot_font = ImageFont.load_default(size=28)
    except TypeError:
        slot_font = ImageFont.load_default()
    banner_h = 40
    tiles: list[Image.Image] = []

    with fitz.open(pdf_path) as doc:
        for slot_idx, p in enumerate(sample_pages, 1):
            page = doc[p - 1]
            scale = min(1152 / max(1.0, float(page.rect.width)), 2200 / max(1.0, float(page.rect.height)))
            pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), colorspace=fitz.csRGB, alpha=False)
            im = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            w, h = im.size
            band_h = max(40, round(h * 0.18))
            strip = Image.new("RGB", (w, band_h * 2 + 6), "#cccccc")
            strip.paste(im.crop((0, 0, w, band_h)), (0, 0))
            strip.paste(im.crop((0, max(0, h - band_h), w, h)), (0, band_h + 6))

            labeled = Image.new("RGB", (w, strip.height + banner_h), "white")
            draw = ImageDraw.Draw(labeled)
            draw.rectangle((0, 0, w, banner_h), fill="#1752aa")
            draw.text((14, 6), f"#{slot_idx}", fill="white", font=slot_font)
            labeled.paste(strip, (0, banner_h))
            tiles.append(labeled)

    canvas_w = max(t.width for t in tiles)
    canvas_h = sum(t.height for t in tiles) + 18 * max(0, len(tiles) - 1)
    canvas = Image.new("RGB", (canvas_w, canvas_h), "#1752aa")
    y = 0
    for t in tiles:
        canvas.paste(t, (0, y))
        y += t.height + 18

    sheet_path = out_dir / "anchor_simple_b01.jpg"
    canvas.save(sheet_path, quality=95, subsampling=0)

    prompt = SIMPLE_OFFSET_PROMPT + f" 本图共 {len(sample_pages)} 格（#1 到 #{len(sample_pages)}），必须逐格对应。"
    raw = call_llm("简单偏移采样", prompt, [sheet_path])
    raw_pages = parse_json_object(raw).get("pages")
    if isinstance(raw_pages, dict):
        values = [raw_pages.get(str(i), raw_pages.get(f"#{i}")) for i in range(1, len(sample_pages) + 1)]
    elif isinstance(raw_pages, list) and len(raw_pages) == len(sample_pages):
        values = raw_pages
    else:
        raise ValueError(f"简单偏移采样返回数量不匹配: {sheet_path.name}")

    offsets: list[int] = []
    for phys, val in zip(sample_pages, values):
        printed = _coerce_page_int(val)
        if printed is not None:
            offsets.append(phys - printed)

    if not offsets:
        raise RuntimeError("简单模式未识别到有效正文印刷页码，请改用「自动」模式或「用复杂版重做」")

    offset, hits = Counter(offsets).most_common(1)[0]
    if offset <= 0:
        raise RuntimeError(f"简单模式算得正文偏移异常(offset={offset})，请改用「自动」模式或「用复杂版重做」")
    if logger:
        logger(f"[简单偏移] 采样 {sample_pages} -> offset=+{offset} (命中 {hits}/{len(offsets)})")
    return int(offset)


# ------------------------------------------------------------------
# Step 2: 1-round front-matter 3x3 grid TOC range locator
# ------------------------------------------------------------------


def render_page_grid_sheets(
    pdf_path: Path,
    physical_pages: list[int],
    out_dir: Path,
    prefix: str = "front",
    *,
    cols: int = 3,
    rows: int = 3,
    tile_width: int = 440,
    jpeg_quality: int = 80,
) -> list[Path]:
    """Render pages into labeled cols x rows JPEG grid sheets with red `P = N` banners."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if not physical_pages:
        return []
    per_sheet = max(1, cols * rows)
    banner_h = 44
    pad = 8
    try:
        font = ImageFont.load_default(size=28)
    except TypeError:
        font = ImageFont.load_default()
    sheets: list[Path] = []

    with fitz.open(pdf_path) as doc:
        for sheet_idx in range(0, len(physical_pages), per_sheet):
            chunk = physical_pages[sheet_idx : sheet_idx + per_sheet]
            tiles: list[Image.Image] = []
            max_tile_h = 100
            for phys in chunk:
                if not (1 <= phys <= doc.page_count):
                    continue
                page = doc.load_page(phys - 1)
                zoom = tile_width / max(1.0, float(page.rect.width))
                pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
                if pix.n > 3:
                    pix = fitz.Pixmap(fitz.csRGB, pix)
                page_img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                tile = Image.new("RGB", (tile_width, pix.height + banner_h), (255, 255, 255))
                draw = ImageDraw.Draw(tile)
                draw.rectangle((0, 0, tile_width, banner_h), fill=(204, 0, 0))
                draw.text((12, 6), f"P = {phys}", fill=(255, 255, 255), font=font)
                tile.paste(page_img, (0, banner_h))
                max_tile_h = max(max_tile_h, tile.height)
                tiles.append(tile)

            if not tiles:
                continue
            actual_rows = (len(tiles) + cols - 1) // cols
            canvas_w = cols * tile_width + (cols + 1) * pad
            canvas_h = actual_rows * max_tile_h + (actual_rows + 1) * pad
            canvas = Image.new("RGB", (canvas_w, canvas_h), (240, 240, 240))
            for i, tile in enumerate(tiles):
                r, c = divmod(i, cols)
                x = pad + c * (tile_width + pad)
                y = pad + r * (max_tile_h + pad)
                canvas.paste(tile, (x, y))
            out_path = out_dir / f"{prefix}_grid_{len(sheets) + 1:02d}.jpg"
            canvas.save(out_path, format="JPEG", quality=jpeg_quality, optimize=True)
            sheets.append(out_path)
    return sheets


def parse_grid_toc_range(raw: str) -> tuple[bool, list[tuple[int, int]]]:
    data = parse_json_object(raw)
    found = bool(data.get("found", True))
    ranges_raw = data.get("ranges")
    ranges: list[tuple[int, int]] = []
    if isinstance(ranges_raw, list):
        for item in ranges_raw:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                s = _coerce_page_int(item[0])
                e = _coerce_page_int(item[1])
                if s is not None and e is not None:
                    ranges.append((min(s, e), max(s, e)))
    elif "start" in data and "end" in data:
        s = _coerce_page_int(data.get("start"))
        e = _coerce_page_int(data.get("end"))
        if s is not None and e is not None:
            ranges.append((min(s, e), max(s, e)))
    return found and bool(ranges), ranges


def locate_simple_toc_range(
    pdf_path: Path,
    offset: int,
    total_pages: int,
    out_dir: Path,
    call_llm: Callable[[str, str, list[Path]], str],
    *,
    max_workers: int = 32,
) -> tuple[list[int], list[list[int]]]:
    """One-round 3x3 grid scan over front matter [1, offset] to locate TOC ranges."""
    front_end = min(total_pages, max(1, int(offset)))
    front_pages = list(range(1, front_end + 1))
    sheets = render_page_grid_sheets(pdf_path, front_pages, out_dir, prefix="simple_front", cols=3, rows=3)
    if not sheets:
        return [], []

    batches = [sheets[i : i + 4] for i in range(0, len(sheets), 4)]
    found_ranges: list[tuple[int, int]] = []

    def _eval(idx: int, batch: list[Path]) -> list[tuple[int, int]]:
        reply = call_llm(f"简单网格目录定位-批{idx}", SIMPLE_GRID_PROMPT, batch)
        ok, rngs = parse_grid_toc_range(reply)
        return rngs if ok else []

    if len(batches) == 1:
        found_ranges.extend(_eval(1, batches[0]))
    else:
        with ThreadPoolExecutor(max_workers=max(1, min(8, max_workers, len(batches))), thread_name_prefix="simple-grid") as pool:
            for rngs in pool.map(lambda p: _eval(p[0], p[1]), enumerate(batches, 1)):
                found_ranges.extend(rngs)

    clamped = [
        (max(1, min(front_end, s)), max(1, min(front_end, e)))
        for s, e in found_ranges
        if s <= front_end and e >= 1
    ]
    if not clamped:
        return [], []
    merged = merge_ranges(clamped)
    toc_pages = sorted({p for s, e in merged for p in range(s, e + 1)})
    return toc_pages, merged


# ------------------------------------------------------------------
# Step 3: Whitespace-safe long-strip slicing + Approach-A S1 concurrent recognition
# ------------------------------------------------------------------


def _gray_pixels(gray: Image.Image) -> list[int]:
    if hasattr(gray, "get_flattened_data"):
        return list(gray.get_flattened_data())
    return list(gray.getdata())


def _split_two_column_if_needed(rgb: Image.Image) -> list[Image.Image]:
    W, H = rgb.size
    if W < 200 or H < 200:
        return [rgb]
    w_s = min(240, W)
    h_s = max(1, round(H * (w_s / W)))
    gray = rgb.convert("L").resize((w_s, h_s), Image.Resampling.BILINEAR)
    pixels = _gray_pixels(gray)

    r_top = int(0.15 * h_s)
    body_rows = max(1, h_s - r_top)
    c_lo = int(0.44 * w_s)
    c_hi = int(0.56 * w_s)
    col_edge = [0] * w_s
    for r in range(r_top, h_s):
        row_start = r * w_s
        for c in range(1, w_s):
            if abs(pixels[row_start + c] - pixels[row_start + c - 1]) > 18:
                col_edge[c] += 1

    left_ink = sum(col_edge[:c_lo]) / max(1, c_lo * body_rows)
    right_ink = sum(col_edge[c_hi:]) / max(1, (w_s - c_hi) * body_rows)
    if left_ink <= 0.012 or right_ink <= 0.012:
        return [rgb]

    best_gutter: tuple[int, int] | None = None
    cur_start: int | None = None
    for c in range(c_lo, c_hi + 1):
        is_empty = (col_edge[c] / body_rows) < 0.015
        if is_empty:
            if cur_start is None:
                cur_start = c
        else:
            if cur_start is not None:
                length = c - cur_start
                if length >= 3 and (best_gutter is None or length > best_gutter[1] - best_gutter[0]):
                    best_gutter = (cur_start, c)
                cur_start = None
    if cur_start is not None:
        length = (c_hi + 1) - cur_start
        if length >= 3 and (best_gutter is None or length > best_gutter[1] - best_gutter[0]):
            best_gutter = (cur_start, c_hi + 1)

    if best_gutter is None:
        return [rgb]

    cx_s = (best_gutter[0] + best_gutter[1]) / 2.0
    cx = max(20, min(W - 20, round(cx_s * (W / w_s))))
    return [
        rgb.crop((0, 0, min(W, cx + 6), H)),
        rgb.crop((max(0, cx - 6), 0, W, H)),
    ]


def stitch_and_split_toc_pages(
    pages: list[tuple[int, Image.Image]],
    out_dir: Path,
    *,
    target_slices: int = 32,
    min_slice_height: int = 900,
    jpeg_quality: int = 85,
) -> list[tuple[Path, int, int]]:
    """Stitch ordered in-memory TOC pages vertically (splitting 2-column pages first) into whitespace-safe slices."""
    if not pages:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)

    strips: list[tuple[Image.Image, int]] = []
    for page_num, im in pages:
        rgb = im.convert("RGB")
        for part in _split_two_column_if_needed(rgb):
            strips.append((part, page_num))
    if not strips:
        return []

    canvas_w = min(1400, max(im.width for im, _ in strips))
    norm_strips: list[tuple[Image.Image, int]] = []
    for im, page_num in strips:
        if im.width != canvas_w:
            new_h = max(1, round(im.height * (canvas_w / im.width)))
            im = im.resize((canvas_w, new_h), Image.Resampling.LANCZOS)
        norm_strips.append((im, page_num))

    gap = 16
    total_h = sum(im.height for im, _ in norm_strips) + gap * max(0, len(norm_strips) - 1)
    canvas = Image.new("RGB", (canvas_w, total_h), (255, 255, 255))
    strip_spans: list[tuple[int, int, int]] = []
    y_cursor = 0
    for im, page_num in norm_strips:
        canvas.paste(im, (0, y_cursor))
        strip_spans.append((y_cursor, y_cursor + im.height, page_num))
        y_cursor += im.height + gap

    n_slices = min(
        max(1, target_slices),
        max(1, len(strips) * 2),
        max(1, total_h // max(1, min_slice_height)),
    )
    if n_slices <= 1:
        out_path = out_dir / "slice_001.jpg"
        canvas.save(out_path, format="JPEG", quality=jpeg_quality, optimize=True)
        return [(out_path, strip_spans[0][2], strip_spans[-1][2])]

    w_s = min(200, canvas_w)
    h_s = max(1, round(total_h * (w_s / canvas_w)))
    gray = canvas.convert("L").resize((w_s, h_s), Image.Resampling.BILINEAR)
    pixels = _gray_pixels(gray)
    row_dark = [0] * h_s
    for r in range(h_s):
        row_start = r * w_s
        row_dark[r] = sum(
            1 for c in range(1, w_s) if abs(pixels[row_start + c] - pixels[row_start + c - 1]) > 18
        )

    scale_y = h_s / total_h
    search_win = max(60, int(0.35 * total_h / n_slices))
    cuts: list[int] = [0]
    for k in range(1, n_slices):
        prev_cut = cuts[-1]
        ideal_y = round(k * total_h / n_slices)
        lo_y = max(prev_cut + min_slice_height // 2, ideal_y - search_win)
        hi_y = min(total_h - min_slice_height // 2, ideal_y + search_win)
        if lo_y >= hi_y:
            cuts.append(max(prev_cut + 50, min(total_h - 50, ideal_y)))
            continue
        r_lo = max(0, int(lo_y * scale_y))
        r_hi = min(h_s - 1, int(hi_y * scale_y))
        ideal_r = ideal_y * scale_y
        runs: list[tuple[int, int]] = []
        cur_r: int | None = None
        for r in range(r_lo, r_hi + 1):
            if (row_dark[r] / w_s) < 0.005:
                if cur_r is None:
                    cur_r = r
            else:
                if cur_r is not None:
                    if r - cur_r >= 2:
                        runs.append((cur_r, r))
                    cur_r = None
        if cur_r is not None and (r_hi + 1 - cur_r) >= 2:
            runs.append((cur_r, r_hi + 1))

        if runs:
            best_run = max(runs, key=lambda rg: (rg[1] - rg[0], -abs((rg[0] + rg[1]) / 2.0 - ideal_r)))
            cy = max(lo_y, min(hi_y, round(((best_run[0] + best_run[1]) / 2.0) / scale_y)))
        else:
            cy = ideal_y
        cuts.append(cy)
    cuts.append(total_h)

    results: list[tuple[Path, int, int]] = []
    for idx in range(len(cuts) - 1):
        y0 = max(0, cuts[idx] - (4 if idx > 0 else 0))
        y1 = min(total_h, cuts[idx + 1] + (4 if idx + 1 < len(cuts) - 1 else 0))
        if y1 - y0 < 20:
            continue
        overlapping = [p for sy0, sy1, p in strip_spans if sy1 > y0 and sy0 < y1]
        fp = overlapping[0] if overlapping else strip_spans[0][2]
        lp = overlapping[-1] if overlapping else strip_spans[-1][2]
        out_path = out_dir / f"slice_{len(results) + 1:03d}.jpg"
        canvas.crop((0, y0, canvas_w, y1)).save(out_path, format="JPEG", quality=jpeg_quality, optimize=True)
        results.append((out_path, fp, lp))
    return results


def _coerce_page(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val if val >= 1 else None
    if isinstance(val, float) and val.is_integer():
        n = int(val)
        return n if n >= 1 else None
    if isinstance(val, str):
        parsed = parse_page_token(val)
        return parsed if parsed is not None and parsed >= 1 else None
    return None


def _coerce_level(val: Any, default: int = 1) -> int:
    if isinstance(val, int) and not isinstance(val, bool):
        return max(1, val)
    if isinstance(val, str) and val.strip().isdigit():
        return max(1, int(val.strip()))
    return max(1, default)


def parse_toc_entries(items_raw: Any, *, toc_phys: int | None = None) -> list[TocEntry]:
    if not isinstance(items_raw, list):
        return []
    entries: list[TocEntry] = []
    for row in items_raw:
        if isinstance(row, (list, tuple)) and len(row) >= 2:
            level = _coerce_level(row[0], default=1)
            title = str(row[1] or "").strip(" .-·…|")
            page = _coerce_page(row[2]) if len(row) >= 3 else None
        elif isinstance(row, dict):
            level = _coerce_level(row.get("level"), default=1)
            title = str(row.get("title") or "").strip(" .-·…|")
            page = _coerce_page(row.get("page"))
        else:
            continue
        if title:
            entries.append(TocEntry(level=level, title=title, page=page, toc_phys=toc_phys))
    return entries


def parse_toc_entries_json(raw: str, *, toc_phys: int | None = None) -> list[TocEntry]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw or "").strip(), flags=re.I | re.S).strip()
    if cleaned.startswith("["):
        return parse_toc_entries(json.loads(cleaned), toc_phys=toc_phys)
    data = parse_json_object(raw)
    return parse_toc_entries(data.get("items"), toc_phys=toc_phys)


def _join_titles(left: str, right: str) -> str:
    joiner = "" if (re.search(r"[\u4e00-\u9fff]$", left) and re.match(r"^[\u4e00-\u9fff]", right)) else " "
    return f"{left}{joiner}{right}".strip()


def pre_normalize_entries(
    ordered_groups: list[tuple[int, int, list[TocEntry]]],
) -> list[TocEntry]:
    """Merge wrapped titles and deterministically align hierarchy levels across slices (Approach A)."""
    raw_items: list[tuple[int, TocEntry]] = []
    for group_idx, (_first_page, _last_page, group_entries) in enumerate(ordered_groups):
        merged: list[TocEntry] = []
        for entry in group_entries:
            title = entry.title.strip(" .-·…|")
            if not title:
                continue
            cur = TocEntry(level=max(1, entry.level), title=title, page=entry.page, toc_phys=entry.toc_phys)
            if (
                merged
                and _BARE_CHAPTER_BADGE_RE.match(merged[-1].title)
                and cur.page is not None
                and (merged[-1].page is None or merged[-1].page == cur.page)
                and not _NEW_ENTRY_PREFIX_RE.match(cur.title)
            ):
                prev = merged[-1]
                merged[-1] = TocEntry(level=prev.level, title=f"{prev.title} {cur.title}", page=cur.page, toc_phys=prev.toc_phys)
            elif (
                merged
                and merged[-1].page is None
                and cur.page is not None
                and not _CONTAINER_OR_SPECIAL_RE.match(merged[-1].title)
                and not _NEW_ENTRY_PREFIX_RE.match(cur.title)
            ):
                prev = merged[-1]
                merged[-1] = TocEntry(level=prev.level, title=_join_titles(prev.title, cur.title), page=cur.page, toc_phys=prev.toc_phys)
            else:
                merged.append(cur)
        for item in merged:
            if (
                raw_items
                and _BARE_CHAPTER_BADGE_RE.match(raw_items[-1][1].title)
                and item.page is not None
                and (raw_items[-1][1].page is None or raw_items[-1][1].page == item.page)
                and not _NEW_ENTRY_PREFIX_RE.match(item.title)
            ):
                prev_g, prev = raw_items[-1]
                raw_items[-1] = (
                    prev_g,
                    TocEntry(
                        level=prev.level,
                        title=f"{prev.title} {item.title}",
                        page=item.page,
                        toc_phys=prev.toc_phys,
                    ),
                )
            else:
                raw_items.append((group_idx, item))

    normalized: list[TocEntry] = []
    last_group = -1
    group_delta = 0
    seen_part = False

    for group_idx, item in raw_items:
        if group_idx != last_group:
            last_group = group_idx
            group_delta = 0

        chapter_level = 2 if seen_part else 1
        canonical: int | None = None
        if _PART_HEADING_RE.match(item.title):
            seen_part = True
            canonical = 1
        elif _CHAPTER_HEADING_RE.match(item.title):
            canonical = chapter_level
        elif _SUB4_RE.match(item.title):
            canonical = chapter_level + 3
        elif _SUB3_RE.match(item.title):
            canonical = chapter_level + 2
        elif _SUB2_RE.match(item.title):
            canonical = chapter_level + 1
        elif _CHAPTER_TAIL_RE.match(item.title):
            canonical = chapter_level + 1

        if canonical is not None:
            group_delta = canonical - item.level
            final_level = canonical
        else:
            final_level = max(1, item.level + group_delta)
        normalized.append(TocEntry(level=final_level, title=item.title, page=item.page, toc_phys=item.toc_phys))

    return normalized


def clean_and_dedup_entries(entries: list[TocEntry]) -> list[TocEntry]:
    cleaned: list[TocEntry] = []
    for entry in entries:
        if _TOC_HEADER_NOISE_RE.match(entry.title.strip()):
            continue
        if cleaned:
            prev = cleaned[-1]
            if re.sub(r"\s+", "", prev.title).casefold() == re.sub(r"\s+", "", entry.title).casefold():
                if prev.page == entry.page:
                    continue
                if prev.page is None and entry.page is not None:
                    cleaned[-1] = entry
                    continue
                if prev.page is not None and entry.page is None:
                    continue
        cleaned.append(entry)
    return cleaned


def fold_brief_toc_if_present(toc_items: list[tuple[int, str, int]]) -> list[tuple[int, str, int]]:
    n = len(toc_items)
    if n < 24:
        return toc_items
    max_page = max((p for _lvl, _t, p in toc_items if p > 0), default=0)
    if max_page < 40:
        return toc_items
    max_prefix = min(40, n // 3)
    best_split: int | None = None
    for idx in range(4, max_prefix + 1):
        prev_page = toc_items[idx - 1][2]
        cur_page = toc_items[idx][2]
        prefix_max = max(p for _l, _t, p in toc_items[:idx])
        if prev_page >= int(max_page * 0.55) and prefix_max >= int(max_page * 0.60) and 1 <= cur_page <= 15:
            if (n - idx) >= max(20, int(idx * 2.2)):
                best_split = idx
                break
    if best_split is None:
        return toc_items
    brief = toc_items[:best_split]
    detailed = toc_items[best_split:]
    first_page = brief[0][2] if brief else 1
    folded: list[tuple[int, str, int]] = [(1, "简要目录", first_page)]
    for lvl, title, page in brief:
        folded.append((max(2, lvl + 1), title, page))
    folded.extend(detailed)
    return folded


def recognize_slices_concurrent(
    slice_specs: list[tuple[Path, int, int]],
    call_llm: Callable[[str, str, list[Path]], str],
    *,
    max_attempts: int = 3,
    max_workers: int = 32,
    timer: StageTimer | None = None,
) -> tuple[list[tuple[int, str, int]], dict[str, Any]]:
    """Run high-concurrency S1 slice extraction + deterministic Approach-A normalization."""
    if not slice_specs:
        raise RuntimeError("目录长图切片结果为空")

    def _stage(name: str):
        return timer.stage(name) if timer is not None else nullcontext()

    def _recognize_slice(slice_idx: int, slice_path: Path, first_page: int, last_page: int) -> tuple[int, int, int, list[TocEntry]]:
        last_error: Exception | None = None
        for attempt in range(1, max(1, max_attempts) + 1):
            try:
                raw = call_llm(
                    f"目录切片识别-物理页{first_page}-{last_page}-片{slice_idx}-尝试{attempt}",
                    S1_PROMPT,
                    [slice_path],
                )
                return slice_idx, first_page, last_page, parse_toc_entries_json(raw, toc_phys=first_page)
            except Exception as exc:
                last_error = exc
                if attempt < max(1, max_attempts):
                    time.sleep(min(2 ** (attempt - 1), 4))
        raise RuntimeError(
            f"物理页 {first_page}-{last_page} 切片 {slice_idx} 连续识别失败 {max_attempts} 次"
        ) from last_error

    raw_results: list[tuple[int, int, int, list[TocEntry]]] = []
    with _stage("s1_extract"):
        with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(slice_specs))), thread_name_prefix="toc-slice") as pool:
            futures = {
                pool.submit(_recognize_slice, idx, slice_path, fp, lp): idx
                for idx, (slice_path, fp, lp) in enumerate(slice_specs, 1)
            }
            for future in as_completed(futures):
                raw_results.append(future.result())

    raw_results.sort(key=lambda item: item[0])
    ordered_groups = [(fp, lp, entries) for _idx, fp, lp, entries in raw_results if entries]
    if not ordered_groups:
        raise RuntimeError("所有目录页的识别结果均为空")

    with _stage("pre_normalize"):
        normalized = clean_and_dedup_entries(pre_normalize_entries(ordered_groups))

    items, phys_pages = resolve_missing_pages_with_phys(normalized)
    return items, {"status": "SIMPLE_SLICES", "summary": "", "toc_phys_pages": phys_pages}


def map_simple_toc_items(
    parsed: list[tuple[int, str, int]],
    offset: int,
    total_pages: int,
) -> list[tuple[int, str, int]]:
    """Direct single-offset mapping for standard single-volume PDFs."""
    mapped: list[tuple[int, str, int]] = []
    for lvl, title, printed in parsed:
        phys = int(printed) + int(offset)
        mapped.append((lvl, title, phys if 1 <= phys <= total_pages else 0))
    return mapped
