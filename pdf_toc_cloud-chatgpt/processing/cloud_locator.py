from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import re
from typing import Any

try:
    import pymupdf as fitz
except ImportError:
    import fitz  # type: ignore[no-redef]
from PIL import Image, ImageDraw, ImageFont

from ..core.models import PageSpan, extract_physical_gaps, analyze_span_gaps, merge_page_spans
from ..processing.llm_client import parse_json_object

BANDS = "ABCDE"
LEARN_PROMPT = (
    "每格顶部蓝条标有格号 #1、#2…，请严格按格号读取整页书影中本页实际印刷的阿拉伯数字页码。外侧标尺从上至下分为 A、B、C、D、E 五段，"
    "按页码中心高度确定所在段。忽略公式、年份、章节号及目录条目引用的数字。禁止推算。"
    "独立判断每页是否为正经的书籍章节目录：仅当该页按章节顺序列出标题且目标页码整体递增（含简目与目录续页）时第三项才填 true；"
    "封面、扉页、版权页、前言/序言、正文、习题、插图/表格目录、符号表、参考文献、按字母/拼音/笔画排列的术语或人名索引、单条带多个页码的索引等非正经目录页一律填 false。"
    "目录页也要保留其自身印刷页码。"
    '仅返回 JSON 对象，键为 "pages"，值为按格号 "1".."N" 映射的对象，每格严格三项 [正整数,"区域字母",是否目录的布尔值]，'
    '例如 {"pages": {"1": [null,null,true], "2": [23,"E",false]}}。无法确认页码时前两项填 null，第三项仍须判断。'
)
READ_PROMPT = (
    "每格顶部蓝条标有格号 #1、#2…，请严格按格号读取该格实际印刷的阿拉伯数字页码。格内灰线分隔同页不同区域。"
    "忽略公式、年份、章节号、罗马数字及目录条目引用的数字。禁止推算，严禁错位顺延。"
    '仅返回 JSON 对象，键为 "pages"，值为按格号 "1".."N" 映射的对象，每格为一个正整数或 null，例如 {"pages": {"1": null, "2": 4}}。'
)

TOC_SAMPLE_PROMPT = (
    "从左到右、从上到下逐格判断每页是否为正经的书籍【章节详细目录】：仅当该页按章节顺序排列、目标页码整体递增（若有简目与详目，选详目）时填 true；"
    "封面、扉页、版权页、前言/序言、正文、习题、插图/表格目录、符号表、参考文献、按字母/拼音/笔画排序的术语或人名索引、单条带多个页码的索引等非正经目录页一律填 false。\n"
    '严格返回 JSON：{"toc": [true/false, ...]}，数组长度必须等于本图格数。'
)

GRID_TOC_RANGE_PROMPT = (
    "每张拼图包含书中任意位置的候选页面缩略图，每格顶部红底标签“P = N”为真实 PDF 物理页码。\n"
    "请逐张检查全部拼图，仅找出真正的【章节详细目录】物理页码起止范围（按章节顺序、页码递增；若有简目与详目，选详目；"
    "严格排除按字母/拼音排列的术语索引、单条带多个页码的索引、符号表、参考文献、扉页、版权页、序言、习题及正文）。\n"
    '严格返回 JSON：{"found": true, "ranges": [[起始物理页整数, 结束物理页整数]]}；'
    '若拼图中没有真正的章节目录，必须直接返回 {"found": false, "ranges": []}。'
)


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

    doc = fitz.open(pdf_path)
    try:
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
    finally:
        doc.close()
    return sheets


def _coerce_page_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val if 1 <= val <= 20000 else None
    if isinstance(val, float) and val.is_integer():
        n = int(val)
        return n if 1 <= n <= 20000 else None
    if isinstance(val, str) and val.strip().isdigit():
        n = int(val.strip())
        return n if 1 <= n <= 20000 else None
    return None


def _nearby_bands(page: int, locations: dict[int, str]) -> str:
    # Learn locally so a change of layout does not affect the entire book.
    left = max((p for p in locations if p < page), default=None)
    right = min((p for p in locations if p > page), default=None)
    return "".join(sorted({locations[p] for p in (left, right) if p is not None}))


def _anchor_tile(page, bands: str, learn: bool) -> Image.Image:
    scale = min(1152 / page.rect.width, 2200 / page.rect.height)
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), colorspace=fitz.csRGB, alpha=False)
    image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    w, h = image.size
    if learn:
        tile = Image.new("RGB", (w + 128, h), "white")
        tile.paste(image, (64, 0))
        draw = ImageDraw.Draw(tile)
        try:
            font = ImageFont.load_default(size=38)
        except TypeError:
            font = ImageFont.load_default()
        for i, letter in enumerate(BANDS):
            top, bottom = i*h//5, (i+1)*h//5
            for x in (0, w+64):
                draw.rectangle((x, top, x+63, bottom-1), fill=("#174768", "#226e78")[i%2])
                draw.text((x+32, (top+bottom)//2), letter, font=font, anchor="mm", fill="white")
        return tile
    if not bands:
        return image
    # Keep the entire width, including alternating left/right folios.
    intervals = []
    for band in bands:
        i = BANDS.index(band)
        a, b = max(0, round(h*(i/5-.03))), min(h, round(h*((i+1)/5+.03)))
        if intervals and a <= intervals[-1][1]:
            intervals[-1] = (intervals[-1][0], b)
        else:
            intervals.append((a, b))
    tile = Image.new("RGB", (w, sum(b-a for a,b in intervals)+6*(len(intervals)-1)), "#cccccc")
    y = 0
    for a,b in intervals:
        tile.paste(image.crop((0,a,w,b)), (0,y))
        y += b-a+6
    return tile


def _probe_pages_batch(pdf_path, pages, out_dir, call_llm, *, stage_label, round_tag,
                       learn: bool, locations: dict[int, str], toc_marks: set[int],
                       max_workers: int = 8) -> dict[int, int | None]:
    jobs = []
    with fitz.open(pdf_path) as doc:
        pos = 0
        pending = None
        while pos < len(pages):
            chunk, tiles = [], []
            while pos < len(pages) and len(chunk) < (2 if learn else 6):
                p = pages[pos]
                tile = pending or _anchor_tile(doc[p-1], _nearby_bands(p, locations), learn)
                pending = None
                if not learn and tiles and sum(t.height+18 for t in tiles)+tile.height > 2600:
                    pending = tile
                    break
                chunk.append(p)
                tiles.append(tile)
                pos += 1
            try:
                slot_font = ImageFont.load_default(size=28)
            except TypeError:
                slot_font = ImageFont.load_default()
            banner_h = 40
            labeled_tiles = []
            for slot_idx, tile in enumerate(tiles, 1):
                labeled = Image.new("RGB", (tile.width, tile.height + banner_h), "white")
                draw = ImageDraw.Draw(labeled)
                draw.rectangle((0, 0, tile.width, banner_h), fill="#1752aa")
                draw.text((14, 6), f"#{slot_idx}", fill="white", font=slot_font)
                labeled.paste(tile, (0, banner_h))
                labeled_tiles.append(labeled)

            width = max(t.width for t in labeled_tiles)
            height = max(t.height for t in labeled_tiles)
            size = ((sum(t.width for t in labeled_tiles)+18*(len(labeled_tiles)-1), height) if learn else
                    (width, sum(t.height for t in labeled_tiles)+18*(len(labeled_tiles)-1)))
            canvas = Image.new("RGB", size, "#1752aa")
            offset = 0
            for tile in labeled_tiles:
                canvas.paste(tile, (offset, 0) if learn else (0, offset))
                offset += (tile.width if learn else tile.height)+18
            path = out_dir / f"anchor_{round_tag}_b{len(jobs)+1:02d}.jpg"
            canvas.save(path, quality=95, subsampling=0)
            jobs.append((len(jobs)+1, chunk, path))

    def read(job):
        idx, chunk, path = job
        prompt = (LEARN_PROMPT if learn else READ_PROMPT) + f" 本图共 {len(chunk)} 格（#1 到 #{len(chunk)}），必须逐格对应，不得遗漏或错位。"
        raw = call_llm(f"{stage_label}-批{idx}", prompt, [path])
        raw_pages = parse_json_object(raw).get("pages")
        if isinstance(raw_pages, dict):
            values = []
            for slot_i in range(1, len(chunk) + 1):
                k1, k2 = str(slot_i), f"#{slot_i}"
                if k1 in raw_pages:
                    values.append(raw_pages[k1])
                elif k2 in raw_pages:
                    values.append(raw_pages[k2])
                else:
                    raise ValueError(f"锚点缺少格号 #{slot_i}: {path.name}")
        elif isinstance(raw_pages, list) and len(raw_pages) == len(chunk):
            values = raw_pages
        else:
            raise ValueError(f"锚点返回数量不匹配: {path.name}")
        result = []
        for physical, value in zip(chunk, values):
            band = None
            is_toc = False
            if learn:
                if not isinstance(value, list) or len(value) != 3 or type(value[2]) is not bool:
                    raise ValueError(f"首轮需要页码、区域及目录布尔标记: {path.name}")
                value, band, is_toc = value
                if isinstance(band, str):
                    band = band.strip().upper()
                if band not in tuple(BANDS):
                    band = None
            if value is not None and _coerce_page_int(value) is None:
                raise ValueError(f"无效的印刷页码: {path.name}")
            result.append((physical, _coerce_page_int(value), band, is_toc))
        return result

    results = {}
    with ThreadPoolExecutor(max_workers=max(1, min(8, max_workers, len(jobs))), thread_name_prefix="anchor-probe") as pool:
        for batch in pool.map(read, jobs):
            for physical, printed, band, is_toc in batch:
                if is_toc:
                    toc_marks.add(physical)
                results[physical] = printed
                if printed is not None and band:
                    locations[physical] = band
    return results


def _initial_probe_pages(total_pages: int) -> list[int]:
    if total_pages <= 6:
        return list(range(1, total_pages + 1))
    if total_pages < 20:
        mid = max(4, min(total_pages - 3, total_pages // 2))
        return sorted({max(1, mid - 3), mid, min(total_pages, mid + 3)})
    probe_count = max(4, min(20, math.ceil(total_pages / 100)))
    lo = max(2, int(total_pages * 0.08))
    hi = max(lo, total_pages - 2)
    if probe_count == 1 or lo == hi:
        return [lo]
    step = (hi - lo) / (probe_count - 1)
    return sorted({max(1, min(total_pages, int(round(lo + i * step)))) for i in range(probe_count)})


def _assemble_spans_from_observations(
    obs: dict[int, int | None],
    total_pages: int,
    *,
    bridge_none: bool = True,
) -> list[PageSpan]:
    """Build linear spans from observations, bridging unnumbered chapter-opening pages (None) and isolated wrong-integer outliers."""
    points = sorted((p, v) for p, v in obs.items() if 1 <= p <= total_pages)
    raw_spans = [
        PageSpan(a, b, x, y)
        for (a, x), (b, y) in zip(points, points[1:])
        if isinstance(x, int) and isinstance(y, int) and b - a == y - x
    ]
    if bridge_none:
        # Bridge across None (e.g. chapter-opening pages without running headers) when flanking integers share the exact same offset.
        int_points = [(p, v) for p, v in points if isinstance(v, int)]
        for (a, x), (b, y) in zip(int_points, int_points[1:]):
            if b - a == y - x:
                raw_spans.append(PageSpan(a, b, x, y))
    # Bridge a single isolated wrong-integer OCR outlier only when its offset is already confirmed by adjacent pairs.
    confirmed_offsets = {s.offset for s in raw_spans}
    for i in range(1, len(points) - 1):
        a, x = points[i - 1]
        m, mv = points[i]
        b, y = points[i + 1]
        if (
            isinstance(x, int)
            and isinstance(y, int)
            and isinstance(mv, int)
            and b - a == y - x
            and (a - x) in confirmed_offsets
            and mv != x + (m - a)
        ):
            raw_spans.append(PageSpan(a, b, x, y))
    return merge_page_spans(raw_spans)


def _refinement_pages(obs: dict[int, int | None], total: int, max_step: int | None) -> list[int]:
    # Linear intervals merge immediately (unless caller explicitly sets max_step).
    # For non-linear gaps, jump directly to theoretical page-1 boundaries first, then fan-out split.
    pending = {1, total} - obs.keys()
    points = sorted(obs)
    non_linear_gaps: list[tuple[int, int]] = []

    for a, b in zip(points, points[1:]):
        width = b - a
        if width <= 1:
            continue
        x, y = obs[a], obs[b]
        linear = isinstance(x, int) and isinstance(y, int) and y - x == width
        if linear and (max_step is None or width <= max_step):
            continue
        non_linear_gaps.append((a, b))
        if x is None and y is None and width <= (min(8, max_step) if max_step is not None else 8):
            continue
        parts = width if width <= 6 else (min(width, 8) if width > 12 else 5)
        pending.update(a + round(width * k / parts) for k in range(1, parts))

    # Theoretical page-1 jump: pin down exact body start (t1) and the page right before it (t1 - 1).
    for p, printed in obs.items():
        if not isinstance(printed, int) or printed <= 1:
            continue
        t1 = p - printed + 1
        if not (1 <= t1 <= total):
            continue
        if any(a < t1 < b for a, b in non_linear_gaps):
            pending.add(t1)
            if t1 > 1:
                pending.add(t1 - 1)

    return sorted(pending - obs.keys())


def build_cloud_page_map(
    pdf_path: Path,
    total_pages: int,
    out_dir: Path,
    call_llm: Callable[[str, str, list[Path]], str],
    *,
    logger: Callable[[str], None] | None = None,
    max_step: int | None = None,
    max_rounds: int = 4,
    max_workers: int = 32,
    should_stop: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Refine non-linear intervals with theoretical page-1 jumps within max_rounds."""
    if max_step is not None and max_step < 1:
        raise ValueError("max_step must be positive")
    if total_pages < 1:
        raise ValueError("PDF 没有页面")
    out_dir.mkdir(parents=True, exist_ok=True)
    obs: dict[int, int | None] = {}
    locations: dict[int, str] = {}
    toc_marks: set[int] = set()
    toc_checked_pages: set[int] = set()
    pages = sorted({1, total_pages, *_initial_probe_pages(total_pages)})
    rnd = 0
    while pages:
        for start in range(0, len(pages), 24):
            if should_stop and should_stop():
                raise RuntimeError("用户请求停止")
            chunk = pages[start:start + 24]
            result = _probe_pages_batch(
                pdf_path, chunk, out_dir, call_llm,
                stage_label="全书锚点初探" if not rnd else f"页码多叉细化-第{rnd}轮",
                round_tag=f"r{rnd}_{start}", learn=rnd == 0, locations=locations, toc_marks=toc_marks,
                max_workers=max_workers,
            )
            if set(result) != set(chunk):
                raise ValueError("页码探测返回不完整")
            obs.update(result)
            if rnd == 0:
                toc_checked_pages.update(chunk)
        if rnd == 0:
            if logger:
                logger(f"[页码位置] 首轮有效标尺 {len(locations)}/{len(obs)}，区域 {sorted(set(locations.values())) or '未确定，使用整页'}")
            if max_step is None and not any(isinstance(v, int) for v in obs.values()):
                raise RuntimeError("全书首轮抽样均无印刷阿拉伯页码，暂不支持无页码电子书")
        rnd += 1
        if max_step is None and rnd >= max(1, max_rounds):
            break
        pages = _refinement_pages(obs, total_pages, max_step)

    spans = _assemble_spans_from_observations(obs, total_pages, bridge_none=(max_step is None))
    gaps = extract_physical_gaps(spans, total_pages)
    # Prune trailing span and trailing gaps BEFORE unlearned-span recheck.
    last_span_end = spans[-1].phys_end if spans else total_pages
    candidate_gaps = [g for g in gaps if g[0] <= last_span_end]
    candidate_spans = spans[:-1] if len(spans) >= 2 else spans

    unlearned_spans = [
        s for s in candidate_spans
        if not any(s.phys_start <= p <= s.phys_end for p in toc_checked_pages)
    ]
    if unlearned_spans:
        recheck_pages: list[int] = []
        for s in unlearned_spans:
            mid = (s.phys_start + s.phys_end) // 2
            unprobed = [p for p in range(s.phys_start, s.phys_end + 1) if p not in obs]
            pick = min(unprobed, key=lambda p: abs(p - mid)) if unprobed else mid
            recheck_pages.append(pick)
        recheck_pages = sorted(set(recheck_pages))
        for start in range(0, len(recheck_pages), 24):
            if should_stop and should_stop():
                raise RuntimeError("用户请求停止")
            chunk = recheck_pages[start:start + 24]
            result = _probe_pages_batch(
                pdf_path, chunk, out_dir, call_llm,
                stage_label="未检区间目录复核",
                round_tag=f"toc_{start}", learn=True, locations=locations, toc_marks=toc_marks,
                max_workers=max_workers,
            )
            if set(result) != set(chunk):
                raise ValueError("未检区间目录复核返回不完整")
            toc_checked_pages.update(chunk)
            for p, v in result.items():
                obs.setdefault(p, v)

    tagged = []
    for s in candidate_spans:
        checked_in_s = [p for p in toc_checked_pages if s.phys_start <= p <= s.phys_end]
        marked_in_s = [p for p in checked_in_s if p in toc_marks]
        if marked_in_s and len(marked_in_s) * 2 > len(checked_in_s):
            tagged.append([s.phys_start, s.phys_end])
    candidates = merge_ranges([*candidate_gaps, *tagged])
    if logger:
        logger(f"[目录候选] 标记页={sorted(toc_marks)}，标记区间={tagged}，空洞={gaps}，候选={candidates}")
        logger(f"[页码骨架] {rnd}轮，抽查{len(obs)}页，线性块{len(spans)}，空洞{len(gaps)}")
    return {
        "mode": "interval_probes",
        "total_pages": total_pages,
        "max_step": max_step,
        "anchor_bands": {str(p): v for p, v in locations.items()},
        "observed_count": len(obs),
        "observations": {str(p): obs[p] for p in sorted(obs)},
        "spans": [s.to_pair() for s in spans],
        "gaps": analyze_span_gaps(spans, total_pages),
        "physical_gaps": [list(g) for g in gaps],
        "toc_marks": sorted(toc_marks),
        "tagged_spans": tagged,
        "toc_candidates": candidates,
    }


def merge_ranges(ranges) -> list[list[int]]:
    """Combine adjacent and overlapping inclusive ranges for one grid pass."""
    merged = []
    for start, end in sorted((a, b) for a, b in ranges):
        if merged and start <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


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


def _sample_gap_points(start: int, end: int) -> list[int]:
    length = end - start + 1
    if length <= 2:
        return list(range(start, end + 1))
    step = 2 if length <= 24 else (3 if length <= 48 else max(4, min(8, length // 12)))
    return sorted({start, end, *range(start, end + 1, step)})


def _render_sample_collages(
    pdf_path: Path,
    pages: list[int],
    out_dir: Path,
    *,
    cols: int = 2,
    rows: int = 2,
    tile_width: int = 520,
    jpeg_quality: int = 82,
) -> list[tuple[list[int], Path]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if not pages:
        return []
    per_sheet = max(1, cols * rows)
    pad = 10
    batches: list[tuple[list[int], Path]] = []

    with fitz.open(pdf_path) as doc:
        for i in range(0, len(pages), per_sheet):
            chunk = [p for p in pages[i : i + per_sheet] if 1 <= p <= doc.page_count]
            if not chunk:
                continue
            tiles: list[Image.Image] = []
            max_h = 100
            for phys in chunk:
                page = doc.load_page(phys - 1)
                zoom = tile_width / max(1.0, float(page.rect.width))
                pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
                if pix.n > 3:
                    pix = fitz.Pixmap(fitz.csRGB, pix)
                im = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                max_h = max(max_h, im.height)
                tiles.append(im)

            actual_cols = min(cols, len(tiles))
            actual_rows = (len(tiles) + actual_cols - 1) // actual_cols
            canvas = Image.new(
                "RGB",
                (actual_cols * tile_width + (actual_cols + 1) * pad, actual_rows * max_h + (actual_rows + 1) * pad),
                (230, 234, 240),
            )
            for idx, im in enumerate(tiles):
                r, c = divmod(idx, actual_cols)
                canvas.paste(im, (pad + c * (tile_width + pad), pad + r * (max_h + pad)))
            out_path = out_dir / f"toc_sample_{len(batches) + 1:02d}.jpg"
            canvas.save(out_path, format="JPEG", quality=jpeg_quality, optimize=True)
            batches.append((chunk, out_path))
    return batches


def locate_toc_pages_across_gaps(
    pdf_path: Path,
    gaps: list[tuple[int, int]],
    out_dir: Path,
    call_llm: Callable[[str, str, list[Path]], str],
    *,
    max_pages_per_call: int = 45,
    max_workers: int = 32,
) -> tuple[list[int], list[list[int]]]:
    """One-round interpolated sampling across candidate intervals; keep full-hit and half-hit sub-intervals (with infill fallback if round 1 misses a 1-page TOC)."""
    valid_gaps = [(g_start, g_end) for g_start, g_end in gaps if g_end >= g_start]
    gap_samples: list[list[int]] = []
    all_pages_set: set[int] = set()
    for g_start, g_end in valid_gaps:
        pts = _sample_gap_points(g_start, g_end)
        gap_samples.append(pts)
        all_pages_set.update(pts)

    if not all_pages_set:
        raise RuntimeError("没有可扫描的目录候选区间")

    def _run_sample_round(pages_to_eval: list[int], tag: str) -> dict[int, bool]:
        batches = _render_sample_collages(pdf_path, pages_to_eval, out_dir)
        if not batches:
            return {}

        def _eval_batch(item: tuple[int, list[int], Path]) -> list[tuple[int, bool]]:
            idx, chunk, path = item
            prompt = TOC_SAMPLE_PROMPT + f" 本图共 {len(chunk)} 格。"
            reply = call_llm(f"{tag}-批{idx}", prompt, [path])
            flags = parse_json_object(reply).get("toc")
            if not isinstance(flags, list) or len(flags) != len(chunk):
                raise ValueError(f"目录抽样返回数量不匹配: {path.name}")
            return [(p, bool(f)) for p, f in zip(chunk, flags)]

        out: dict[int, bool] = {}
        indexed = [(i, chunk, path) for i, (chunk, path) in enumerate(batches, 1)]
        if len(indexed) == 1:
            for p, flag in _eval_batch(indexed[0]):
                out[p] = flag
        else:
            with ThreadPoolExecutor(
                max_workers=max(1, min(8, max_workers, len(indexed))),
                thread_name_prefix="toc-sample",
            ) as pool:
                for pairs in pool.map(_eval_batch, indexed):
                    for p, flag in pairs:
                        out[p] = flag
        return out

    def _bracket_hits(samples: list[list[int]], flags: dict[int, bool]) -> list[tuple[int, int]]:
        ranges_out: list[tuple[int, int]] = []
        for pts in samples:
            if len(pts) == 1:
                if flags.get(pts[0]):
                    ranges_out.append((pts[0], pts[0]))
                continue
            for a, b in zip(pts, pts[1:]):
                ta = flags.get(a, False)
                tb = flags.get(b, False)
                if ta and tb:
                    ranges_out.append((a, b))
                elif ta and not tb:
                    ranges_out.append((a, b - 1))
                elif not ta and tb:
                    ranges_out.append((a + 1, b))
        return ranges_out

    is_toc = _run_sample_round(sorted(all_pages_set), "目录抽样定位")
    kept = _bracket_hits(gap_samples, is_toc)

    # Fallback infill round if round 1 found zero hits (e.g. a 1-page TOC landed between step=2 probes).
    if not kept:
        infill_pages: set[int] = set()
        denser_samples: list[list[int]] = []
        for (g_start, g_end), pts in zip(valid_gaps, gap_samples):
            extra: list[int] = []
            if g_end - g_start + 1 <= 24:
                extra = [p for p in range(g_start, g_end + 1) if p not in is_toc]
            else:
                for a, b in zip(pts, pts[1:]):
                    if b - a > 1:
                        mid = (a + b) // 2
                        if mid not in is_toc:
                            extra.append(mid)
            infill_pages.update(extra)
            denser_samples.append(sorted(set(pts) | set(extra)))
        if infill_pages:
            is_toc.update(_run_sample_round(sorted(infill_pages), "目录抽样加密兜底"))
            kept = _bracket_hits(denser_samples, is_toc)

    if not kept:
        raise RuntimeError("所有候选区间中均未定位到有效目录页")

    merged_ranges = merge_ranges(kept)
    toc_pages = sorted({p for s, e in merged_ranges for p in range(s, e + 1)})
    return toc_pages, merged_ranges


def _split_two_column_if_needed(rgb: Image.Image) -> list[Image.Image]:
    """Split a two-column TOC page into [left, right] strips if a clear center gutter exists."""
    W, H = rgb.size
    if W < 200 or H < 200:
        return [rgb]
    w_s = min(240, W)
    h_s = max(1, round(H * (w_s / W)))
    gray = rgb.convert("L").resize((w_s, h_s), Image.Resampling.BILINEAR)
    pixels = list(gray.getdata())

    r_top = int(0.15 * h_s)
    body_rows = max(1, h_s - r_top)
    c_lo = int(0.46 * w_s)
    c_hi = int(0.54 * w_s)
    col_dark = [0] * w_s
    for r in range(r_top, h_s):
        row_start = r * w_s
        for c in range(w_s):
            if pixels[row_start + c] < 230:
                col_dark[c] += 1

    left_ink = sum(col_dark[:c_lo]) / max(1, c_lo * body_rows)
    right_ink = sum(col_dark[c_hi:]) / max(1, (w_s - c_hi) * body_rows)
    if left_ink <= 0.015 or right_ink <= 0.015:
        return [rgb]

    best_gutter: tuple[int, int] | None = None
    cur_start: int | None = None
    for c in range(c_lo, c_hi + 1):
        is_empty = (col_dark[c] / body_rows) < 0.01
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
    min_slice_height: int = 420,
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

    n_slices = min(max(1, target_slices), max(1, total_h // max(1, min_slice_height)))
    if n_slices <= 1:
        out_path = out_dir / "slice_001.jpg"
        canvas.save(out_path, format="JPEG", quality=jpeg_quality, optimize=True)
        return [(out_path, strip_spans[0][2], strip_spans[-1][2])]

    w_s = min(200, canvas_w)
    h_s = max(1, round(total_h * (w_s / canvas_w)))
    gray = canvas.convert("L").resize((w_s, h_s), Image.Resampling.BILINEAR)
    pixels = list(gray.getdata())
    row_dark = [0] * h_s
    for r in range(h_s):
        row_start = r * w_s
        cnt = 0
        for c in range(w_s):
            if pixels[row_start + c] < 230:
                cnt += 1
        row_dark[r] = cnt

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
            cy_s = (best_run[0] + best_run[1]) / 2.0
            cy = max(lo_y, min(hi_y, round(cy_s / scale_y)))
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


def stitch_and_split_toc_images(
    image_paths: list[Path],
    out_dir: Path,
    *,
    target_slices: int = 32,
    min_slice_height: int = 420,
    jpeg_quality: int = 85,
) -> list[tuple[Path, int, int]]:
    pages: list[tuple[int, Image.Image]] = []
    for p in image_paths:
        m = re.search(r"(\d+)$", p.stem)
        page_num = int(m.group(1)) if m else 1
        with Image.open(p) as im:
            pages.append((page_num, im.convert("RGB").copy()))
    return stitch_and_split_toc_pages(
        pages,
        out_dir,
        target_slices=target_slices,
        min_slice_height=min_slice_height,
        jpeg_quality=jpeg_quality,
    )
