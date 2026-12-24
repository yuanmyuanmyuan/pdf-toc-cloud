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

from pdf_toc_cloud.core.models import PageSpan, analyze_span_gaps, merge_page_spans
from pdf_toc_cloud.entry.pdf_normalizer import normalized_scale
from pdf_toc_cloud.processing.llm_client import parse_json_object

ANCHOR_PAGES_PROMPT = (
    "图中按从左到右、从上到下排列了若干格，每格顶部红底标签“P = N”为物理页码，下方为该页的页眉与页脚裁剪拼接。\n"
    "请按格子顺序读取每格中印刷的阿拉伯页码整数（不要把红底标签里的物理页码 N 或章节号当作印刷页码）；若某格无印刷页码填 null。\n"
    '严格返回 JSON：{"pages": [整数或null, ...]}'
)

GRID_TOC_RANGE_PROMPT = (
    "每张拼图包含正文之前的页面缩略图，每格顶部红底标签“P = N”为真实 PDF 物理页码。\n"
    "请逐张检查全部拼图，找出真正的【详细目录】物理页码起止范围（若有简目与详目，选详目；不含扉页/版权/序言/正文）。\n"
    '严格返回 JSON：{"found": true, "ranges": [[起始物理页整数, 结束物理页整数]]}；'
    '若未找到目录返回 {"found": false, "ranges": []}。'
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


def parse_anchor_pages(raw: str, expected_count: int) -> list[int | None]:
    data = parse_json_object(raw)
    pages = data.get("pages")
    if isinstance(pages, list):
        out = [_coerce_page_int(v) for v in pages[:expected_count]]
        while len(out) < expected_count:
            out.append(None)
        return out
    # Backward-tolerant fallback for {"P1": ..., "P2": ...}
    return [_coerce_page_int(data.get(f"P{i}")) for i in range(1, expected_count + 1)]


def _extract_adaptive_edge_strip(rgb: Image.Image, target_width: int = 760) -> Image.Image:
    """Use dark-pixel row distribution to adaptively crop header + footer bands (trimming blank margins & body)."""
    W, H = rgb.size
    if W < 60 or H < 80:
        return rgb

    w_s = min(120, W)
    h_s = max(20, round(H * (w_s / W)))
    gray = rgb.convert("L").resize((w_s, h_s), Image.Resampling.BILINEAR)
    raw = gray.tobytes()
    row_dark = [0.0] * h_s
    for r in range(h_s):
        row_off = r * w_s
        cnt = sum(1 for b in raw[row_off : row_off + w_s] if b < 230)
        row_dark[r] = cnt / w_s

    ink_rows = [r for r, v in enumerate(row_dark) if v >= 0.004]
    if not ink_rows:
        top_ink, bot_ink = 0, h_s - 1
    else:
        top_ink, bot_ink = ink_rows[0], ink_rows[-1]

    content_h = max(1, bot_ink - top_ink + 1)
    pad_s = max(2, round(h_s * 0.015))

    # Top header band: scan down from top_ink for the first whitespace gap separating header from body
    top_search_lo = min(h_s - 1, top_ink + max(2, round(content_h * 0.025)))
    top_search_hi = min(h_s - 1, top_ink + max(6, round(content_h * 0.22)))
    top_cut_s = min(h_s - 1, top_ink + max(5, round(content_h * 0.14)))
    gap_run = 0
    for r in range(top_search_lo, top_search_hi + 1):
        if row_dark[r] < 0.008:
            gap_run += 1
            if gap_run >= 2:
                top_cut_s = r
                break
        else:
            gap_run = 0

    # Bottom footer band: scan up from bot_ink for the first whitespace gap separating footer from body
    bot_search_hi = max(0, bot_ink - max(2, round(content_h * 0.025)))
    bot_search_lo = max(0, bot_ink - max(6, round(content_h * 0.22)))
    bot_cut_s = max(0, bot_ink - max(5, round(content_h * 0.14)))
    gap_run = 0
    for r in range(bot_search_hi, bot_search_lo - 1, -1):
        if row_dark[r] < 0.008:
            gap_run += 1
            if gap_run >= 2:
                bot_cut_s = r
                break
        else:
            gap_run = 0

    scale_y = H / h_s
    t_y0 = max(0, round((top_ink - pad_s) * scale_y))
    t_y1 = min(H, max(t_y0 + 24, round((top_cut_s + pad_s) * scale_y)))
    b_y0 = max(0, round((bot_cut_s - pad_s) * scale_y))
    b_y1 = min(H, max(b_y0 + 24, round((bot_ink + pad_s) * scale_y)))

    top_crop = rgb.crop((0, t_y0, W, t_y1))
    bot_crop = rgb.crop((0, b_y0, W, b_y1))

    if W != target_width:
        top_crop = top_crop.resize((target_width, max(16, round(top_crop.height * (target_width / W)))), Image.Resampling.LANCZOS)
        bot_crop = bot_crop.resize((target_width, max(16, round(bot_crop.height * (target_width / W)))), Image.Resampling.LANCZOS)

    div_h = 6
    combined = Image.new("RGB", (target_width, top_crop.height + div_h + bot_crop.height), (255, 255, 255))
    combined.paste(top_crop, (0, 0))
    draw = ImageDraw.Draw(combined)
    draw.rectangle((0, top_crop.height, target_width, top_crop.height + div_h), fill=(210, 210, 210))
    combined.paste(bot_crop, (0, top_crop.height + div_h))
    return combined


def _render_anchor_collage(
    doc: fitz.Document,
    chunk: list[int],
    out_path: Path,
    *,
    tile_width: int = 760,
    cols: int = 2,
    jpeg_quality: int = 82,
) -> Path:
    banner_h = 38
    pad = 8
    try:
        font = ImageFont.load_default(size=24)
    except TypeError:
        font = ImageFont.load_default()

    tiles: list[Image.Image] = []
    max_tile_h = 80
    for phys in chunk:
        pg = doc.load_page(phys - 1)
        sc = normalized_scale(pg, 1400.0)
        pix = pg.get_pixmap(matrix=fitz.Matrix(sc, sc), alpha=False)
        if pix.n > 3:
            pix = fitz.Pixmap(fitz.csRGB, pix)
        rgb = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        strip = _extract_adaptive_edge_strip(rgb, target_width=tile_width)
        tile = Image.new("RGB", (tile_width, strip.height + banner_h), (255, 255, 255))
        draw = ImageDraw.Draw(tile)
        draw.rectangle((0, 0, tile_width, banner_h), fill=(204, 0, 0))
        draw.text((12, 5), f"P = {phys}", fill=(255, 255, 255), font=font)
        tile.paste(strip, (0, banner_h))
        max_tile_h = max(max_tile_h, tile.height)
        tiles.append(tile)

    actual_cols = min(cols, max(1, len(tiles)))
    actual_rows = (len(tiles) + actual_cols - 1) // actual_cols
    canvas_w = actual_cols * tile_width + (actual_cols + 1) * pad
    canvas_h = actual_rows * max_tile_h + (actual_rows + 1) * pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (235, 235, 235))
    for i, tile in enumerate(tiles):
        r, c = divmod(i, actual_cols)
        x = pad + c * (tile_width + pad)
        y = pad + r * (max_tile_h + pad)
        canvas.paste(tile, (x, y))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=jpeg_quality, optimize=True)
    return out_path


def _probe_pages_batch(
    pdf_path: Path,
    pages: list[int],
    out_dir: Path,
    call_llm: Callable[[str, str, list[Path]], str],
    *,
    stage_label: str = "锚点页码识别",
    batch_size: int = 6,
    round_tag: str = "r0",
) -> dict[int, int | None]:
    """Render adaptive header/footer collages (up to 6 pages per collage) and query VLM in parallel."""
    ordered = sorted(set(pages))
    if not ordered:
        return {}

    valid_chunks: list[tuple[int, list[int], Path]] = []
    doc = fitz.open(pdf_path)
    try:
        in_range = [p for p in ordered if 1 <= p <= doc.page_count]
        chunks = [in_range[i : i + batch_size] for i in range(0, len(in_range), batch_size)]
        for idx, ch in enumerate(chunks, 1):
            collage_path = out_dir / f"anchor_{round_tag}_b{idx:02d}.jpg"
            _render_anchor_collage(doc, ch, collage_path)
            valid_chunks.append((idx, ch, collage_path))
    finally:
        doc.close()

    def _run_chunk(idx: int, chunk: list[int], collage_path: Path) -> dict[int, int | None]:
        label = stage_label if len(valid_chunks) == 1 else f"{stage_label}-批{idx}"
        prompt = f"{ANCHOR_PAGES_PROMPT}\n本图共 {len(chunk)} 格，物理页顺序为：{chunk}"
        reply = call_llm(label, prompt, [collage_path])
        vals = parse_anchor_pages(reply, len(chunk))
        return dict(zip(chunk, vals))

    results: dict[int, int | None] = {}
    if len(valid_chunks) <= 1:
        for idx, ch, cp in valid_chunks:
            results.update(_run_chunk(idx, ch, cp))
    else:
        with ThreadPoolExecutor(max_workers=len(valid_chunks), thread_name_prefix="anchor-probe") as pool:
            futs = [pool.submit(_run_chunk, idx, ch, cp) for idx, ch, cp in valid_chunks]
            for fut in futs:
                results.update(fut.result())
    return results


def _initial_probe_pages(total_pages: int) -> list[int]:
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
) -> list[PageSpan]:
    """Build merged linear PageSpans strictly from >= 2-point confirmed linear observation pairs."""
    del total_pages
    valid = sorted((p, v) for p, v in obs.items() if v is not None)
    if not valid:
        return []

    raw_spans: list[PageSpan] = []
    for (p1, v1), (p2, v2) in zip(valid, valid[1:]):
        if (p2 - p1) == (v2 - v1):
            has_none_between = any(obs[p] is None for p in obs if p1 < p < p2)
            if not has_none_between:
                raw_spans.append(PageSpan(p1, p2, v1, v2))

    return merge_page_spans(raw_spans)


def build_cloud_page_map(
    pdf_path: Path,
    total_pages: int,
    out_dir: Path,
    call_llm: Callable[[str, str, list[Path]], str],
    *,
    logger: Callable[[str], None] | None = None,
    max_rounds: int = 3,
) -> tuple[dict[str, Any], int, int]:
    """Build multi-span cloud page_map via adaptive sparse probing (ceil(N/100)) + 5-ary parallel bisection."""
    out_dir.mkdir(parents=True, exist_ok=True)
    initial_pages = _initial_probe_pages(total_pages)
    obs = _probe_pages_batch(pdf_path, initial_pages, out_dir, call_llm, stage_label="全书锚点初探", round_tag="r0")

    valid_pairs = sorted((p, v) for p, v in obs.items() if v is not None)
    if not valid_pairs:
        raise RuntimeError("入口预检拦截: 未能从全书锚点页识别出有效印刷页码")

    # Reverse-order safety gate
    if len(valid_pairs) >= 3 and all(valid_pairs[i][1] < valid_pairs[i - 1][1] for i in range(1, len(valid_pairs))):
        raise RuntimeError("入口预检拦截: 检测到页码倒序，暂不支持倒序排版书籍")

    unique_offsets = {p - v for p, v in valid_pairs}
    min_vp, max_vp = valid_pairs[0][0], valid_pairs[-1][0]
    has_interior_none = any(obs[p] is None for p in obs if min_vp < p < max_vp)

    # Fast path: single consistent offset across all initial probes -> 1 round done!
    if len(unique_offsets) == 1 and not has_interior_none:
        offset = next(iter(unique_offsets))
        if offset < 0:
            body_start = min(total_pages, max(2, min(40, total_pages // 5)))
            if logger:
                logger(f"[正文] 检测到续卷(offset={offset})，使用前段扫描上界={body_start}")
        else:
            body_start = max(1, min(total_pages, offset + 1))
        span = PageSpan(
            phys_start=body_start,
            phys_end=total_pages,
            printed_start=body_start - offset,
            printed_end=total_pages - offset,
        )
        spans = [span]
    else:
        # K-ary (5-ary) parallel bisection + direct theoretical-start jump + early convergence (<= 12 pages)
        for rnd in range(1, max(1, max_rounds) + 1):
            sorted_phys = sorted(obs.keys())
            candidates: list[tuple[int, int]] = []
            seen_cand: set[int] = set()

            def _add_cand(priority: int, page_no: int) -> None:
                if 1 <= page_no <= total_pages and page_no not in obs and page_no not in seen_cand:
                    seen_cand.add(page_no)
                    candidates.append((priority, page_no))

            # Verify leftmost span's theoretical page 1 so front gap is exact without guessing
            first_p = sorted_phys[0]
            if obs[first_p] is not None:
                first_guess = first_p - int(obs[first_p]) + 1
                if 1 <= first_guess < first_p:
                    _add_cand(2000, first_guess)

            for p_l, p_r in zip(sorted_phys, sorted_phys[1:]):
                width = p_r - p_l
                if width <= 1:
                    continue
                v_l, v_r = obs[p_l], obs[p_r]
                if v_l is not None and v_r is not None and (p_r - p_l) == (v_r - v_l):
                    continue
                # Direct theoretical-start jump pins new volume's page 1 in 1 step
                if v_r is not None:
                    guess = p_r - v_r + 1
                    if p_l < guess < p_r:
                        _add_cand(width + 2000, guess)
                        if p_l < guess - 1:
                            _add_cand(width + 1999, guess - 1)
                # 5-ary split (4 interior probes) for wide gaps, 3-ary (2 probes) for medium gaps, midpoint for small gaps
                splits = 4 if width > 30 else (2 if width > 4 else 1)
                for k in range(1, splits + 1):
                    pt = p_l + round(width * k / (splits + 1))
                    if p_l < pt < p_r:
                        _add_cand(width, pt)

            if not candidates:
                break
            candidates.sort(key=lambda item: item[0], reverse=True)
            batch_pages = sorted(p for _w, p in candidates[:24])
            new_obs = _probe_pages_batch(
                pdf_path,
                batch_pages,
                out_dir,
                call_llm,
                stage_label=f"页码多叉细化-第{rnd}轮",
                round_tag=f"r{rnd}",
            )
            obs.update(new_obs)

        spans = _assemble_spans_from_observations(obs, total_pages)
        if not spans:
            raise RuntimeError("入口预检拦截: 未能建立有效线性页码区间")
        body_start = spans[0].phys_start
        offset = spans[0].offset

    gaps = analyze_span_gaps(spans, total_pages)
    page_map: dict[str, Any] = {
        "mode": "cloud_adaptive_bisect",
        "total_pages": total_pages,
        "body_start_physical_page": body_start,
        "offset": offset,
        "observed_count": len(obs),
        "spans": [s.to_pair() for s in spans],
        "gaps": gaps,
    }
    if logger:
        logger(
            f"[云端页码映射] 观测={len(obs)}页, 线性区间={len(spans)}段, "
            f"首段offset={offset}, body_start={body_start}"
        )
    return page_map, body_start, offset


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


def locate_toc_range_via_grid(
    pdf_path: Path,
    body_start_physical: int | None,
    out_dir: Path,
    call_llm: Callable[[str, str, list[Path]], str],
    *,
    max_front_pages: int = 45,
    total_pages: int = 0,
    resolve_body_start: Callable[[], int] | None = None,
) -> tuple[int, int, dict[str, Any]]:
    """Locate Detailed Contents [start, end] physical pages via 3x3 labeled thumbnail grids."""
    if body_start_physical is not None:
        upper = max(1, min(body_start_physical - 1, max_front_pages))
    else:
        upper = max(1, min(total_pages if total_pages > 0 else max_front_pages, max_front_pages))
    front_pages = list(range(1, upper + 1))
    sheets = render_page_grid_sheets(
        pdf_path,
        front_pages,
        out_dir,
        prefix="toc_grid",
        cols=3,
        rows=3,
        tile_width=440,
        jpeg_quality=80,
    )
    if not sheets:
        raise RuntimeError("正文之前没有可渲染的页面")
    reply = call_llm("云端网格拼图目录范围定位", GRID_TOC_RANGE_PROMPT, sheets)
    if body_start_physical is None:
        body_start_physical = resolve_body_start() if resolve_body_start is not None else (upper + 1)

    found, ranges = parse_grid_toc_range(reply)
    if not found or not ranges:
        raise RuntimeError(f"云端网格定位未找到有效目录范围: {reply[:300]}")

    toc_start = min(s for s, _e in ranges)
    toc_end = max(e for _s, e in ranges)
    if 1 <= toc_start < body_start_physical <= toc_end:
        toc_end = body_start_physical - 1
    if not (1 <= toc_start <= toc_end < body_start_physical):
        raise RuntimeError(
            f"云端网格定位起止页码越界: start={toc_start}, end={toc_end}, body_start={body_start_physical}"
        )
    if 0 < (body_start_physical - 1) - toc_end <= 2:
        toc_end = body_start_physical - 1
    return toc_start, toc_end, {"found": True, "ranges": [[toc_start, toc_end]]}


def locate_toc_pages_across_gaps(
    pdf_path: Path,
    gaps: list[tuple[int, int]],
    out_dir: Path,
    call_llm: Callable[[str, str, list[Path]], str],
    *,
    max_pages_per_call: int = 45,
) -> tuple[list[int], list[list[int]]]:
    """Scan all non-body physical gaps in parallel via 3x3 labeled grids and return sorted TOC pages."""
    chunks: list[tuple[int, int, int]] = []  # (chunk_start, chunk_end, gap_end)
    for g_start, g_end in gaps:
        if g_end < g_start:
            continue
        cur = g_start
        while cur <= g_end:
            c_end = min(g_end, cur + max(9, max_pages_per_call) - 1)
            chunks.append((cur, c_end, g_end))
            cur = c_end + 1

    if not chunks:
        raise RuntimeError("没有可扫描的非正文空洞页面")

    def _scan_chunk(idx: int, c_start: int, c_end: int, gap_end: int) -> list[tuple[int, int]]:
        pages = list(range(c_start, c_end + 1))
        sheets = render_page_grid_sheets(
            pdf_path,
            pages,
            out_dir,
            prefix=f"toc_grid_g{idx:02d}",
            cols=3,
            rows=3,
            tile_width=440,
            jpeg_quality=80,
        )
        if not sheets:
            return []
        reply = call_llm(f"云端网格目录定位-空洞{c_start}-{c_end}", GRID_TOC_RANGE_PROMPT, sheets)
        found, ranges = parse_grid_toc_range(reply)
        if not found or not ranges:
            return []
        valid: list[tuple[int, int]] = []
        for s, e in ranges:
            if e < c_start or s > c_end:
                continue
            cs = max(c_start, s)
            ce = min(c_end, e)
            if ce == c_end and 0 < (gap_end - ce) <= 2:
                ce = gap_end
            elif c_end == gap_end and 0 < (gap_end - ce) <= 2:
                ce = gap_end
            valid.append((cs, ce))
        return valid

    all_ranges: list[tuple[int, int]] = []
    if len(chunks) == 1:
        c_start, c_end, gap_end = chunks[0]
        all_ranges.extend(_scan_chunk(1, c_start, c_end, gap_end))
    else:
        with ThreadPoolExecutor(max_workers=len(chunks), thread_name_prefix="grid-gap") as pool:
            futs = [
                pool.submit(_scan_chunk, idx, c_start, c_end, gap_end)
                for idx, (c_start, c_end, gap_end) in enumerate(chunks, 1)
            ]
            for fut in futs:
                all_ranges.extend(fut.result())

    if not all_ranges:
        raise RuntimeError("所有非正文空洞中均未定位到有效目录页")

    all_ranges.sort()
    merged_ranges: list[list[int]] = []
    for s, e in all_ranges:
        if merged_ranges and s <= merged_ranges[-1][1] + 1:
            merged_ranges[-1][1] = max(merged_ranges[-1][1], e)
        else:
            merged_ranges.append([s, e])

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
