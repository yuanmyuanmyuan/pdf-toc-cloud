from __future__ import annotations

from collections.abc import Callable
import json
from pathlib import Path
import re
from typing import Any

try:
    import pymupdf as fitz
except ImportError:
    import fitz  # type: ignore[no-redef]
from PIL import Image, ImageDraw, ImageFont

from pdf_toc_cloud.llm_client import (
    DEFAULT_MID_PAGE_ANCHOR_PROMPT,
    extract_mid_page_anchor_map,
    infer_mid_printed_page,
)
from pdf_toc_cloud.pdf_normalizer import normalized_scale

GRID_TOC_RANGE_PROMPT = """你将收到若干张拼图（图1、图2……），每张拼图按从左到右、从上到下的顺序排列了同一本 PDF 正文之前的页面缩略图。
每张缩略图顶部都有高对比度的红底白字横幅“P = <物理页码>”，标明该页真实的 PDF 物理页码。

请你逐张检查【每一张拼图】（特别是最后一张拼图，因为详细目录往往跨越两张拼图直到正文前一页才结束），找出真正的【详细目录】的起始物理页码和结束物理页码：
1) 【区分简目与详细目录】不少教材前面先有 1～2 页“简目（Brief Contents，仅列篇/章大标题，行距稀少、无小节）”，紧接着才是多页密密麻麻的“详细目录（Contents，包含 1.1 / 1.1.1 或具体小节条目）”。如果同时存在简目与详目，起始页必须选【详细目录】的第 1 页，不要选简目页、只有“目录”二字的扉页、版权页或序言正文！
2) 【逐张看完整】详细目录常常从前一张拼图延续到下一张拼图（甚至到最后一张拼图的末尾几页）。必须确认最后一张拼图上是否仍有详细目录，不要在某张拼图末尾就提前截断！结束页是【详细目录】连续结束的最后一页物理页码（不要把后面的正文、前言正文或空白页算进去）。
3) 严格读取缩略图顶部红底标签“P = N”里的数字 N，不要填成印刷页码或格子序号！
4) 请先用严格不超过 30 字的一行极简标出每张拼图上属于详细目录的 `P = N` 范围（禁止多余解释或括号备注，格式如：`图1:无; 图2:P=12~18; 图3:P=19~23`），然后紧接着输出如下标签（不要输出代码围栏）：
<TOC_START_PAGE>
<起始物理页码整数>
</TOC_START_PAGE>
<TOC_END_PAGE>
<结束物理页码整数>
</TOC_END_PAGE>""".strip()

_START_TAG_RE = re.compile(r"<TOC_START_PAGE>\s*(\d+)", re.I)
_END_TAG_RE = re.compile(r"<TOC_END_PAGE>\s*(\d+)", re.I)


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
                label = f"P = {phys}"
                draw.text((12, 6), label, fill=(255, 255, 255), font=font)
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


def _parse_four_anchor_pages(raw: str) -> dict[str, int | None]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw or "").strip(), flags=re.I | re.S).strip()
    m = re.search(r"\{[\s\S]*\}", cleaned)
    if m:
        try:
            data = json.loads(m.group(0))
            if isinstance(data, dict):
                out: dict[str, int | None] = {}
                for k in ("P1", "P2", "P3", "P4"):
                    v = data.get(k)
                    out[k] = int(v) if isinstance(v, (int, float)) or (isinstance(v, str) and v.strip().isdigit()) else None
                return out
        except Exception:
            pass
    out = {}
    for k in ("P1", "P2", "P3", "P4"):
        mk = re.search(fr"\b{k}\b\s*[:：=]\s*(\d+|null|none)", cleaned, re.I)
        out[k] = int(mk.group(1)) if mk and mk.group(1).isdigit() else None
    return out


def build_cloud_page_map(
    pdf_path: Path,
    total_pages: int,
    out_dir: Path,
    call_llm: Callable[[str, str, list[Path]], str],
    *,
    logger: Callable[[str], None] | None = None,
) -> tuple[Path, int, int]:
    """Infer body offset & check multivolume/reverse-order safety gates using 1 VLM call."""
    out_dir.mkdir(parents=True, exist_ok=True)
    mid_physical = max(4, min(total_pages - 3, total_pages // 2))

    if total_pages >= 20:
        p1 = max(2, int(total_pages * 0.25))
        p2 = max(p1 + 2, mid_physical)
        p3 = min(total_pages - 2, p2 + 3)
        p4 = min(total_pages - 1, max(p3 + 2, int(total_pages * 0.75)))
        probe_pages = [p1, p2, p3, p4]
        anchor_images: list[Path] = []
        doc = fitz.open(pdf_path)
        try:
            for phys in probe_pages:
                p = out_dir / f"anchor_{phys:04d}.jpg"
                pg = doc.load_page(phys - 1)
                sc = normalized_scale(pg, 1400.0)
                pix = pg.get_pixmap(matrix=fitz.Matrix(sc, sc), alpha=False)
                if pix.n > 3:
                    pix = fitz.Pixmap(fitz.csRGB, pix)
                pix.save(p, jpg_quality=85)
                anchor_images.append(p)
        finally:
            doc.close()

        prompt = (
            "按图片顺序共有 4 页扫描书页（依次对应 P1, P2, P3, P4）。\n"
            "请只读取每页边缘（页眉或页脚）印刷的阿拉伯页码整数；若某页确实没有印刷页码，返回 null。\n"
            '严格只输出一个 JSON 对象，例如：{"P1": 42, "P2": 108, "P3": 111, "P4": 195}'
        )
        reply = call_llm("全书前后锚点与安全检测", prompt, anchor_images)
        parsed = _parse_four_anchor_pages(reply)
        v1, v2, v3, v4 = parsed.get("P1"), parsed.get("P2"), parsed.get("P3"), parsed.get("P4")

        if v1 is not None and v4 is not None and v4 < v1 and v2 is not None and v3 is not None and v3 < v2:
            raise RuntimeError("入口预检拦截: 检测到页码倒序，暂不支持倒序排版书籍")

        if v1 is not None and v4 is not None:
            off1 = p1 - v1
            off4 = p4 - v4
            if v4 <= v1 or abs(off4 - off1) >= 20:
                raise RuntimeError(
                    f"入口预检拦截: 检测到疑似多册合订本 (前段offset={off1}, 后段offset={off4})，cloud 版暂不支持多册，请改用 pdf-toc-ultra"
                )

        valid_pairs = [(p, v) for p, v in zip(probe_pages, (v1, v2, v3, v4)) if v is not None]
        if not valid_pairs:
            raise RuntimeError("入口预检拦截: 未能从全书前后锚点页识别出有效印刷页码")

        offsets = [p - v for p, v in valid_pairs]
        if len(offsets) >= 2 and (max(offsets) - min(offsets)) >= 20:
            raise RuntimeError(
                f"入口预检拦截: 检测到疑似多册合订本或大段缺页 (offsets={offsets})，cloud 版暂不支持多册，请改用 pdf-toc-ultra"
            )

        if v2 is not None and v3 is not None and (v3 - v2) == (p3 - p2):
            offset = p2 - v2
            mid_printed = v2
            mid_physical = p2
        else:
            sorted_offs = sorted(offsets)
            offset = sorted_offs[len(sorted_offs) // 2]
            mid_physical = p2
            mid_printed = mid_physical - offset
    else:
        anchor_images = []
        doc = fitz.open(pdf_path)
        try:
            for phys in (mid_physical - 3, mid_physical, mid_physical + 3):
                p = out_dir / f"mid_anchor_{phys:04d}.jpg"
                pg = doc.load_page(phys - 1)
                sc = normalized_scale(pg, 1400.0)
                pix = pg.get_pixmap(matrix=fitz.Matrix(sc, sc), alpha=False)
                if pix.n > 3:
                    pix = fitz.Pixmap(fitz.csRGB, pix)
                pix.save(p, jpg_quality=85)
                anchor_images.append(p)
        finally:
            doc.close()

        anchor_reply = call_llm("中间页页码锚点识别", DEFAULT_MID_PAGE_ANCHOR_PROMPT, anchor_images)
        anchor_map = extract_mid_page_anchor_map(anchor_reply)
        mid_printed = infer_mid_printed_page(anchor_map)
        offset = mid_physical - mid_printed

    if mid_printed > mid_physical:
        body_start = min(total_pages, max(2, min(40, total_pages // 5)))
        if logger:
            logger(f"[正文] 检测到续卷(offset={offset})，使用前段扫描上界={body_start}")
    else:
        body_start = max(1, min(total_pages, mid_physical - mid_printed + 1))
        if body_start > 60:
            raise RuntimeError(f"入口预检拦截: 正文首页异常靠后 (body_start={body_start} > 60)，疑似多册或非标准单册，已中止")

    page_map: dict[str, Any] = {
        "mode": "cloud_mid_anchor",
        "total_pages": total_pages,
        "body_start_physical_page": body_start,
        "offset": offset,
        "anchor_physical_page": mid_physical,
        "anchor_printed_page": mid_printed,
        "missing_pages": [],
        "segments": [
            {
                "physical_start": body_start,
                "physical_end": total_pages,
                "printed_start": body_start - offset,
                "printed_end": total_pages - offset,
                "offset": offset,
            }
        ],
    }
    page_map_path = out_dir / "page_map.json"
    page_map_path.write_text(json.dumps(page_map, ensure_ascii=False, indent=2), encoding="utf-8")
    if logger:
        logger(f"[云端页码映射] 中间锚点: 物理页 {mid_physical} -> 印刷页 {mid_printed}, offset={offset}, body_start={body_start}")
    return page_map_path, body_start, offset


def locate_toc_range_via_grid(
    pdf_path: Path,
    body_start_physical: int | None,
    out_dir: Path,
    call_llm: Callable[[str, str, list[Path]], str],
    *,
    max_front_pages: int = 45,
    total_pages: int = 0,
    resolve_body_start: Callable[[], int] | None = None,
) -> tuple[int, int, str]:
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
    m_start = _START_TAG_RE.search(reply or "")
    m_end = _END_TAG_RE.search(reply or "")
    if not m_start or not m_end:
        raise RuntimeError(f"云端网格定位未返回有效起止页码标签: {reply[:300]}")
    toc_start = int(m_start.group(1))
    toc_end = int(m_end.group(1))
    if 1 <= toc_start < body_start_physical <= toc_end:
        toc_end = body_start_physical - 1
    if not (1 <= toc_start <= toc_end < body_start_physical):
        raise RuntimeError(
            f"云端网格定位起止页码越界: start={toc_start}, end={toc_end}, body_start={body_start_physical}"
        )
    if 0 < (body_start_physical - 1) - toc_end <= 2:
        toc_end = body_start_physical - 1
    return toc_start, toc_end, reply


def smart_split_toc_image(
    img_path: Path,
    out_dir: Path,
    *,
    jpeg_quality: int = 85,
) -> list[Path]:
    """Split a dense TOC image into 2 clean halves (vertical gutter or horizontal whitespace), or return [img_path]."""
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        W, H = rgb.size
        if W < 200 or H < 200:
            return [img_path]
            return [img_path]

        w_s = min(240, W)
        h_s = max(1, round(H * (w_s / W)))
        gray = rgb.convert("L").resize((w_s, h_s), Image.Resampling.BILINEAR)
        pixels = list(gray.getdata())

        row_dark = [0] * h_s
        total_dark = 0
        for r in range(h_s):
            row_start = r * w_s
            cnt = 0
            for c in range(w_s):
                if pixels[row_start + c] < 230:
                    cnt += 1
            row_dark[r] = cnt
            total_dark += cnt

        if total_dark / max(1, w_s * h_s) < 0.015:
            return [img_path]
            return [img_path]

        out_dir.mkdir(parents=True, exist_ok=True)
        stem = img_path.stem

        # 1. Two-column check (ignore top 15% header)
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
        if left_ink > 0.015 and right_ink > 0.015:
            best_gutter: tuple[int, int] | None = None
            cur_start: int | None = None
            for c in range(c_lo, c_hi + 1):
                is_empty = c < c_hi + 1 and (col_dark[c] / body_rows) < 0.01
                if c <= c_hi and is_empty:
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
            if best_gutter is not None:
                cx_s = (best_gutter[0] + best_gutter[1]) / 2.0
                cx = max(20, min(W - 20, round(cx_s * (W / w_s))))
                p1 = out_dir / f"{stem}_p1.jpg"
                p2 = out_dir / f"{stem}_p2.jpg"
                rgb.crop((0, 0, min(W, cx + 6), H)).save(p1, format="JPEG", quality=jpeg_quality, optimize=True)
                rgb.crop((max(0, cx - 6), 0, W, H)).save(p2, format="JPEG", quality=jpeg_quality, optimize=True)
                return [p1, p2]

        # 2. Single-column horizontal whitespace split in [0.35*h_s, 0.65*h_s]
        r_lo = int(0.35 * h_s)
        r_hi = int(0.65 * h_s)
        mid_r = 0.5 * h_s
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
            best_run = max(runs, key=lambda rg: (rg[1] - rg[0], -abs((rg[0] + rg[1]) / 2.0 - mid_r)))
            cy_s = (best_run[0] + best_run[1]) / 2.0
            cy = max(20, min(H - 20, round(cy_s * (H / h_s))))
            p1 = out_dir / f"{stem}_p1.jpg"
            p2 = out_dir / f"{stem}_p2.jpg"
            rgb.crop((0, 0, W, min(H, cy + 4))).save(p1, format="JPEG", quality=jpeg_quality, optimize=True)
            rgb.crop((0, max(0, cy - 4), W, H)).save(p2, format="JPEG", quality=jpeg_quality, optimize=True)
            return [p1, p2]

    return [img_path]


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


def stitch_and_split_toc_images(
    image_paths: list[Path],
    out_dir: Path,
    *,
    target_slices: int = 32,
    min_slice_height: int = 420,
    jpeg_quality: int = 85,
) -> list[tuple[Path, int, int]]:
    """Stitch ordered TOC pages vertically (splitting 2-column pages first) and cut into <= target_slices whitespace-safe slices."""
    if not image_paths:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)

    strips: list[tuple[Image.Image, int]] = []
    for p in image_paths:
        m = re.search(r"(\d+)$", p.stem)
        page_num = int(m.group(1)) if m else 1
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            for part in _split_two_column_if_needed(rgb):
                strips.append((part.copy(), page_num))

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
