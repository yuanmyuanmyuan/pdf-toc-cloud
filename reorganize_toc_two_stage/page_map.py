from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

try:
    import pymupdf as fitz
except ImportError:
    import fitz  # type: ignore[no-redef]
import numpy as np


Logger = Callable[[str], None]
ShouldStop = Callable[[], bool]

PAGE_NO_TOKEN_RE = re.compile(r"(?<!\d)(\d{1,5})(?!\d)")
STRICT_PAGE_NO_RE = re.compile(r"^\s*(?:p\.?|page)?\s*[-.:]?\s*(\d{1,5})\s*[-.]?\s*$", re.I)
MAX_EXPECTED_PAGE_DELTA = 50

HORIZONTAL_PAGE_NO_CROP_REGIONS = [
    ("bottom_center", (0.25, 0.82, 0.75, 1.00), 4.0),
    ("bottom_left", (0.00, 0.80, 0.38, 1.00), 3.2),
    ("bottom_right", (0.62, 0.80, 1.00, 1.00), 3.2),
    ("top_center", (0.25, 0.00, 0.75, 0.18), 2.8),
    ("top_left", (0.00, 0.00, 0.40, 0.20), 2.4),
    ("top_right", (0.60, 0.00, 1.00, 0.20), 2.4),
    ("left_edge", (0.00, 0.18, 0.16, 0.82), 1.8),
    ("right_edge", (0.84, 0.18, 1.00, 0.82), 1.8),
]

VERTICAL_PAGE_NO_CROP_REGIONS = [
    ("right_edge", (0.78, 0.08, 1.00, 0.92), 4.2),
    ("left_edge", (0.00, 0.08, 0.22, 0.92), 4.0),
    ("top_right", (0.58, 0.00, 1.00, 0.26), 3.0),
    ("top_left", (0.00, 0.00, 0.42, 0.26), 2.8),
    ("bottom_right", (0.58, 0.74, 1.00, 1.00), 2.8),
    ("bottom_left", (0.00, 0.74, 0.42, 1.00), 2.6),
    ("top_center", (0.25, 0.00, 0.75, 0.18), 1.8),
    ("bottom_center", (0.25, 0.82, 0.75, 1.00), 1.8),
]


def _page_no_crop_regions(layout: str) -> list[tuple[str, tuple[float, float, float, float], float]]:
    return VERTICAL_PAGE_NO_CROP_REGIONS if layout == "vertical" else HORIZONTAL_PAGE_NO_CROP_REGIONS


def _ocr_array_entries(arr: np.ndarray, ocr) -> list[dict[str, Any]]:
    try:
        result = ocr.ocr(arr, cls=False)
    except TypeError:
        result = ocr.ocr(arr)
    if not result:
        return []

    first = result[0]
    entries: list[dict[str, Any]] = []
    if isinstance(first, dict):
        texts = first.get("rec_texts")
        scores = first.get("rec_scores")
        boxes = first.get("rec_boxes")
        if boxes is None:
            boxes = first.get("rec_polys")
        if texts is None:
            texts = []
        if scores is None:
            scores = []
        if boxes is None:
            boxes = []
        for i, text in enumerate(texts):
            box = boxes[i] if i < len(boxes) else None
            entries.append({
                "text": str(text).strip(),
                "score": float(scores[i]) if i < len(scores) else 1.0,
                "box": box,
            })
        return entries

    blocks = first if isinstance(first, list) else result
    for item in blocks:
        if item is None or len(item) < 2 or item[1] is None:
            continue
        text = str(item[1][0]).strip()
        score = float(item[1][1]) if len(item[1]) > 1 else 1.0
        entries.append({"text": text, "score": score, "box": item[0]})
    return entries


def _pixmap_to_array(pix: fitz.Pixmap) -> np.ndarray:
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 1:
        arr = np.repeat(arr, 3, axis=2)
    return arr


def _ocr_crop_entries(page: fitz.Page, ocr, region: tuple[float, float, float, float], scale: float) -> list[dict[str, Any]]:
    rect = page.rect
    x0, y0, x1, y1 = region
    clip = fitz.Rect(
        rect.x0 + rect.width * x0,
        rect.y0 + rect.height * y0,
        rect.x0 + rect.width * x1,
        rect.y0 + rect.height * y1,
    )
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=clip, alpha=False)
    return _ocr_array_entries(_pixmap_to_array(pix), ocr)


def recognize_printed_page_no(
    page: fitz.Page,
    *,
    ocr,
    scale: float,
    layout: str,
    expected_printed_page: int | None,
    max_printed_page: int,
) -> tuple[int | None, float, list[dict[str, Any]]]:
    candidates: list[dict[str, Any]] = []

    for region_name, region, region_weight in _page_no_crop_regions(layout):
        crop_scale = max(3.0, scale * 2.4)
        entries = _ocr_crop_entries(page, ocr=ocr, region=region, scale=crop_scale)
        for entry in entries:
            text = str(entry["text"]).strip()
            strict_match = STRICT_PAGE_NO_RE.match(text)
            if strict_match:
                tokens = [int(strict_match.group(1))]
                strict = True
            else:
                raw_tokens = [int(m.group(1)) for m in PAGE_NO_TOKEN_RE.finditer(text)]
                if expected_printed_page is None:
                    continue
                tokens = raw_tokens
                strict = False
            if not tokens:
                continue
            for value in tokens:
                if not (1 <= value <= max_printed_page):
                    continue
                expected_score = 0.0
                if expected_printed_page is not None:
                    delta = abs(value - expected_printed_page)
                    if delta > MAX_EXPECTED_PAGE_DELTA:
                        continue
                    expected_score = max(0.0, 5.0 - min(delta, MAX_EXPECTED_PAGE_DELTA) / 10.0)
                text_penalty = 0.0
                stripped = text
                if len(stripped) > 16:
                    text_penalty += 1.0
                if len(tokens) > 1:
                    text_penalty += 0.8
                if not strict:
                    text_penalty += 1.0
                score = region_weight + expected_score + min(float(entry.get("score", 1.0)), 1.0) - text_penalty
                candidates.append({
                    "printed_page": value,
                    "score": round(score, 4),
                    "text": stripped,
                    "region": region_name,
                    "ocr_score": round(float(entry.get("score", 1.0)), 4),
                    "strict": strict,
                    "expected": expected_printed_page,
                })

    if not candidates:
        return None, 0.0, []
    candidates.sort(key=lambda x: x["score"], reverse=True)
    best = candidates[0]
    return int(best["printed_page"]), float(best["score"]), candidates[:5]


def _fill_linear_candidates(
    observations: dict[int, int | None],
    max_printed_page: int,
) -> tuple[dict[int, list[int]], list[dict[str, int]]]:
    printed_candidates: dict[int, list[int]] = defaultdict(list)
    segments: list[dict[str, int]] = []
    known_points = sorted((p, n) for p, n in observations.items() if n is not None)

    for physical, printed in known_points:
        printed_candidates[printed].append(physical)

    for (left_physical, left_printed), (right_physical, right_printed) in zip(known_points, known_points[1:]):
        physical_span = right_physical - left_physical
        printed_span = right_printed - left_printed
        if physical_span <= 0 or physical_span != printed_span:
            continue
        for step in range(physical_span + 1):
            printed = left_printed + step
            if 1 <= printed <= max_printed_page:
                printed_candidates[printed].append(left_physical + step)
        segments.append({
            "from_physical": left_physical,
            "to_physical": right_physical,
            "from_printed": left_printed,
            "to_printed": right_printed,
            "offset": left_physical - left_printed,
        })
    return printed_candidates, segments


def _observe_page(
    doc: fitz.Document,
    *,
    physical_page: int,
    expected_printed_page: int | None,
    total_pages: int,
    ocr,
    scale: float,
    layout: str,
    observations: dict[int, int | None],
    candidates_by_physical: dict[str, list[dict[str, Any]]],
    logger: Logger | None,
    force_if_unknown: bool = False,
) -> None:
    if physical_page in observations and not (force_if_unknown and observations[physical_page] is None):
        return
    page = doc.load_page(physical_page - 1)
    max_printed_page = total_pages
    if expected_printed_page is not None:
        max_printed_page = max(max_printed_page, expected_printed_page + MAX_EXPECTED_PAGE_DELTA)
    printed, score, candidates = recognize_printed_page_no(
        page,
        ocr=ocr,
        scale=scale,
        layout=layout,
        expected_printed_page=expected_printed_page,
        max_printed_page=max_printed_page,
    )
    observations[physical_page] = printed
    candidates_by_physical[str(physical_page)] = candidates
    if logger:
        logger(f"[页码映射] 二分观测物理页 {physical_page}: 印刷页 {printed}, score={score:.2f}")


def _binary_observe_physical_pages(
    doc: fitz.Document,
    *,
    total_pages: int,
    ocr,
    scale: float,
    layout: str,
    observations: dict[int, int | None],
    candidates_by_physical: dict[str, list[dict[str, Any]]],
    logger: Logger | None,
    should_stop: ShouldStop | None,
    expected_for: Callable[[int], int | None],
    max_linear_span: int,
    force_unknown_with_expected: bool = False,
    ranges: list[tuple[int, int]] | None = None,
) -> None:
    raw_ranges = ranges or [(1, total_pages)]
    stack: list[tuple[int, int]] = []
    for left, right in raw_ranges:
        left = max(1, min(total_pages, int(left)))
        right = max(1, min(total_pages, int(right)))
        if left > right:
            left, right = right, left
        if left == right:
            _observe_page(
                doc,
                physical_page=left,
                expected_printed_page=expected_for(left),
                total_pages=total_pages,
                ocr=ocr,
                scale=scale,
                layout=layout,
                observations=observations,
                candidates_by_physical=candidates_by_physical,
                logger=logger,
                force_if_unknown=force_unknown_with_expected,
            )
            continue
        stack.append((left, right))
        for physical_page in (left, right):
            _observe_page(
                doc,
                physical_page=physical_page,
                expected_printed_page=expected_for(physical_page),
                total_pages=total_pages,
                ocr=ocr,
                scale=scale,
                layout=layout,
                observations=observations,
                candidates_by_physical=candidates_by_physical,
                logger=logger,
                force_if_unknown=force_unknown_with_expected,
            )

    while stack:
        if should_stop and should_stop():
            raise RuntimeError("用户请求停止")
        left, right = stack.pop()
        physical_span = right - left
        if physical_span <= 1:
            continue

        left_printed = observations.get(left)
        right_printed = observations.get(right)
        if left_printed is not None and right_printed is not None:
            printed_span = right_printed - left_printed
            if physical_span == printed_span:
                if logger:
                    logger(
                        f"[页码映射] 线性区间确认: 物理页 {left}-{right}, "
                        f"印刷页 {left_printed}-{right_printed}"
                    )
                continue

        mid = (left + right) // 2
        _observe_page(
            doc,
            physical_page=mid,
            expected_printed_page=expected_for(mid),
            total_pages=total_pages,
            ocr=ocr,
            scale=scale,
            layout=layout,
            observations=observations,
            candidates_by_physical=candidates_by_physical,
            logger=logger,
            force_if_unknown=force_unknown_with_expected,
        )
        stack.append((mid, right))
        stack.append((left, mid))


def _infer_body_start_from_observations(
    observations: dict[int, int | None],
    *,
    toc_start_physical_page: int,
    total_pages: int,
) -> int:
    votes: dict[int, int] = {}
    for physical, printed in observations.items():
        if printed is None or not (1 <= printed <= total_pages):
            continue
        inferred = physical - printed + 1
        if toc_start_physical_page <= inferred <= total_pages:
            weight = 4 if printed <= 10 else (2 if printed <= 50 else 1)
            votes[inferred] = votes.get(inferred, 0) + weight

    if not votes:
        raise RuntimeError("Paddle OCR未能从全局物理页观测中推断正文首页")
    best_offset, best_weight = max(votes.items(), key=lambda kv: (kv[1], -kv[0]))
    if best_weight < 2:
        raise RuntimeError("Paddle OCR页码观测过少，无法可靠推断正文首页")
    return best_offset


def _filter_consistent_observations(
    observations: dict[int, int | None],
    *,
    body_start_physical_page: int,
    default_offset: int,
    max_printed_page: int,
    total_pages: int,
    logger: Logger | None,
    pin_body_start: bool = True,
) -> dict[int, int | None]:
    filtered: dict[int, int | None] = {}
    for physical, printed in observations.items():
        if printed is None:
            filtered[physical] = None
            continue
        if physical < body_start_physical_page:
            filtered[physical] = None
            continue
        if not (1 <= printed <= max_printed_page):
            filtered[physical] = None
            continue
        offset_delta = abs((physical - printed) - default_offset)
        if offset_delta > MAX_EXPECTED_PAGE_DELTA:
            if logger:
                logger(
                    f"[页码映射] 丢弃不一致观测: 物理页 {physical} -> 印刷页 {printed}, "
                    f"offset_delta={offset_delta} > {MAX_EXPECTED_PAGE_DELTA}"
                )
            filtered[physical] = None
            continue
        filtered[physical] = printed
    if pin_body_start:
        filtered[body_start_physical_page] = 1
    return filtered


def _repair_front_pages_by_first_stable_triple(
    pages: dict[str, int | None],
    *,
    right_printed_page: int,
    total_pages: int,
    logger: Logger | None,
) -> dict[str, Any]:
    for printed in range(1, max(1, right_printed_page - 1)):
        p1 = pages.get(str(printed))
        p2 = pages.get(str(printed + 1))
        p3 = pages.get(str(printed + 2))
        if p1 is None or p2 is None or p3 is None:
            continue
        if p2 - p1 != 1 or p3 - p2 != 1:
            continue
        offset = p1 - printed
        if p2 - (printed + 1) != offset or p3 - (printed + 2) != offset:
            continue

        changed: list[dict[str, int | None]] = []
        for front_printed in range(1, printed):
            repaired_physical = front_printed + offset
            if not (1 <= repaired_physical <= total_pages):
                continue
            key = str(front_printed)
            old_physical = pages.get(key)
            if old_physical == repaired_physical:
                continue
            pages[key] = repaired_physical
            changed.append({
                "printed_page": front_printed,
                "old_physical_page": old_physical,
                "new_physical_page": repaired_physical,
            })

        repair = {
            "enabled": True,
            "stable_start_printed_page": printed,
            "stable_start_physical_page": p1,
            "offset": offset,
            "changed_count": len(changed),
            "changed": changed,
        }
        if logger:
            logger(
                f"[页码映射] 前段修整: 首个连续三页从印刷页 {printed} 开始, "
                f"offset={offset}, 修整前置页数={len(changed)}"
            )
        return repair

    if logger:
        logger("[页码映射] 前段修整: 未找到连续三页稳定映射，跳过")
    return {"enabled": False, "reason": "no_stable_triple"}


def build_page_map(
    *,
    pdf_path: Path,
    total_pages: int,
    toc_start_physical_page: int,
    ocr,
    scale: float,
    layout: str,
    out_dir: Path,
    logger: Logger | None = None,
    should_stop: ShouldStop | None = None,
    max_linear_span: int = 24,
    anchor_physical_page: int | None = None,
    anchor_printed_page: int | None = None,
) -> tuple[Path, int, int]:

    out_dir.mkdir(parents=True, exist_ok=True)
    page_map_path = out_dir / "page_map.json"
    report_path = out_dir / "page_map_report.md"
    observations: dict[int, int | None] = {}
    candidates_by_physical: dict[str, list[dict[str, Any]]] = {}
    ocr_info = getattr(ocr, "_codex_ocr_info", {})
    if logger:
        logger(
            "[OCR] page_map model="
            f"{ocr_info.get('ocr_version', 'unknown')}, "
            f"det={ocr_info.get('text_detection_model_name', 'unknown')}, "
            f"rec={ocr_info.get('text_recognition_model_name', 'unknown')}, "
            f"device={ocr_info.get('device', 'unknown')}, "
            f"lang={ocr_info.get('lang', 'unknown')}, layout={layout}, crop_regions={len(_page_no_crop_regions(layout))}"
        )

    doc = fitz.open(pdf_path)
    try:
        expected_offset: int | None = None
        pin_body_start = True
        if anchor_physical_page is not None and anchor_printed_page is not None:
            anchor_physical_page = max(1, min(total_pages, int(anchor_physical_page)))
            anchor_printed_page = max(1, int(anchor_printed_page))
            expected_offset = anchor_physical_page - anchor_printed_page
            inferred_body_start = expected_offset + 1
            continued_volume = (anchor_printed_page - anchor_physical_page) > 150
            body_start_physical_page = toc_start_physical_page if continued_volume else inferred_body_start
            if not continued_volume and not (toc_start_physical_page <= body_start_physical_page <= total_pages):
                raise RuntimeError(
                    f"中间锚点推断正文首页超出合理范围: physical={anchor_physical_page}, "
                    f"printed={anchor_printed_page}, body_start={body_start_physical_page}"
                )
            if continued_volume:
                bisect_ranges = [(toc_start_physical_page, total_pages)]
                pin_body_start = False
            else:
                offset = expected_offset
                left_start = max(1, offset)
                right_margin = min(5, max(1, anchor_printed_page // 10))
                right_end = min(total_pages, anchor_physical_page + anchor_printed_page - right_margin)
                bisect_ranges = [(left_start, anchor_physical_page), (anchor_physical_page, right_end)]
                observations[body_start_physical_page] = 1
            observations[anchor_physical_page] = anchor_printed_page
            if logger:
                logger(
                    f"[页码映射] 使用大模型中间锚点: 物理页 {anchor_physical_page} -> 印刷页 {anchor_printed_page}, "
                    f"正文首页={body_start_physical_page}, 二分区间={bisect_ranges}"
                )
        else:
            bisect_ranges = [(1, total_pages)]
            if logger:
                logger("[页码映射] 第一轮：基于全部物理页做二分OCR观测")
            _binary_observe_physical_pages(
                doc,
                total_pages=total_pages,
                ocr=ocr,
                scale=scale,
                layout=layout,
                observations=observations,
                candidates_by_physical=candidates_by_physical,
                logger=logger,
                should_stop=should_stop,
                expected_for=lambda _physical: None,
                max_linear_span=max_linear_span,
                ranges=bisect_ranges,
            )
            body_start_physical_page = _infer_body_start_from_observations(
                observations,
                toc_start_physical_page=toc_start_physical_page,
                total_pages=total_pages,
            )
            observations[body_start_physical_page] = 1

        if logger:
            logger(f"[页码映射] 推断正文首页: 物理页 {body_start_physical_page}")
            logger(f"[页码映射] 第二轮：带期望页码二分细化区间 {bisect_ranges}")
        _binary_observe_physical_pages(
            doc,
            total_pages=total_pages,
            ocr=ocr,
            scale=scale,
            layout=layout,
            observations=observations,
            candidates_by_physical=candidates_by_physical,
            logger=logger,
            should_stop=should_stop,
            expected_for=lambda physical: physical - expected_offset if expected_offset is not None else (
                physical - body_start_physical_page + 1 if physical >= body_start_physical_page else None
            ),
            max_linear_span=max_linear_span,
            force_unknown_with_expected=True,
            ranges=bisect_ranges,
        )
    finally:
        doc.close()

    default_offset = expected_offset if expected_offset is not None else body_start_physical_page - 1
    ocr_observed_page_count = len(candidates_by_physical)
    if logger:
        logger(f"[页码映射] PaddleOCR实际识别物理页数: {ocr_observed_page_count}")
    max_printed_page = max(total_pages, total_pages - default_offset)
    observations = _filter_consistent_observations(
        observations,
        body_start_physical_page=body_start_physical_page,
        default_offset=default_offset,
        max_printed_page=max_printed_page,
        total_pages=total_pages,
        logger=logger,
        pin_body_start=pin_body_start,
    )
    valid_body_points = [
        (physical, printed)
        for physical, printed in observations.items()
        if physical >= body_start_physical_page and printed is not None and printed >= 1
    ]
    if not valid_body_points:
        raise RuntimeError("Paddle OCR未能建立正文页码观测点")
    right_physical_page, right_printed_page = max(valid_body_points, key=lambda item: item[0])
    printed_candidates, segments = _fill_linear_candidates(observations, right_printed_page)
    pages: dict[str, int | None] = {}
    duplicates: dict[str, list[int]] = {}
    missing: list[int] = []

    for printed in range(1, right_printed_page + 1):
        candidates = sorted(set(printed_candidates.get(printed, [])))
        if not candidates:
            pages[str(printed)] = None
            missing.append(printed)
        else:
            pages[str(printed)] = candidates[0]
            if len(candidates) > 1:
                duplicates[str(printed)] = candidates

    front_repair = _repair_front_pages_by_first_stable_triple(
        pages,
        right_printed_page=right_printed_page,
        total_pages=total_pages,
        logger=logger,
    )
    missing = [printed for printed in range(1, right_printed_page + 1) if pages.get(str(printed)) is None]

    data = {
        "version": 4,
        "mode": "llm_mid_anchor_paddle_bisect_ranges"
        if anchor_physical_page is not None and anchor_printed_page is not None
        else "paddle_bisect_all_physical",
        "anchor_physical_page": anchor_physical_page,
        "anchor_printed_page": anchor_printed_page,
        "bisect_ranges": bisect_ranges,
        "body_start_physical_page": body_start_physical_page,
        "right_anchor_physical_page": right_physical_page,
        "right_anchor_printed_page": right_printed_page,
        "default_offset": default_offset,
        "max_printed_page": max_printed_page,
        "layout": layout,
        "max_linear_span": max_linear_span,
        "ocr_observed_page_count": ocr_observed_page_count,
        "front_repair": front_repair,
        "ocr": ocr_info,
        "pages": pages,
        "missing": missing,
    }
    page_map_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    write_page_map_report(
        report_path,
        data,
        observations=observations,
        candidates_by_physical=candidates_by_physical,
        duplicates=duplicates,
        segments=segments,
    )
    return page_map_path, body_start_physical_page, default_offset


def write_page_map_report(
    path: Path,
    data: dict,
    *,
    observations: dict[int, int | None],
    candidates_by_physical: dict[str, list[dict[str, Any]]],
    duplicates: dict[str, list[int]],
    segments: list[dict[str, int]],
) -> None:
    ocr_info = data.get("ocr") or {}
    layout_names = {"horizontal": "横排", "vertical": "竖排"}
    mode_names = {
        "llm_mid_anchor_paddle_bisect_ranges": "大模型中间页锚点 + PaddleOCR二分区间",
        "paddle_bisect_all_physical": "PaddleOCR全物理页二分观测",
    }
    region_names = {
        "bottom_center": "底部中央",
        "bottom_left": "左下",
        "bottom_right": "右下",
        "top_center": "顶部中央",
        "top_left": "左上",
        "top_right": "右上",
        "left_edge": "左侧边缘",
        "right_edge": "右侧边缘",
    }
    front_repair = data.get("front_repair") or {}
    if front_repair.get("enabled"):
        front_repair_text = (
            f"已启用，稳定起始印刷页={front_repair.get('stable_start_printed_page')}，"
            f"稳定起始物理页={front_repair.get('stable_start_physical_page')}，"
            f"偏移量={front_repair.get('offset')}，修整数量={front_repair.get('changed_count')}"
        )
    else:
        front_repair_text = f"未启用，原因={front_repair.get('reason', '无')}"
    layout = str(data.get("layout") or "horizontal")
    lines = [
        "# 页码映射报告",
        "",
        f"- 建立方式: {mode_names.get(str(data.get('mode')), data.get('mode'))}",
        f"- 版式: {layout_names.get(layout, layout)}",
        f"- 默认偏移量: {data.get('default_offset')}",
        f"- 正文起始物理页: {data.get('body_start_physical_page')}",
        f"- 右侧锚点: 物理页={data.get('right_anchor_physical_page')}，印刷页={data.get('right_anchor_printed_page')}",
        f"- OCR版本: {ocr_info.get('ocr_version')}",
        f"- 文字检测模型: {ocr_info.get('text_detection_model_name')}",
        f"- 文字识别模型: {ocr_info.get('text_recognition_model_name')}",
        f"- 运行设备: {ocr_info.get('device')}",
        f"- 识别语言: {ocr_info.get('lang')}",
        f"- 裁剪区域: {', '.join(region_names.get(name, name) for name, _region, _weight in _page_no_crop_regions(layout))}",
        f"- OCR实际观测页数: {data.get('ocr_observed_page_count')}",
        f"- 前段修整: {front_repair_text}",
        f"- 线性区间数: {len(segments)}",
        f"- 缺失印刷页数: {len(data.get('missing') or [])}",
        f"- 重复印刷页数: {len(duplicates)}",
        "",
        "## 缺失的印刷页",
    ]
    missing = data.get("missing") or []
    lines.extend([f"- {x}" for x in missing] if missing else ["- 无"])

    lines.extend(["", "## 重复候选页"])
    if duplicates:
        lines.extend([f"- 印刷页 {k}: 物理页 {', '.join(str(x) for x in v)}" for k, v in duplicates.items()])
    else:
        lines.append("- 无")

    lines.extend(["", "## 线性映射区间"])
    if segments:
        for item in segments:
            lines.append(
                f"- 印刷页 {item['from_printed']}-{item['to_printed']}: "
                f"物理页 {item['from_physical']}-{item['to_physical']}，偏移量={item['offset']}"
            )
    else:
        lines.append("- 无")

    lines.extend(["", "## OCR观测记录"])
    for physical_page in sorted(observations):
        printed_page = observations[physical_page]
        candidates = candidates_by_physical.get(str(physical_page)) or []
        candidate_text = "; ".join(
            f"印刷页={c.get('printed_page')}@区域={region_names.get(str(c.get('region')), c.get('region'))} "
            f"得分={c.get('score')} 文本={c.get('text')!r}"
            for c in candidates[:5]
        )
        lines.append(f"- 物理页 {physical_page}: 印刷页 {printed_page}；候选: {candidate_text or '无'}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_page_map(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_printed_page(page_map: dict, printed_page: int) -> int | None:
    pages = page_map.get("pages") or {}
    value = pages.get(str(printed_page))
    return int(value) if isinstance(value, int) else None
