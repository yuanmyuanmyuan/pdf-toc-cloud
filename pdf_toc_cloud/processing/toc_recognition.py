from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
import json
from pathlib import Path
import re
import time
from typing import Any

from pdf_toc_cloud.core.models import StageTimer, TocEntry
from pdf_toc_cloud.processing.llm_client import parse_json_object
from pdf_toc_cloud.processing.toc_apply import parse_page_token

S1_PROMPT = (
    "按阅读顺序提取图片中的全部目录条目（双栏先左栏后右栏；保留原文语种与编号，合并跨行断句，去掉页眉页脚与非目录页）。\n"
    "如果此页不是目录页（如封面、扉页、版权页、序言、正文、空白页或索引等），直接返回 {\"items\": []}，不要强行提取。\n"
    '严格返回 JSON：{"items": [[层级整数(1起), "标题", 页码整数或null], ...]}。'
    '无目录条目时返回 {"items": []}。'
)

S2_PROMPT_HEADER = (
    "审查以下目录 JSON（每项为 [id, level, title, page]），修正开头噪声、重复项、断行、乱序或明显层级错误；不得编造原文不存在的条目或页码。\n"
    '返回 JSON：{"status": "OK"|"PATCH"|"FIXED", "summary": "一句话概括", "patches": [...], "items": [...]}\n'
    "patches 仅支持 5 种 op：\n"
    '- {"op": "delete", "ids": [1, 2]} 或 {"op": "delete", "from": 1, "to": 3}\n'
    '- {"op": "update", "id": 10, "level": 2, "title": "新标题", "page": 124}\n'
    '- {"op": "merge_prev", "id": 12}\n'
    '- {"op": "relevel", "from": 20, "to": 30, "delta": 1}（或 "level": 2）\n'
    '- {"op": "move", "from": 40, "to": 45, "after": 35}（0 表示移至开头）\n'
    "仅当超过 25% 条目混乱无法用补丁描述时才用 FIXED 并在 items 返回 [[level, title, page], ...]。\n"
    "目录数据：\n"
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
    """Parse [[level, title, page], ...] (or dict objects) into typed TocEntry list."""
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
    """Merge wrapped titles and deterministically align hierarchy levels across slices."""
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


def build_review_prompt(entries: list[TocEntry]) -> str:
    compact_rows = [[idx, e.level, e.title, e.page] for idx, e in enumerate(entries, 1)]
    return S2_PROMPT_HEADER + json.dumps(compact_rows, ensure_ascii=False, separators=(",", ":"))


def apply_toc_patches(
    entries: list[TocEntry],
    patches: list[dict[str, Any]],
) -> list[TocEntry]:
    """Apply 1-based original-id-indexed structured patches without index-shift hazards."""
    if not isinstance(patches, list):
        raise ValueError("patches 必须是 JSON 数组")

    records: list[dict[str, Any]] = [
        {"id": idx, "entry": entry, "deleted": False}
        for idx, entry in enumerate(entries, 1)
    ]
    by_id: dict[int, dict[str, Any]] = {int(rec["id"]): rec for rec in records}
    total = len(entries)

    def _valid_id(val: Any) -> int:
        if type(val) is not int or not (1 <= val <= total):
            raise ValueError(f"补丁 id 越界: {val!r} (有效范围 1..{total})")
        return val

    for patch in patches:
        if not isinstance(patch, dict):
            raise ValueError(f"补丁项不是对象: {patch!r}")
        op = str(patch.get("op") or "").strip().lower()

        if op == "delete":
            if isinstance(patch.get("ids"), list):
                for raw_id in patch["ids"]:
                    by_id[_valid_id(raw_id)]["deleted"] = True
            elif "from" in patch and "to" in patch:
                start, end = _valid_id(patch["from"]), _valid_id(patch["to"])
                if start > end:
                    start, end = end, start
                for lid in range(start, end + 1):
                    by_id[lid]["deleted"] = True
            elif "id" in patch:
                by_id[_valid_id(patch["id"])]["deleted"] = True
            else:
                raise ValueError(f"delete 补丁缺少 ids/from/to/id: {patch!r}")

        elif op == "update":
            lid = _valid_id(patch.get("id"))
            cur: TocEntry = by_id[lid]["entry"]
            new_level = _coerce_level(patch["level"], cur.level) if "level" in patch else cur.level
            new_title = str(patch["title"]).strip(" .-·…|") if "title" in patch else cur.title
            new_page = _coerce_page(patch["page"]) if "page" in patch else cur.page
            if not new_title:
                by_id[lid]["deleted"] = True
            else:
                by_id[lid]["entry"] = TocEntry(level=new_level, title=new_title, page=new_page)
                by_id[lid]["deleted"] = False

        elif op == "merge_prev":
            lid = _valid_id(patch.get("id"))
            pos = next(i for i, rec in enumerate(records) if rec["id"] == lid)
            prev_rec = next((records[j] for j in range(pos - 1, -1, -1) if not records[j]["deleted"]), None)
            if prev_rec is None:
                raise ValueError(f"merge_prev 找不到前驱行: {lid}")
            prev_e: TocEntry = prev_rec["entry"]
            cur_e: TocEntry = records[pos]["entry"]
            prev_rec["entry"] = TocEntry(
                level=prev_e.level,
                title=_join_titles(prev_e.title, cur_e.title),
                page=cur_e.page if cur_e.page is not None else prev_e.page,
            )
            records[pos]["deleted"] = True

        elif op == "relevel":
            start = _valid_id(patch.get("from", patch.get("id")))
            end = _valid_id(patch.get("to", start))
            if start > end:
                start, end = end, start
            has_level = "level" in patch and type(patch["level"]) is int
            has_delta = "delta" in patch and type(patch["delta"]) is int
            if not (has_level or has_delta):
                raise ValueError(f"relevel 补丁缺少 delta 或 level: {patch!r}")
            for lid in range(start, end + 1):
                cur_e = by_id[lid]["entry"]
                new_level = int(patch["level"]) if has_level else (cur_e.level + int(patch["delta"]))
                by_id[lid]["entry"] = TocEntry(level=max(1, new_level), title=cur_e.title, page=cur_e.page)

        elif op == "move":
            start, end = _valid_id(patch.get("from")), _valid_id(patch.get("to"))
            if start > end:
                start, end = end, start
            after_raw = patch.get("after")
            if type(after_raw) is not int or not (0 <= after_raw <= total):
                raise ValueError(f"move after 越界: {after_raw!r}")
            if start <= after_raw <= end:
                raise ValueError(f"move 目标位置不能在移动块内部: {patch!r}")
            moving_ids = set(range(start, end + 1))
            moving = [rec for rec in records if int(rec["id"]) in moving_ids]
            remaining = [rec for rec in records if int(rec["id"]) not in moving_ids]
            if after_raw == 0:
                records = moving + remaining
            else:
                insert_at = next(i for i, rec in enumerate(remaining) if int(rec["id"]) == after_raw) + 1
                records = remaining[:insert_at] + moving + remaining[insert_at:]

        else:
            raise ValueError(f"未知的补丁操作: {op!r}")

    return [rec["entry"] for rec in records if not rec["deleted"]]


def resolve_missing_pages_with_phys(
    entries: list[TocEntry],
) -> tuple[list[tuple[int, str, int]], list[int | None]]:
    """Fill missing parent page numbers from the first descendant, preserving parallel toc_phys."""
    items: list[tuple[int, str, int]] = []
    phys_list: list[int | None] = []
    for i, entry in enumerate(entries):
        page = entry.page
        if page is None:
            for child in entries[i + 1 :]:
                if child.level <= entry.level:
                    break
                if child.page is not None:
                    page = child.page
                    break
        if page is None:
            continue
        items.append((int(entry.level), entry.title, int(page)))
        phys_list.append(entry.toc_phys)
    return items, phys_list


def resolve_missing_pages(entries: list[TocEntry]) -> list[tuple[int, str, int]]:
    return resolve_missing_pages_with_phys(entries)[0]


_TOC_HEADER_NOISE_RE = re.compile(
    r"^(?:目\s*录|总\s*目\s*录|简\s*明\s*目\s*录|详\s*细\s*目\s*录|目\s*次|"
    r"CONTENTS|BRIEF\s+CONTENTS|DETAILED\s+CONTENTS|TABLE\s+OF\s+CONTENTS)$",
    re.I,
)
_STRUCTURAL_NUMBER_RE = re.compile(
    r"^(?:第\s*[0-9零〇一二两三四五六七八九十百千]+\s*[篇部卷编单元章节]|"
    r"(?:Part|Unit|Chapter|Section)\s+(?:[IVXLCDM]+|\d+)\b|"
    r"\d+\.\d+)",
    re.I,
)


def _norm_title_key(title: str) -> str:
    return re.sub(r"\s+", "", title).casefold()


def clean_and_dedup_entries(entries: list[TocEntry]) -> list[TocEntry]:
    """Remove standalone TOC header noise and adjacent duplicates caused by slice boundary overlap."""
    cleaned: list[TocEntry] = []
    for entry in entries:
        if _TOC_HEADER_NOISE_RE.match(entry.title.strip()):
            continue
        if cleaned:
            prev = cleaned[-1]
            if _norm_title_key(prev.title) == _norm_title_key(entry.title):
                if prev.page == entry.page:
                    continue
                if prev.page is None and entry.page is not None:
                    cleaned[-1] = entry
                    continue
                if prev.page is not None and entry.page is None:
                    continue
        cleaned.append(entry)
    return cleaned


def needs_s2_review(entries: list[TocEntry]) -> tuple[bool, str]:
    """Fast local health check to decide whether S2 LLM review is needed in s2_mode='auto'."""
    n = len(entries)
    if n < 5:
        return True, "too_few_entries"

    dangling = 0
    for i, entry in enumerate(entries):
        if entry.page is not None:
            continue
        if _CONTAINER_OR_SPECIAL_RE.match(entry.title):
            continue
        has_child = (i + 1 < n) and (entries[i + 1].level > entry.level)
        if not has_child:
            dangling += 1
    if dangling >= 3 or (n >= 10 and dangling / n > 0.08):
        return True, f"dangling_unpaged({dangling})"

    pages = [e.page for e in entries if e.page is not None]
    inversions = 0
    for idx in range(1, len(pages)):
        prev_p, cur_p = pages[idx - 1], pages[idx]
        if cur_p < prev_p - 2:
            if idx <= max(6, len(pages) // 3) and cur_p <= 15:
                continue
            inversions += 1
    if inversions >= 3:
        return True, f"page_inversions({inversions})"

    if n >= 15:
        levels = {e.level for e in entries}
        numbered = sum(1 for e in entries if _STRUCTURAL_NUMBER_RE.match(e.title))
        if len(levels) == 1 and numbered / n < 0.15:
            return True, "flat_unnumbered_toc"

    return False, "local_ok"


def recognize_two_stage(
    slice_specs: list[tuple[Path, int, int]],
    call_llm: Callable[[str, str, list[Path]], str],
    call_content_llm: Callable[[str, str, list[Path]], str],
    *,
    max_attempts: int = 3,
    s2_mode: str = "auto",
    timer: StageTimer | None = None,
) -> tuple[list[tuple[int, str, int]], dict[str, Any]]:
    """Run S1 concurrent slice extraction + deterministic pre-normalization + S2 structured JSON review."""
    if not slice_specs:
        raise RuntimeError("目录长图切片结果为空")

    def _stage(name: str):
        return timer.stage(name) if timer is not None else nullcontext()

    def recognize_slice(slice_idx: int, slice_path: Path, first_page: int, last_page: int) -> tuple[int, int, int, list[TocEntry]]:
        last_error: Exception | None = None
        for attempt in range(1, max(1, max_attempts) + 1):
            try:
                raw = call_llm(
                    f"目录切片识别-物理页{first_page}-{last_page}-片{slice_idx}-尝试{attempt}",
                    S1_PROMPT,
                    [slice_path],
                )
                entries = parse_toc_entries_json(raw, toc_phys=first_page)
                return slice_idx, first_page, last_page, entries
            except Exception as exc:
                last_error = exc
                if attempt < max(1, max_attempts):
                    time.sleep(min(2 ** (attempt - 1), 4))
        raise RuntimeError(
            f"物理页 {first_page}-{last_page} 切片 {slice_idx} 连续识别失败 {max_attempts} 次"
        ) from last_error

    raw_results: list[tuple[int, int, int, list[TocEntry]]] = []
    with _stage("s1_extract"):
        with ThreadPoolExecutor(max_workers=len(slice_specs), thread_name_prefix="toc-slice") as pool:
            futures = {
                pool.submit(recognize_slice, idx, slice_path, fp, lp): idx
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

    mode = (s2_mode or "auto").strip().lower()
    if mode == "off":
        items, phys_pages = resolve_missing_pages_with_phys(normalized)
        return items, {"status": "SKIPPED_OFF", "summary": "", "patches": [], "toc_phys_pages": phys_pages}
    if mode == "auto":
        need_s2, reason = needs_s2_review(normalized)
        if not need_s2:
            items, phys_pages = resolve_missing_pages_with_phys(normalized)
            return items, {
                "status": f"SKIPPED_AUTO({reason})",
                "summary": "",
                "patches": [],
                "toc_phys_pages": phys_pages,
            }

    review_prompt = build_review_prompt(normalized)
    with _stage("s2_review"):
        review_reply = call_content_llm("目录拼接结果审查", review_prompt, [])

    review_meta: dict[str, Any] = {"status": "OK", "summary": "", "patches": []}
    try:
        review_data = parse_json_object(review_reply)
    except Exception as exc:
        review_meta["status"] = f"REVIEW_PARSE_FALLBACK({exc})"
        items, phys_pages = resolve_missing_pages_with_phys(normalized)
        review_meta["toc_phys_pages"] = phys_pages
        return items, review_meta

    status = str(review_data.get("status") or "OK").strip().upper()
    summary = str(review_data.get("summary") or "").strip()
    review_meta["status"] = status
    review_meta["summary"] = summary

    final_entries = normalized
    if status == "PATCH":
        patches = review_data.get("patches") or []
        try:
            patched = apply_toc_patches(normalized, patches)
            if len(normalized) >= 20 and len(patched) < int(len(normalized) * 0.75):
                review_meta["status"] = f"PATCH_ROLLED_BACK({len(normalized)}->{len(patched)})"
            else:
                final_entries = patched
                review_meta["patches"] = patches
        except Exception as exc:
            review_meta["status"] = f"PATCH_IGNORED({exc})"
    elif status == "FIXED":
        fixed = parse_toc_entries(review_data.get("items"))
        if fixed:
            final_entries = fixed
        else:
            review_meta["status"] = "FIXED_EMPTY_FALLBACK"

    items, phys_pages = resolve_missing_pages_with_phys(final_entries)
    review_meta["toc_phys_pages"] = phys_pages
    return items, review_meta


def fold_brief_toc_if_present(
    toc_items: list[tuple[int, str, int]],
) -> list[tuple[int, str, int]]:
    """Detect a leading Brief TOC followed by a page-reset Detailed TOC and fold the brief prefix under '简要目录'."""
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
