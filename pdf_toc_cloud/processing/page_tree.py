"""Whole-page extraction and local hierarchy alignment, independent of slice S2."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from graphlib import TopologicalSorter, CycleError
from pathlib import Path
import re
import unicodedata

from ..core.models import TocEntry, resolve_missing_pages_with_phys
from .llm_client import parse_json_object
from .toc_apply import parse_page_token


PROMPT = """按自然阅读顺序提取本页中的书籍目录条目（含页面顶部无“目录/Contents”标题的目录续页；多栏先读完一栏再读下一栏，合并同一标题的跨行断句）。
只返回 JSON 对象，格式示例：
{"items":[[1,"第一篇","第一篇 经典力学",null],[2,"Chapter 1","Chapter 1 Motion",1],[3,"1.1","1.1 速度",2],[4,null,"匀速直线运动",3]]}
每条严格四项：
1. 页内相对层级（本页最外层为 1，直接子项加 1）。
2. 标题开头的原始编号前缀（原样照抄，如 "第一篇"、"Leçon 1"、"§ 2"、"5.1"、"(1)"；无编号前缀填 null）。
3. 标题原文（保留编号及内部空格，去掉引导点线和尾部页码；忽略页眉页脚与“目录”总标题）。
4. 尾部印刷页码（正整数；该行无页码则填 null，保留无页码的父级或子级条目）。
若本页不是目录（如封面、扉页、版权页、空白页、大段连续叙述的序言或正文、或按字母/拼音排列且单条带多个页码的书末索引），直接返回 {"items":[]}。"""

_UNICODE_ROMAN_RE = re.compile(r"[\u2160-\u217f]+")
_UPPER_ROMAN_RE = re.compile(
    r"(?<![A-Za-z0-9#])(?=M{0,3}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})(?![A-Za-z0-9#]))[IVXLCDM]+"
)
_LOWER_ROMAN_RE = re.compile(
    r"(?<![A-Za-z0-9#])(?=m{0,3}(?:cm|cd|d?c{0,3})(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3})(?![A-Za-z0-9#]))[ivxlcdm]+"
)
_SINGLE_LETTER_RE = re.compile(r"(?<![A-Za-z0-9#])[A-Za-z](?![A-Za-z0-9#])")
_DIGITS_RE = re.compile(r"[0-9]+")
_CN_NUM_RE = re.compile(r"[零〇一二两三四五六七八九十百千壹贰叁肆伍陆柒捌玖拾佰仟]+")
_MULTI_HASH_RE = re.compile(r"#+")


def normalize_pattern(raw_prefix: str | None) -> str | None:
    """Canonicalize a raw numbering prefix (e.g. '第五章', '5.1', 'Part IV') into a '#' level ID card."""
    if raw_prefix is None:
        return None
    if not isinstance(raw_prefix, str):
        raise ValueError("编号前缀必须为字符串或 null")
    s = _UNICODE_ROMAN_RE.sub("#", raw_prefix)
    s = unicodedata.normalize("NFKC", s).strip()
    if not s:
        return None
    s = _UPPER_ROMAN_RE.sub("#", s)
    s = _LOWER_ROMAN_RE.sub("#", s)
    s = _SINGLE_LETTER_RE.sub("#", s)
    s = _DIGITS_RE.sub("#", s)
    s = _CN_NUM_RE.sub("#", s)
    s = "".join(s.casefold().split())
    s = _MULTI_HASH_RE.sub("#", s)
    return s if "#" in s else None


@dataclass(frozen=True)
class Row:
    local: int
    pattern: str | None
    title: str
    printed: int | None
    physical: int


def _coerce_printed_page(val: object) -> int | None:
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


def parse_page(raw: str, physical: int) -> list[Row]:
    if raw is None or str(raw).strip().lower() in ("", "null", "[]"):
        return []
    data = parse_json_object(raw)
    if "items" not in data:
        raise ValueError("目录缺少 items 数组")
    items = data.get("items")
    if items is None:
        return []
    if not isinstance(items, list):
        raise ValueError("目录缺少 items 数组")
    rows: list[Row] = []
    malformed = 0
    for item in items:
        if item is None or item == []:
            continue
        if not isinstance(item, list) or len(item) != 4:
            malformed += 1
            continue
        level, pattern, title, page = item
        if isinstance(level, str) and level.strip().isdigit():
            level = int(level.strip())
        if type(level) is not int or level < 1 or not isinstance(title, str) or not title.strip():
            malformed += 1
            continue
        printed = _coerce_printed_page(page)
        norm_pattern = normalize_pattern(pattern) if isinstance(pattern, str) else None
        rows.append(Row(level, norm_pattern, title.strip(), printed, physical))
    if not rows and malformed > 0:
        raise ValueError("整页目录条目格式无效")
    return rows


def align(pages: list[list[Row]]) -> tuple[list[TocEntry], list[dict]]:
    """Use maximum observed levels and propagate constraints between shared patterns."""
    levels = {}
    parents = {}
    for page in pages:
        stack = []
        for row in page:
            while stack and stack[-1].local >= row.local:
                stack.pop()
            key = row.pattern
            if key is None:
                continue
            levels[key] = max(levels.get(key, 0), row.local)
            edges = parents.setdefault(key, {})
            if stack:
                parent = stack[-1]
                edges[parent.pattern] = max(edges.get(parent.pattern, 0), row.local - parent.local)
            stack.append(row)

    # Identify nodes participating in any cycle so they stay local without blocking downstream non-cyclic children.
    cyclic_nodes: set[str] = set()
    for start in parents:
        visited: set[str] = set()
        dfs_stack = list(parents.get(start, {}).keys())
        while dfs_stack:
            cur = dfs_stack.pop()
            if cur == start:
                cyclic_nodes.add(start)
                break
            if cur in visited:
                continue
            visited.add(cur)
            dfs_stack.extend(parents.get(cur, {}).keys())

    acyclic_parents = {
        k: {p: d for p, d in edges.items() if p not in cyclic_nodes}
        for k, edges in parents.items()
        if k not in cyclic_nodes
    }
    graph = TopologicalSorter(acyclic_parents)
    graph.prepare()
    resolved = {}
    while graph.is_active():
        ready = graph.get_ready()
        for key in ready:
            parent_candidates = [
                (resolved[parent] if parent in resolved else levels[parent]) + delta
                for parent, delta in parents[key].items()
            ]
            resolved[key] = max([levels[key]] + parent_candidates)
        graph.done(*ready)

    entries, audit = [], []
    for page in pages:
        page_stack: list[tuple[int, int]] = []
        for row in page:
            while page_stack and page_stack[-1][0] >= row.local:
                page_stack.pop()
            if row.pattern in resolved:
                level = resolved[row.pattern]
            elif page_stack:
                parent_local, parent_global = page_stack[-1]
                level = parent_global + (row.local - parent_local)
            else:
                level = row.local
            page_stack.append((row.local, level))
            entries.append(TocEntry(level, row.title, row.printed, row.physical))
            audit.append(dict(physical=row.physical, title=row.title, printed=row.printed,
                              pattern=row.pattern, local=row.local, level=level,
                              fallback=row.pattern not in resolved))
    return entries, audit


def recognize_pages(images: list[tuple[int, Path]], ranges, call_llm, max_workers, should_stop):
    failed_pages: list[int] = []

    def extract(pair):
        physical, path = pair
        for attempt in range(1, 4):
            if should_stop and should_stop():
                raise RuntimeError("用户请求停止")
            raw = call_llm(f"整页目录-{physical}-尝试{attempt}", PROMPT, [path])
            try:
                return parse_page(raw, physical)
            except ValueError:
                if attempt == 3:
                    failed_pages.append(physical)
                    return []

    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(images)))) as pool:
        pages = dict(zip((p for p, _ in images), pool.map(extract, images)))

    items, sources, audit = [], [], []
    for start, end in ranges:
        # Do not transfer a parent bookmark or numbering style across separate TOCs.
        non_empty = [pages[p] for p in range(start, end + 1) if pages.get(p)]
        if not non_empty:
            continue
        entries, trace = align(non_empty)
        resolved, physical = resolve_missing_pages_with_phys(entries)
        items.extend(resolved)
        sources.extend(physical)
        audit.extend(trace)
    return items, {
        "status": "LOCAL_PAGE_TREE",
        "toc_phys_pages": sources,
        "alignment": audit,
        "empty_pages": [p for p, rows in pages.items() if not rows],
        "failed_pages": sorted(failed_pages),
    }
