from __future__ import annotations

from contextlib import contextmanager
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator


class StageTimer:
    """Lightweight per-stage elapsed-time recorder for a single book run."""

    def __init__(self) -> None:
        self.timings: dict[str, float] = {}

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - t0
            self.timings[name] = round(self.timings.get(name, 0.0) + elapsed, 3)

    def total_seconds(self) -> float:
        return round(sum(self.timings.values()), 3)

    def format_line(self) -> str:
        if not self.timings:
            return "total=0.00s"
        parts = [f"{k}={v:.2f}s" for k, v in self.timings.items()]
        parts.append(f"total={self.total_seconds():.2f}s")
        return " | ".join(parts)

    def save(self, path: Path, *, source: str = "", status: str = "") -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "source": source,
            "status": status,
            "total_sec": self.total_seconds(),
            "stages": dict(self.timings),
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return path


@dataclass(frozen=True)
class PageSpan:
    phys_start: int
    phys_end: int
    printed_start: int
    printed_end: int

    @property
    def offset(self) -> int:
        return int(self.phys_start) - int(self.printed_start)

    def to_pair(self) -> list[list[int]]:
        return [[int(self.phys_start), int(self.phys_end)], [int(self.printed_start), int(self.printed_end)]]

    @classmethod
    def from_pair(cls, raw: Any) -> PageSpan:
        if isinstance(raw, PageSpan):
            return raw
        if isinstance(raw, (list, tuple)) and len(raw) == 2 and isinstance(raw[0], (list, tuple)) and isinstance(raw[1], (list, tuple)):
            return cls(int(raw[0][0]), int(raw[0][1]), int(raw[1][0]), int(raw[1][1]))
        if isinstance(raw, (list, tuple)) and len(raw) == 4:
            return cls(int(raw[0]), int(raw[1]), int(raw[2]), int(raw[3]))
        raise ValueError(f"无效的 PageSpan 数据: {raw!r}")


def merge_page_spans(spans: list[PageSpan]) -> list[PageSpan]:
    """Merge adjacent or overlapping linear spans that share the same physical-printed offset."""
    if not spans:
        return []
    ordered = sorted(spans, key=lambda s: (s.phys_start, s.phys_end))
    merged: list[PageSpan] = [ordered[0]]
    for nxt in ordered[1:]:
        cur = merged[-1]
        if cur.offset == nxt.offset and nxt.phys_start <= cur.phys_end + 1:
            merged[-1] = PageSpan(
                phys_start=cur.phys_start,
                phys_end=max(cur.phys_end, nxt.phys_end),
                printed_start=cur.printed_start,
                printed_end=max(cur.printed_end, nxt.printed_end),
            )
        else:
            merged.append(nxt)
    return merged


def analyze_span_gaps(spans: list[PageSpan], total_pages: int) -> list[dict[str, Any]]:
    """Classify non-body / discontinuity intervals between merged linear spans."""
    ordered = merge_page_spans(spans)
    gaps: list[dict[str, Any]] = []
    if not ordered:
        if total_pages > 0:
            gaps.append({"kind": "front_matter", "phys_range": [1, total_pages]})
        return gaps

    if ordered[0].phys_start > 1:
        gaps.append({"kind": "front_matter", "phys_range": [1, ordered[0].phys_start - 1]})

    for prev, curr in zip(ordered, ordered[1:]):
        phys_gap = curr.phys_start - prev.phys_end - 1
        printed_gap = curr.printed_start - prev.printed_end - 1
        phys_range = [prev.phys_end + 1, curr.phys_start - 1] if phys_gap > 0 else [prev.phys_end, curr.phys_start]
        if curr.printed_start <= prev.printed_end:
            gaps.append({"kind": "next_volume_front", "phys_range": phys_range})
        elif phys_gap > 0 and printed_gap == 0:
            gaps.append({"kind": "insert_pages", "phys_range": phys_range, "count": phys_gap})
        elif printed_gap > 0 and phys_gap == 0:
            gaps.append(
                {
                    "kind": "missing_pages",
                    "phys_range": phys_range,
                    "printed_range": [prev.printed_end + 1, curr.printed_start - 1],
                    "count": printed_gap,
                }
            )
        elif phys_gap > 0 or printed_gap > 0:
            gaps.append(
                {
                    "kind": "offset_shift",
                    "phys_range": phys_range,
                    "offset_from": prev.offset,
                    "offset_to": curr.offset,
                }
            )
    return gaps


def extract_physical_gaps(spans: list[PageSpan], total_pages: int) -> list[tuple[int, int]]:
    """Return all physical page intervals [start, end] not covered by any merged body PageSpan."""
    if total_pages <= 0:
        return []
    ordered = merge_page_spans(spans)
    if not ordered:
        return [(1, total_pages)]

    phys_gaps: list[tuple[int, int]] = []
    if ordered[0].phys_start > 1:
        phys_gaps.append((1, ordered[0].phys_start - 1))
    for prev, curr in zip(ordered, ordered[1:]):
        if curr.phys_start > prev.phys_end + 1:
            phys_gaps.append((prev.phys_end + 1, curr.phys_start - 1))
    if ordered[-1].phys_end < total_pages:
        phys_gaps.append((ordered[-1].phys_end + 1, total_pages))
    return phys_gaps


def map_printed_page_in_spans(
    spans: list[PageSpan],
    printed_page: int,
    *,
    min_phys: int = 1,
    max_phys: int | None = None,
) -> int | None:
    if not spans:
        return None
    target = int(printed_page)
    for s in spans:
        if s.printed_start <= target <= s.printed_end:
            return s.phys_start + (target - s.printed_start)

    def _dist(s: PageSpan) -> tuple[int, int]:
        if target < s.printed_start:
            return (s.printed_start - target, 1)
        return (target - s.printed_end, 0)

    nearest = min(spans, key=_dist)
    raw = target + nearest.offset
    if max_phys is not None:
        return max(min_phys, min(max_phys, raw))
    return max(min_phys, raw)


def extract_spans_from_page_map(page_map: dict[str, Any] | None) -> list[PageSpan]:
    """Extract and merge PageSpan list from a page_map dictionary."""
    if not isinstance(page_map, dict):
        return []
    spans_raw = page_map.get("spans")
    if not isinstance(spans_raw, list) or not spans_raw:
        return []
    return merge_page_spans([PageSpan.from_pair(item) for item in spans_raw])


def map_toc_items_to_physical(
    spans: list[PageSpan],
    toc_items: list[tuple[int, str, int]],
    *,
    total_pages: int | None = None,
    start_phys: int = 1,
    toc_phys_pages: list[int | None] | None = None,
) -> list[tuple[int, str, int]]:
    """Map ordered TOC items to physical pages via parameter-free Piecewise LNDS + physical causality + sandwich clamping."""
    ordered_spans = merge_page_spans(spans)
    if not ordered_spans or not toc_items:
        return []

    filtered = [s for s in ordered_spans if s.phys_end >= start_phys]
    if filtered:
        ordered_spans = filtered

    n = len(toc_items)
    m = len(ordered_spans)
    printed_pages = [int(item[2]) for item in toc_items]
    src_phys: list[int | None] = (
        list(toc_phys_pages) if (toc_phys_pages is not None and len(toc_phys_pages) == n) else [None] * n
    )

    def _span_allowed(i: int, j: int) -> bool:
        s = ordered_spans[j]
        if not (s.printed_start <= printed_pages[i] <= s.printed_end):
            return False
        tp = src_phys[i]
        if tp is not None and any(sp.phys_end > tp for sp in ordered_spans):
            return s.phys_end > tp
        return True

    # Piecewise LNDS: best[i][j] = (matched_count, -skipped_spans, -j) ending with item i Matched in span j
    best: list[list[tuple[int, int, int] | None]] = [[None] * m for _ in range(n)]
    parent: list[list[tuple[int, int] | None]] = [[None] * m for _ in range(n)]
    # Running best across all k < i for each span j (enables O(1) cross-span transitions)
    best_in_span: list[tuple[tuple[int, int, int], int] | None] = [None] * m

    for i in range(n):
        r = printed_pages[i]
        for j in range(m):
            if not _span_allowed(i, j):
                continue
            cand_val: tuple[int, int, int] = (1, -j, -j)
            cand_prev: tuple[int, int] | None = None

            # Cross-span transition from any earlier span prev_j < j
            for prev_j in range(j):
                prev_best = best_in_span[prev_j]
                if prev_best is None:
                    continue
                (cnt, neg_skip, _), prev_k = prev_best
                val = (cnt + 1, neg_skip - (j - prev_j - 1), -j)
                if val > cand_val:
                    cand_val = val
                    cand_prev = (prev_k, prev_j)

            # Same-span strictly non-decreasing transition: prev_k < i with r[prev_k] <= r[i]
            for prev_k in range(i):
                prev_state = best[prev_k][j]
                if prev_state is None or printed_pages[prev_k] > r:
                    continue
                cnt, neg_skip, _ = prev_state
                val = (cnt + 1, neg_skip, -j)
                if val > cand_val:
                    cand_val = val
                    cand_prev = (prev_k, j)

            best[i][j] = cand_val
            parent[i][j] = cand_prev

        for j in range(m):
            if best[i][j] is not None:
                cur_rec = (best[i][j], i)
                if best_in_span[j] is None or cur_rec[0] > best_in_span[j][0]:
                    best_in_span[j] = cur_rec

    # Backtrack globally optimal matched anchor chain
    best_end: tuple[tuple[int, int, int], int, int] | None = None
    for i in range(n):
        for j in range(m):
            if best[i][j] is not None:
                if best_end is None or best[i][j] > best_end[0]:
                    best_end = (best[i][j], i, j)

    anchor_span: dict[int, int] = {}
    if best_end is not None:
        cur_i, cur_j = best_end[1], best_end[2]
        while True:
            anchor_span[cur_i] = cur_j
            prev_link = parent[cur_i][cur_j]
            if prev_link is None:
                break
            cur_i, cur_j = prev_link

    if not anchor_span:
        # Degenerate fallback if no item matched any span
        s0 = ordered_spans[0]
        return [
            (
                int(lvl),
                title,
                max(1, min(total_pages, int(r) + s0.offset)) if (total_pages and total_pages > 0) else max(1, int(r) + s0.offset),
            )
            for lvl, title, r in toc_items
        ]

    anchor_indices = sorted(anchor_span.keys())
    final_phys = [0] * n
    for idx in anchor_indices:
        s = ordered_spans[anchor_span[idx]]
        final_phys[idx] = printed_pages[idx] + s.offset

    # Rescue non-anchor items via Strategy A (same-span & cross-span boundary sandwich clamping)
    for i in range(n):
        if i in anchor_span:
            continue
        r = printed_pages[i]
        tp = src_phys[i]
        left_idx = next((k for k in range(i - 1, -1, -1) if k in anchor_span), None)
        right_idx = next((k for k in range(i + 1, n) if k in anchor_span), None)

        if left_idx is not None and right_idx is not None:
            j_l, j_r = anchor_span[left_idx], anchor_span[right_idx]
            s_l, s_r = ordered_spans[j_l], ordered_spans[j_r]
            if j_l == j_r:
                raw = r + s_l.offset
                final_phys[i] = max(final_phys[left_idx], min(final_phys[right_idx], raw))
            else:
                # Cross-span boundary: belong to right volume's front/start or left volume's tail?
                belongs_right = False
                if tp is not None and tp > s_l.phys_end:
                    belongs_right = True
                elif tp is not None and tp <= s_l.phys_start and r >= printed_pages[left_idx]:
                    belongs_right = False
                else:
                    belongs_right = r < printed_pages[left_idx]

                if belongs_right:
                    lo = min(s_l.phys_end + 1, final_phys[right_idx])
                    hi = final_phys[right_idx]
                    raw = r + s_r.offset
                    final_phys[i] = max(lo, min(hi, raw))
                else:
                    lo = final_phys[left_idx]
                    hi = max(lo, s_r.phys_start - 1)
                    raw = r + s_l.offset
                    final_phys[i] = max(lo, min(hi, raw))
        elif right_idx is not None:
            s_r = ordered_spans[anchor_span[right_idx]]
            raw = r + s_r.offset
            final_phys[i] = max(1, min(final_phys[right_idx], raw))
        else:
            assert left_idx is not None
            s_l = ordered_spans[anchor_span[left_idx]]
            raw = r + s_l.offset
            final_phys[i] = max(final_phys[left_idx], raw)

    mapped: list[tuple[int, str, int]] = []
    for (level, title, _r), phys in zip(toc_items, final_phys):
        if total_pages is not None and total_pages > 0:
            phys = max(1, min(total_pages, phys))
        else:
            phys = max(1, phys)
        mapped.append((int(level), title, int(phys)))
    return mapped


@dataclass(frozen=True)
class TocEntry:
    level: int
    title: str
    page: int | None = None
    toc_phys: int | None = None

    def to_list(self) -> list[int | str | None]:
        return [int(self.level), self.title, self.page]


@dataclass
class PdfJobResult:
    source: str
    output: str | None
    relative: str
    status: str
    page_count: int
    toc_count: int
    toc_threshold: int
    attachments_removed: int
    needs_process: bool
    error: str | None = None
    work_dir: str | None = None


@dataclass(frozen=True)
class RenderProfile:
    max_long_side: int = 2000
    max_width: int = 1400
    scale: float = 1.6


@dataclass(frozen=True)
class VolumeSpec:
    volume_index: int
    toc_start: int
    toc_end: int
    body_start: int
    body_end: int
    anchor_offset: int


@dataclass
class BookSpec:
    pdf_path: str
    total_pages: int
    status: str  # "PASS" | "SKIP" | "REJECT"
    reason: str = ""
    is_multivolume: bool = False
    learned_slots: tuple[str, ...] = ("TOP", "BOTTOM")
    render_profile: RenderProfile = field(default_factory=RenderProfile)
    volumes: list[VolumeSpec] = field(default_factory=list)
    page_map_file: str = "page_map.json"
    page_map_data: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    toc_count: int = 0
    numeric_toc_count: int = 0
    toc_threshold: int = 20

    def to_dict(self) -> dict[str, Any]:
        return {
            "pdf_path": self.pdf_path,
            "total_pages": int(self.total_pages),
            "status": self.status,
            "reason": self.reason,
            "is_multivolume": bool(self.is_multivolume),
            "learned_slots": list(self.learned_slots),
            "render_profile": asdict(self.render_profile),
            "volumes": [asdict(v) for v in self.volumes],
            "page_map_file": self.page_map_file,
            "page_map_data": self.page_map_data,
            "warnings": list(self.warnings),
            "toc_count": int(self.toc_count),
            "numeric_toc_count": int(self.numeric_toc_count),
            "toc_threshold": int(self.toc_threshold),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BookSpec:
        rp_raw = data.get("render_profile") or {}
        rp = RenderProfile(
            max_long_side=int(rp_raw.get("max_long_side", 2000)),
            max_width=int(rp_raw.get("max_width", 1400)),
            scale=float(rp_raw.get("scale", 1.6)),
        )
        vols = [
            VolumeSpec(
                volume_index=int(v["volume_index"]),
                toc_start=int(v["toc_start"]),
                toc_end=int(v["toc_end"]),
                body_start=int(v["body_start"]),
                body_end=int(v["body_end"]),
                anchor_offset=int(v["anchor_offset"]),
            )
            for v in (data.get("volumes") or [])
        ]
        return cls(
            pdf_path=str(data.get("pdf_path", "")),
            total_pages=int(data.get("total_pages", 0)),
            status=str(data.get("status", "REJECT")),
            reason=str(data.get("reason", "")),
            is_multivolume=bool(data.get("is_multivolume", False)),
            learned_slots=tuple(str(s) for s in (data.get("learned_slots") or ("TOP", "BOTTOM"))),
            render_profile=rp,
            volumes=vols,
            page_map_file=str(data.get("page_map_file", "page_map.json")),
            page_map_data=dict(data.get("page_map_data") or {}),
            warnings=list(data.get("warnings") or []),
            toc_count=int(data.get("toc_count", 0)),
            numeric_toc_count=int(data.get("numeric_toc_count", 0)),
            toc_threshold=int(data.get("toc_threshold", 20)),
        )

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> BookSpec:
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def get_volume(self, volume_index: int) -> VolumeSpec:
        for v in self.volumes:
            if v.volume_index == volume_index:
                return v
        raise KeyError(f"Volume {volume_index} not found in BookSpec")

    def map_printed_to_physical(self, volume_index: int, printed_page: int) -> int | None:
        if self.total_pages <= 0:
            return None
        vol = self.get_volume(volume_index)
        if not self.is_multivolume:
            resolved = resolve_printed_page(self.page_map_data, int(printed_page))
            if resolved is not None and 1 <= resolved <= self.total_pages:
                return resolved
            raw = int(printed_page) + int(vol.anchor_offset)
            return max(1, min(self.total_pages, raw))
        raw = int(printed_page) + int(vol.anchor_offset)
        return max(vol.body_start, min(vol.body_end, raw))


def load_page_map(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_printed_page(page_map: dict[str, Any], printed_page: int) -> int | None:
    if not isinstance(page_map, dict):
        return None
    spans_raw = page_map.get("spans")
    if isinstance(spans_raw, list) and spans_raw:
        spans = [PageSpan.from_pair(item) for item in spans_raw]
        total = page_map.get("total_pages")
        max_phys = int(total) if isinstance(total, int) and total > 0 else None
        return map_printed_page_in_spans(spans, int(printed_page), min_phys=1, max_phys=max_phys)
    pages = page_map.get("pages") or {}
    value = pages.get(str(printed_page))
    return int(value) if isinstance(value, int) else None
