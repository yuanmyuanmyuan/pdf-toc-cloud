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

    def __post_init__(self) -> None:
        if (min(self.phys_start, self.printed_start) < 1 or self.phys_end < self.phys_start
                or self.phys_end - self.phys_start != self.printed_end - self.printed_start):
            raise ValueError(f"无效等宽区间: {self}")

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
    if ordered[-1].phys_end < total_pages:
        gaps.append({"kind": "trailing_gap", "phys_range": [ordered[-1].phys_end + 1, total_pages]})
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
            phys = s.phys_start + (target - s.printed_start)
            if phys >= min_phys and (max_phys is None or phys <= max_phys):
                return phys
    return None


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
    """Map ordered TOC items to physical pages via parameter-free Piecewise LNDS + physical causality; zero marks unresolved entries."""
    ordered_spans = merge_page_spans(spans)
    if not ordered_spans or not toc_items:
        return [(level, title, 0) for level, title, _ in toc_items]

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

    # Piecewise LNDS: best[i][j] = (matched_count, -span_switches, -j) ending with item i matched in span j
    best: list[list[tuple[int, int, int] | None]] = [[None] * m for _ in range(n)]
    parent: list[list[tuple[int, int] | None]] = [[None] * m for _ in range(n)]
    # Running best across all k < i for each span j (enables O(1) cross-span transitions)
    best_in_span: list[tuple[tuple[int, int, int], int] | None] = [None] * m

    for i in range(n):
        r = printed_pages[i]
        for j in range(m):
            if not _span_allowed(i, j):
                continue
            cand_val: tuple[int, int, int] = (1, 0, -j)
            cand_prev: tuple[int, int] | None = None

            # Cross-span transition from any earlier span prev_j < j (costs 1 span switch)
            for prev_j in range(j):
                prev_best = best_in_span[prev_j]
                if prev_best is None:
                    continue
                (cnt, neg_switches, _), prev_k = prev_best
                val = (cnt + 1, neg_switches - 1, -j)
                if val > cand_val:
                    cand_val = val
                    cand_prev = (prev_k, prev_j)

            # Same-span strictly non-decreasing transition: prev_k < i with r[prev_k] <= r[i] (0 span switches)
            for prev_k in range(i):
                prev_state = best[prev_k][j]
                if prev_state is None or printed_pages[prev_k] > r:
                    continue
                cnt, neg_switches, _ = prev_state
                val = (cnt + 1, neg_switches, -j)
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

    # Map anchored items; rescue unmapped items only when sandwiched between two same-offset anchors.
    mapped: list[tuple[int, str, int]] = []
    for i, (level, title, printed) in enumerate(toc_items):
        physical = 0
        if i in anchor_span:
            span = ordered_spans[anchor_span[i]]
            physical = span.phys_start + int(printed) - span.printed_start
            if physical < start_phys or (total_pages is not None and physical > total_pages):
                physical = 0
        mapped.append((level, title, physical))

    for i, (level, title, physical) in enumerate(mapped):
        if physical > 0:
            continue
        prev_i = max((k for k in anchor_span if k < i and mapped[k][2] > 0), default=None)
        next_i = min((k for k in anchor_span if k > i and mapped[k][2] > 0), default=None)
        printed = int(toc_items[i][2])
        tp = src_phys[i]

        if prev_i is not None and next_i is not None:
            prev_span = ordered_spans[anchor_span[prev_i]]
            next_span = ordered_spans[anchor_span[next_i]]
            if prev_span.offset == next_span.offset:
                cand_phys = printed + prev_span.offset
                if (
                    mapped[prev_i][2] <= cand_phys <= mapped[next_i][2]
                    and cand_phys >= start_phys
                    and (total_pages is None or cand_phys <= total_pages)
                ):
                    mapped[i] = (level, title, cand_phys)
            else:
                prev_j, next_j = anchor_span[prev_i], anchor_span[next_i]
                cand_spans = sorted(
                    [*ordered_spans[prev_j + 1 : next_j], next_span, prev_span],
                    key=lambda sp: min(abs(printed - sp.printed_start), abs(printed - sp.printed_end)),
                )
                for sp in cand_spans:
                    cand_phys = printed + sp.offset
                    if (
                        mapped[prev_i][2] < cand_phys < mapped[next_i][2]
                        and cand_phys >= start_phys
                        and (total_pages is None or cand_phys <= total_pages)
                    ):
                        mapped[i] = (level, title, cand_phys)
                        break
        elif prev_i is None and next_i is not None:
            next_span = ordered_spans[anchor_span[next_i]]
            cand_phys = printed + next_span.offset
            if (
                start_phys <= cand_phys <= mapped[next_i][2]
                and (total_pages is None or cand_phys <= total_pages)
                and (tp is None or cand_phys > tp)
            ):
                mapped[i] = (level, title, cand_phys)
        elif prev_i is not None and next_i is None:
            prev_span = ordered_spans[anchor_span[prev_i]]
            cand_phys = printed + prev_span.offset
            if (
                mapped[prev_i][2] <= cand_phys
                and (total_pages is None or cand_phys <= total_pages)
            ):
                mapped[i] = (level, title, cand_phys)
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
        return resolve_printed_page(self.page_map_data, int(printed_page))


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
