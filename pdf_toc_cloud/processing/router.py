"""Thin auto-routing entry: runs one lightweight probe round and dispatches to simple or complex line."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .complex_locator import _initial_probe_pages, _probe_pages_batch


@dataclass
class RouteDecision:
    route: str  # "simple" | "complex"
    reason: str
    offset: int | None = None
    seed: dict[str, Any] | None = None


def decide_route_from_probe(
    obs: dict[int, int | None],
    toc_marks: set[int],
    total_pages: int,
) -> tuple[str, str, int | None]:
    """Pure routing decision from Round-0 probe observations."""
    if not any(isinstance(v, int) for v in obs.values()):
        return "complex", "首轮抽样无印刷阿拉伯页码，转复杂线校验", None

    body_pts = [(p, v) for p, v in sorted(obs.items()) if isinstance(v, int) and p not in toc_marks]
    if len(body_pts) < 3:
        return "complex", f"有效正文锚点不足({len(body_pts)}<3)，转复杂线", None

    offsets = {p - v for p, v in body_pts}
    if len(offsets) != 1:
        return "complex", f"检测到多偏移跳变({sorted(offsets)})，转复杂线", None

    offset = next(iter(offsets))
    max_front = max(40, int(total_pages * 0.25))
    if offset <= 0 or offset > max_front:
        return "complex", f"前置偏移异常(offset={offset}, 上限={max_front})，转复杂线", None

    trailing_cut = int(total_pages * 0.95)
    late_toc = sorted(
        m
        for m in toc_marks
        if m > offset
        and not (
            m >= trailing_cut
            and isinstance(obs.get(m), int)
            and (m - obs[m]) == offset
        )
    )
    if late_toc:
        return "complex", f"检测到正文后目录标记({late_toc})，转复杂线", None

    return "simple", f"单册偏移一致(offset=+{offset}, 命中{len(body_pts)}点)，走简单快车道", offset


def probe_and_route(
    pdf_path: Path,
    total_pages: int,
    out_dir: Path,
    call_llm: Callable[[str, str, list[Path]], str],
    *,
    max_workers: int = 32,
    logger: Callable[[str], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> RouteDecision:
    """Run Round-0 probe once and decide simple vs complex; seed is always reusable by complex_locator."""
    out_dir.mkdir(parents=True, exist_ok=True)
    obs: dict[int, int | None] = {}
    locations: dict[int, str] = {}
    toc_marks: set[int] = set()
    pages = sorted({1, total_pages, *_initial_probe_pages(total_pages)})

    for start in range(0, len(pages), 24):
        if should_stop and should_stop():
            raise RuntimeError("用户请求停止")
        chunk = pages[start : start + 24]
        result = _probe_pages_batch(
            pdf_path,
            chunk,
            out_dir,
            call_llm,
            stage_label="自动路由探针",
            round_tag=f"r0_{start}",
            learn=True,
            locations=locations,
            toc_marks=toc_marks,
            max_workers=max_workers,
        )
        if set(result) != set(chunk):
            raise ValueError("自动路由探针返回不完整")
        obs.update(result)

    seed = {
        "obs": dict(obs),
        "locations": dict(locations),
        "toc_marks": set(toc_marks),
        "toc_checked_pages": set(obs.keys()),
    }
    route, reason, offset = decide_route_from_probe(obs, toc_marks, total_pages)
    if logger:
        logger(f"[自动路由] 判定={route} | {reason}")
    return RouteDecision(route=route, reason=reason, offset=offset, seed=seed)
