"""核心层：跨层数据契约（models）与批处理总调度（scheduler）。"""

from __future__ import annotations

from typing import Any

_EXPORTS = {
    "BookSpec": "..core.models",
    "PageSpan": "..core.models",
    "PdfJobResult": "..core.models",
    "RenderProfile": "..core.models",
    "StageTimer": "..core.models",
    "TocEntry": "..core.models",
    "VolumeSpec": "..core.models",
    "analyze_span_gaps": "..core.models",
    "extract_physical_gaps": "..core.models",
    "extract_spans_from_page_map": "..core.models",
    "load_page_map": "..core.models",
    "map_printed_page_in_spans": "..core.models",
    "map_toc_items_to_physical": "..core.models",
    "merge_page_spans": "..core.models",
    "resolve_printed_page": "..core.models",
    "run_batch": "..core.scheduler",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    return getattr(import_module(module_name, __package__), name)
