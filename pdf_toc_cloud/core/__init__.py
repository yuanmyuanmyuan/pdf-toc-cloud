"""核心层：跨层数据契约（models）与批处理总调度（scheduler）。"""

from __future__ import annotations

from typing import Any

_EXPORTS = {
    "BookSpec": "pdf_toc_cloud.core.models",
    "PageSpan": "pdf_toc_cloud.core.models",
    "PdfJobResult": "pdf_toc_cloud.core.models",
    "RenderProfile": "pdf_toc_cloud.core.models",
    "StageTimer": "pdf_toc_cloud.core.models",
    "TocEntry": "pdf_toc_cloud.core.models",
    "VolumeSpec": "pdf_toc_cloud.core.models",
    "analyze_span_gaps": "pdf_toc_cloud.core.models",
    "extract_physical_gaps": "pdf_toc_cloud.core.models",
    "extract_spans_from_page_map": "pdf_toc_cloud.core.models",
    "load_page_map": "pdf_toc_cloud.core.models",
    "map_printed_page_in_spans": "pdf_toc_cloud.core.models",
    "map_toc_items_to_physical": "pdf_toc_cloud.core.models",
    "merge_page_spans": "pdf_toc_cloud.core.models",
    "resolve_printed_page": "pdf_toc_cloud.core.models",
    "run_batch": "pdf_toc_cloud.core.scheduler",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    return getattr(import_module(module_name), name)
