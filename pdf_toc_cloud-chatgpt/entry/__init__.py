"""预处理与安全入口层：书签评估、安全门禁、附件清理与云端锚点建模。"""

from __future__ import annotations

from typing import Any

_EXPORTS = {
    "clean_target_attachments_in_place": "..entry.attachments",
    "pdf_page_count": "..entry.attachments",
    "toc_item_stats": "..entry.attachments",
    "check_pdf_safety": "..entry.pdf_normalizer",
    "detect_2up_spread_pdf": "..entry.pdf_normalizer",
    "detect_vertical_text_pdf": "..entry.pdf_normalizer",
    "normalized_scale": "..entry.pdf_normalizer",
    "default_toc_threshold": "..entry.triage",
    "run_triage": "..entry.triage",
    "should_process_toc": "..entry.triage",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    return getattr(import_module(module_name, __package__), name)
