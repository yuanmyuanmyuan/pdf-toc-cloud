"""处理层：云端网格定位、长图切片识别、S2 审查与书签写入。"""

from __future__ import annotations

from typing import Any

_EXPORTS = {
    "build_cloud_page_map": "pdf_toc_cloud.processing.cloud_locator",
    "locate_toc_pages_across_gaps": "pdf_toc_cloud.processing.cloud_locator",
    "locate_toc_range_via_grid": "pdf_toc_cloud.processing.cloud_locator",
    "append_llm_trace": "pdf_toc_cloud.processing.llm_client",
    "chat_with_images": "pdf_toc_cloud.processing.llm_client",
    "run_pipeline": "pdf_toc_cloud.processing.pipeline",
    "apply_toc": "pdf_toc_cloud.processing.toc_apply",
    "parse_toc_markdown": "pdf_toc_cloud.processing.toc_apply",
    "fold_brief_toc_if_present": "pdf_toc_cloud.processing.toc_recognition",
    "recognize_two_stage": "pdf_toc_cloud.processing.toc_recognition",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    return getattr(import_module(module_name), name)
