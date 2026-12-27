"""处理层：云端网格定位、长图切片识别、S2 审查与书签写入。"""

from __future__ import annotations

from typing import Any

_EXPORTS = {
    "build_cloud_page_map": "..processing.cloud_locator",
    "locate_toc_pages_across_gaps": "..processing.cloud_locator",
    "append_llm_trace": "..processing.llm_client",
    "chat_with_images": "..processing.llm_client",
    "run_pipeline": "..processing.pipeline",
    "apply_toc": "..processing.toc_apply",
    "parse_toc_markdown": "..processing.toc_apply",
    "fold_brief_toc_if_present": "..processing.toc_recognition",
    "recognize_two_stage": "..processing.toc_recognition",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    return getattr(import_module(module_name, __package__), name)
