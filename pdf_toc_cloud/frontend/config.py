from __future__ import annotations

import json
import re
import shutil
import sys
from collections.abc import Callable
from pathlib import Path

from ..processing.llm_client import append_llm_trace, chat_with_images

DEFAULT_API_BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_STAGE1_MODEL = "qwen3-vl-plus"
DEFAULT_LLM_TIMEOUT_SEC = 900
DEFAULT_GLOBAL_CONCURRENCY = 32
DEFAULT_PIPELINE_MODE = "auto"
VALID_PIPELINE_MODES = ("auto", "simple", "complex")

DEFAULT_CONFIG: dict[str, object] = {
    "api_base": DEFAULT_API_BASE,
    "api_key": "",
    "model": DEFAULT_STAGE1_MODEL,
    "pipeline_mode": DEFAULT_PIPELINE_MODE,
    "global_concurrency": DEFAULT_GLOBAL_CONCURRENCY,
    "llm_timeout_sec": DEFAULT_LLM_TIMEOUT_SEC,
    "retain_intermediates": True,
}


def normalize_pipeline_mode(value: object, default: str = DEFAULT_PIPELINE_MODE) -> str:
    mode = str(value or "").strip().lower()
    return mode if mode in VALID_PIPELINE_MODES else default


PACKAGE_ROOT = Path(__file__).resolve().parent.parent
CORE_DIR = PACKAGE_ROOT / "core"


def _resolve_runtime_config_root() -> Path:
    if getattr(sys, "frozen", False):
        if sys.platform == "darwin":
            return Path.home() / ".pdf_toc_cloud"
        return Path(sys.executable).resolve().parent
    return CORE_DIR


RUNTIME_CONFIG_DIR = _resolve_runtime_config_root()
ACTIVE_LLM_CONFIG_PATH = RUNTIME_CONFIG_DIR / "llm.json"
LLM_DATA_DIR = RUNTIME_CONFIG_DIR / "llm_data"
BACKUP_LLM_CONFIG_PATH = LLM_DATA_DIR / "backup_llm.json"
_INVALID_FILENAME_RE = re.compile(r'[\\/:*?"<>|]+')


def backup_active_config() -> Path | None:
    """Copy the currently active core/llm.json into core/llm_data/backup_llm.json."""
    LLM_DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not ACTIVE_LLM_CONFIG_PATH.exists():
        return None
    shutil.copy2(ACTIVE_LLM_CONFIG_PATH, BACKUP_LLM_CONFIG_PATH)
    return BACKUP_LLM_CONFIG_PATH


def sanitize_config_name(name: str) -> str:
    cleaned = _INVALID_FILENAME_RE.sub("_", (name or "").strip()).strip(" .")
    if not cleaned:
        raise ValueError("配置名称不能为空")
    if not cleaned.lower().endswith(".json"):
        cleaned += ".json"
    return cleaned


def mask_api_key(key: str) -> str:
    value = (key or "").strip()
    if not value:
        return "(空)"
    prefix = value[:3] if len(value) >= 3 else value[:1]
    return f"{prefix}***({len(value)}位)"


def _candidate_config_paths() -> list[Path]:
    return [
        ACTIVE_LLM_CONFIG_PATH,
        PACKAGE_ROOT / "llm.json",
        Path.cwd() / "llm.json",
    ]


def load_api_config(config_path: Path | None = None) -> dict[str, object]:
    """Load VLM and runtime config, filling any missing fields with DEFAULT_CONFIG."""
    candidates = [config_path] if config_path is not None else _candidate_config_paths()
    loaded: dict[str, object] = {}
    source: str | None = None

    for p in candidates:
        if p is None or not p.exists():
            continue
        try:
            raw = json.loads(p.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        if not isinstance(raw, dict):
            continue
        got_any = False
        for key in ("api_base", "api_key", "model", "pipeline_mode"):
            v = raw.get(key)
            if isinstance(v, str) and v.strip():
                loaded.setdefault(key, v.strip())
                got_any = True
        retain_intermediates = raw.get("retain_intermediates")
        if isinstance(retain_intermediates, bool):
            loaded.setdefault("retain_intermediates", retain_intermediates)
            got_any = True
        for int_key in ("llm_timeout_sec", "global_concurrency", "max_workers"):
            v = raw.get(int_key)
            if isinstance(v, int) and v > 0:
                loaded.setdefault(int_key, v)
                got_any = True
        if got_any and source is None:
            source = str(p)

    cfg: dict[str, object] = dict(DEFAULT_CONFIG)
    cfg.update(loaded)
    cfg["pipeline_mode"] = normalize_pipeline_mode(cfg.get("pipeline_mode"))
    cfg["global_concurrency"] = resolve_concurrency(loaded, default=DEFAULT_GLOBAL_CONCURRENCY)
    if source:
        cfg["_source"] = source
    return cfg


def resolve_concurrency(cfg: dict[str, object], default: int = DEFAULT_GLOBAL_CONCURRENCY) -> int:
    raw = cfg.get("global_concurrency") or cfg.get("max_workers") or default
    try:
        return max(1, int(raw))
    except (TypeError, ValueError):
        return default


def save_api_config(
    *,
    api_base: str,
    api_key: str,
    model: str,
    llm_timeout_sec: int,
    retain_intermediates: bool,
    global_concurrency: int | None = None,
    pipeline_mode: str = DEFAULT_PIPELINE_MODE,
    target_path: Path | None = None,
) -> Path:
    p = target_path or ACTIVE_LLM_CONFIG_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    cfg: dict[str, object] = dict(DEFAULT_CONFIG)
    if p.exists():
        try:
            raw = json.loads(p.read_text(encoding="utf-8-sig"))
            if isinstance(raw, dict):
                cfg.update(raw)
        except Exception:
            pass
    cfg.update(
        {
            "api_base": api_base.strip() or DEFAULT_API_BASE,
            "api_key": api_key.strip(),
            "model": model.strip() or DEFAULT_STAGE1_MODEL,
            "pipeline_mode": normalize_pipeline_mode(pipeline_mode),
            "global_concurrency": int(global_concurrency)
            if (global_concurrency and global_concurrency > 0)
            else DEFAULT_GLOBAL_CONCURRENCY,
            "llm_timeout_sec": int(llm_timeout_sec),
            "retain_intermediates": bool(retain_intermediates),
        }
    )
    for transient_key in ("pdf", "input_dir", "out_dir", "s2_mode", "toc_range_mode", "content_api_base", "content_api_key", "content_model"):
        cfg.pop(transient_key, None)
    p.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def make_llm_caller(
    work_dir: Path,
    *,
    api_base: str,
    api_key: str,
    model: str,
    timeout_sec: int,
) -> Callable[[str, str, list[Path]], str]:
    trace_path = work_dir / "llm_trace.md"

    def call_llm(
        stage: str,
        prompt: str,
        image_paths: list[Path],
        *,
        system_prompt: str | None = None,
        json_mode: bool = True,
    ) -> str:
        base = api_base.strip()
        key = api_key.strip()
        mdl = model.strip()
        try:
            reply = chat_with_images(
                api_base=base,
                api_key=key,
                model=mdl,
                prompt=prompt,
                image_paths=image_paths,
                timeout_sec=timeout_sec,
                enable_thinking=False,
                system_prompt=system_prompt,
                json_mode=json_mode,
            )
        except Exception as exc:
            append_llm_trace(
                trace_path=trace_path,
                stage=stage,
                api_base=base,
                model=mdl,
                prompt=prompt,
                reply=f"{type(exc).__name__}: {exc}",
                image_paths=image_paths,
                event="异常",
            )
            raise
        append_llm_trace(
            trace_path=trace_path,
            stage=stage,
            api_base=base,
            model=mdl,
            prompt=prompt,
            reply=reply,
            image_paths=image_paths,
            event="完成",
        )
        return reply

    return call_llm
