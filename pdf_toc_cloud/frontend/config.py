from __future__ import annotations

import json
import re
import shutil
from collections.abc import Callable
from pathlib import Path

from pdf_toc_cloud.processing.llm_client import append_llm_trace, chat_with_images

DEFAULT_API_BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_STAGE1_MODEL = "qwen3-vl-plus"
DEFAULT_STAGE2_MODEL = "qwen3.7-flash"
DEFAULT_LLM_TIMEOUT_SEC = 900
DEFAULT_GLOBAL_CONCURRENCY = 32
DEFAULT_S2_MODE = "auto"
DEFAULT_TOC_RANGE_MODE = "auto"
VALID_S2_MODES = ("off", "auto", "always")

DEFAULT_CONFIG: dict[str, object] = {
    "api_base": DEFAULT_API_BASE,
    "api_key": "",
    "model": DEFAULT_STAGE1_MODEL,
    "content_api_base": DEFAULT_API_BASE,
    "content_api_key": "",
    "content_model": DEFAULT_STAGE2_MODEL,
    "s2_mode": DEFAULT_S2_MODE,
    "toc_range_mode": DEFAULT_TOC_RANGE_MODE,
    "global_concurrency": DEFAULT_GLOBAL_CONCURRENCY,
    "llm_timeout_sec": DEFAULT_LLM_TIMEOUT_SEC,
    "retain_intermediates": True,
}


def normalize_s2_mode(value: object, default: str = DEFAULT_S2_MODE) -> str:
    mode = str(value or "").strip().lower()
    return mode if mode in VALID_S2_MODES else default

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
CORE_DIR = PACKAGE_ROOT / "core"
ACTIVE_LLM_CONFIG_PATH = CORE_DIR / "llm.json"
LLM_DATA_DIR = CORE_DIR / "llm_data"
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
    """Load stage-1, stage-2, and runtime config, filling any missing fields with DEFAULT_CONFIG."""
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
        for key in (
            "api_base",
            "api_key",
            "model",
            "content_api_base",
            "content_api_key",
            "content_model",
            "toc_range_mode",
            "s2_mode",
        ):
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
    cfg["s2_mode"] = normalize_s2_mode(cfg.get("s2_mode"))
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
    content_api_base: str,
    content_api_key: str,
    content_model: str,
    llm_timeout_sec: int,
    retain_intermediates: bool,
    global_concurrency: int | None = None,
    s2_mode: str = DEFAULT_S2_MODE,
    toc_range_mode: str = DEFAULT_TOC_RANGE_MODE,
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
            "content_api_base": content_api_base.strip() or DEFAULT_API_BASE,
            "content_api_key": content_api_key.strip(),
            "content_model": content_model.strip() or DEFAULT_STAGE2_MODEL,
            "s2_mode": normalize_s2_mode(s2_mode),
            "toc_range_mode": (toc_range_mode or DEFAULT_TOC_RANGE_MODE).strip().lower(),
            "global_concurrency": int(global_concurrency) if (global_concurrency and global_concurrency > 0) else DEFAULT_GLOBAL_CONCURRENCY,
            "llm_timeout_sec": int(llm_timeout_sec),
            "retain_intermediates": bool(retain_intermediates),
        }
    )
    for transient_path_key in ("pdf", "input_dir", "out_dir"):
        cfg.pop(transient_path_key, None)
    p.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def make_llm_callers(
    work_dir: Path,
    *,
    api_base: str,
    api_key: str,
    model: str,
    content_api_base: str,
    content_api_key: str,
    content_model: str,
    timeout_sec: int,
) -> tuple[Callable[[str, str, list[Path]], str], Callable[[str, str, list[Path]], str]]:
    trace_path = work_dir / "llm_trace.md"

    def _invoke(
        base: str,
        key: str,
        mdl: str,
        stage: str,
        prompt: str,
        image_paths: list[Path],
        *,
        system_prompt: str | None = None,
        json_mode: bool = True,
    ) -> str:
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

    def call_llm(
        stage: str,
        prompt: str,
        image_paths: list[Path],
        *,
        system_prompt: str | None = None,
        json_mode: bool = True,
    ) -> str:
        return _invoke(
            api_base.strip(),
            api_key.strip(),
            model.strip(),
            stage,
            prompt,
            image_paths,
            system_prompt=system_prompt,
            json_mode=json_mode,
        )

    def call_content_llm(
        stage: str,
        prompt: str,
        image_paths: list[Path],
        *,
        system_prompt: str | None = None,
        json_mode: bool = True,
    ) -> str:
        c_base = content_api_base.strip()
        c_key = content_api_key.strip()
        c_model = content_model.strip()
        if not c_base or not c_key or not c_model:
            raise RuntimeError("请完整填写二阶段API地址、API密钥和模型")
        return _invoke(
            c_base,
            c_key,
            c_model,
            stage,
            prompt,
            image_paths,
            system_prompt=system_prompt,
            json_mode=json_mode,
        )

    return call_llm, call_content_llm
