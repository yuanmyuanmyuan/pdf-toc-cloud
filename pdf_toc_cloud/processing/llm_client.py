from __future__ import annotations

import base64
import json
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter

_TRACE_WRITE_LOCK = threading.Lock()
_CONCURRENCY_LOCK = threading.Lock()
_GLOBAL_CONCURRENCY_LIMIT = 32
_GLOBAL_API_SEMAPHORE = threading.BoundedSemaphore(_GLOBAL_CONCURRENCY_LIMIT)
_HTTP_SESSION = requests.Session()
_HTTP_ADAPTER = HTTPAdapter(pool_connections=36, pool_maxsize=36)
_HTTP_SESSION.mount("https://", _HTTP_ADAPTER)
_HTTP_SESSION.mount("http://", _HTTP_ADAPTER)


def configure_concurrency(limit: int) -> None:
    """Update the process-wide LLM concurrency semaphore and HTTP connection pool size."""
    global _GLOBAL_CONCURRENCY_LIMIT, _GLOBAL_API_SEMAPHORE, _HTTP_ADAPTER
    target = max(1, int(limit or 1))
    with _CONCURRENCY_LOCK:
        if target == _GLOBAL_CONCURRENCY_LIMIT:
            return
        _GLOBAL_CONCURRENCY_LIMIT = target
        _GLOBAL_API_SEMAPHORE = threading.BoundedSemaphore(target)
        pool_size = max(target + 4, 16)
        _HTTP_ADAPTER = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
        _HTTP_SESSION.mount("https://", _HTTP_ADAPTER)
        _HTTP_SESSION.mount("http://", _HTTP_ADAPTER)

_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", flags=re.I | re.S)


def parse_json_object(raw: str) -> dict[str, Any]:
    """Extract and parse a JSON object from model output, tolerating optional markdown code fences."""
    cleaned = _FENCE_RE.sub("", (raw or "").strip()).strip()
    if not cleaned:
        raise ValueError("模型返回为空，无法解析 JSON 对象")
    try:
        parsed = json.loads(cleaned)
    except ValueError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start < 0 or end <= start:
            raise ValueError(f"模型未返回有效 JSON 对象: {cleaned[:300]}")
        parsed = json.loads(cleaned[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError(f"期望 JSON 对象，实际得到 {type(parsed).__name__}")
    return parsed


def image_to_data_url(path: Path, *, jpeg_quality: int = 85, max_side: int = 1680) -> str:
    """Encode image as high-quality JPEG data URL (capped at max_side px) with PNG fallback."""
    suffix = path.suffix.lower()
    if suffix in (".jpg", ".jpeg") and max_side <= 0:
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:image/jpeg;base64,{data}"
    if suffix in (".png", ".jpg", ".jpeg"):
        try:
            try:
                import pymupdf as fitz
            except ImportError:
                import fitz  # type: ignore[no-redef]
            pix = fitz.Pixmap(str(path))
            if pix.n > 3:
                pix = fitz.Pixmap(fitz.csRGB, pix)
            longest = max(pix.width, pix.height)
            if max_side > 0 and longest > max_side:
                from io import BytesIO
                from PIL import Image

                scale = max_side / float(longest)
                new_w = max(1, int(round(pix.width * scale)))
                new_h = max(1, int(round(pix.height * scale)))
                img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
                buf = BytesIO()
                img.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
                data = base64.b64encode(buf.getvalue()).decode("ascii")
                return f"data:image/jpeg;base64,{data}"
            if suffix in (".jpg", ".jpeg"):
                data = base64.b64encode(path.read_bytes()).decode("ascii")
                return f"data:image/jpeg;base64,{data}"
            jpg_bytes = pix.tobytes("jpeg", jpg_quality=jpeg_quality)
            if jpg_bytes and len(jpg_bytes) < path.stat().st_size:
                data = base64.b64encode(jpg_bytes).decode("ascii")
                return f"data:image/jpeg;base64,{data}"
        except Exception:
            pass
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    mime = "image/jpeg" if suffix in (".jpg", ".jpeg") else "image/png"
    return f"data:{mime};base64,{data}"


def _post_chat_request(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    *,
    timeout_sec: int,
    use_global_semaphore: bool,
) -> requests.Response:
    body = json.dumps(payload, ensure_ascii=False)
    if use_global_semaphore:
        with _GLOBAL_API_SEMAPHORE:
            return _HTTP_SESSION.post(url, headers=headers, data=body.encode("utf-8"), timeout=(60, timeout_sec))
    return _HTTP_SESSION.post(url, headers=headers, data=body.encode("utf-8"), timeout=(60, timeout_sec))


def chat_with_images(
    api_base: str,
    api_key: str,
    model: str,
    prompt: str,
    image_paths: list[Path],
    timeout_sec: int = 900,
    enable_thinking: bool | None = None,
    use_global_semaphore: bool = True,
    system_prompt: str | None = None,
    json_mode: bool = False,
    max_retries: int = 3,
) -> str:
    url = f"{api_base.rstrip('/')}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for p in image_paths:
        # Anchor sheets (both round probes and toc rechecks) are already sized for small printed digits.
        url_data = image_to_data_url(p, max_side=0) if p.match("anchor_*_b*.jpg") else image_to_data_url(p)
        content.append({"type": "image_url", "image_url": {"url": url_data}})

    messages: list[dict[str, Any]] = []
    if system_prompt and system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})
    messages.append({"role": "user", "content": content})

    payload: dict[str, Any] = {"model": model, "temperature": 0.0, "messages": messages}
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    if enable_thinking is not None:
        base_lower = api_base.lower()
        if "deepseek" in base_lower:
            payload["thinking"] = {"type": "enabled" if enable_thinking else "disabled"}
        elif "dashscope" in base_lower:
            payload["enable_thinking"] = enable_thinking
        elif not enable_thinking:
            payload["reasoning_effort"] = "none"

    attempts = max(1, int(max_retries))
    last_exc: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            resp = _post_chat_request(
                url,
                headers,
                payload,
                timeout_sec=timeout_sec,
                use_global_semaphore=use_global_semaphore,
            )
        except requests.RequestException as exc:
            last_exc = exc
            if attempt < attempts:
                time.sleep(min(2 ** (attempt - 1), 4))
                continue
            raise RuntimeError(f"LLM network error after {attempts} attempts: {exc}") from exc

        if resp.status_code == 400 and "response_format" in payload and "response_format" in (resp.text or "").lower():
            payload.pop("response_format", None)
            resp = _post_chat_request(
                url,
                headers,
                payload,
                timeout_sec=timeout_sec,
                use_global_semaphore=use_global_semaphore,
            )

        if resp.status_code == 400 and "reasoning_effort" in payload and "reasoning_effort" in (resp.text or "").lower():
            payload.pop("reasoning_effort", None)
            resp = _post_chat_request(
                url,
                headers,
                payload,
                timeout_sec=timeout_sec,
                use_global_semaphore=use_global_semaphore,
            )

        if resp.status_code in _RETRYABLE_STATUS_CODES and attempt < attempts:
            last_exc = RuntimeError(f"HTTP {resp.status_code} {resp.reason}")
            time.sleep(min(2 ** (attempt - 1), 4))
            continue

        if resp.status_code >= 400:
            raise RuntimeError(f"LLM request failed: {resp.status_code} {resp.reason}; body={resp.text[:2000]}")

        data = resp.json()
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise RuntimeError(f"LLM returned empty choices: {str(data)[:500]}")
        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        text = message.get("content") if isinstance(message, dict) else None
        if not isinstance(text, str):
            raise RuntimeError(f"LLM returned non-string message content: {str(choices[0])[:500]}")
        return text.strip()

    raise RuntimeError(f"LLM request failed after {attempts} attempts: {last_exc}")


def append_llm_trace(
    trace_path: Path,
    stage: str,
    api_base: str,
    model: str,
    prompt: str,
    reply: str,
    image_paths: list[Path],
    event: str = "完成",
) -> None:
    lines = [
        f"## {stage} [{event}]",
        f"- 时间: {datetime.now().isoformat(timespec='seconds')} | 模型: {model} | 图片数: {len(image_paths)}",
        "### Prompt",
        "```text",
        (prompt or "").rstrip(),
        "```",
        "### Reply",
        "```text",
        (reply or "").rstrip(),
        "```",
        "",
    ]
    with _TRACE_WRITE_LOCK:
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        prefix = "# LLM Trace\n\n" if not trace_path.exists() else ""
        with trace_path.open("a", encoding="utf-8") as f:
            f.write(prefix + "\n".join(lines) + "\n")
