from __future__ import annotations

from collections import deque
from datetime import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from typing import Any

try:
    import pymupdf as fitz
except ImportError:
    import fitz  # type: ignore[no-redef]

from ..core.models import BookSpec, PdfJobResult
from ..core.scheduler import run_batch
from . import config as config_mod
from .reporting import (
    book_work_dir,
    find_duplicate_output_names,
    output_pdf_path,
    write_reports,
)

_TIMING_PAIR_RE = re.compile(r"([a-zA-Z0-9_]+)=([0-9]+(?:\.[0-9]+)?)s")
_TOC_ITEMS_RE = re.compile(r"toc_items=(\d+)")


def _parse_int(value: Any, default: int, minimum: int = 1) -> int:
    try:
        parsed = int(value)
        return max(minimum, parsed)
    except (TypeError, ValueError):
        return default


def _read_json_file(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        return raw if isinstance(raw, dict) else None
    except Exception:
        return None


class WebAppController:
    """Thread-safe controller backing the local WebView / browser frontend."""

    def __init__(self, *, max_logs: int = 600) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None

        self._version: int = 1
        self._running: bool = False
        self._mode: str = "process"
        self._started_at: float | None = None
        self._finished_at: float | None = None
        self._out_dir: str = ""
        self._next_book_id: int = 1
        self._active_book_idx: int | None = None
        self._books: list[dict[str, Any]] = []
        self._history: list[dict[str, Any]] = []
        self._logs: deque[str] = deque(maxlen=max_logs)

    # ------------------------------------------------------------------
    # Config & presets
    # ------------------------------------------------------------------

    def list_presets(self) -> list[dict[str, str]]:
        data_dir = config_mod.LLM_DATA_DIR
        if not data_dir.exists():
            return []
        presets: list[dict[str, str]] = []
        for p in sorted(data_dir.glob("*.json"), key=lambda x: x.name.casefold()):
            if p.is_file():
                presets.append({"name": p.name, "path": str(p)})
        return presets

    def get_config(self) -> dict[str, Any]:
        cfg = config_mod.load_api_config()
        return {
            "config": cfg,
            "presets": self.list_presets(),
            "active_path": str(config_mod.ACTIVE_LLM_CONFIG_PATH),
            "presets_dir": str(config_mod.LLM_DATA_DIR),
        }

    def save_config(self, payload: dict[str, Any], preset_name: str | None = None) -> dict[str, Any]:
        target_path: Path | None = None
        if preset_name and str(preset_name).strip():
            safe_name = config_mod.sanitize_config_name(str(preset_name))
            config_mod.LLM_DATA_DIR.mkdir(parents=True, exist_ok=True)
            target_path = config_mod.LLM_DATA_DIR / safe_name

        saved_path = config_mod.save_api_config(
            api_base=str(payload.get("api_base", config_mod.DEFAULT_API_BASE)),
            api_key=str(payload.get("api_key", "")),
            model=str(payload.get("model", config_mod.DEFAULT_STAGE1_MODEL)),
            llm_timeout_sec=_parse_int(
                payload.get("llm_timeout_sec"), config_mod.DEFAULT_LLM_TIMEOUT_SEC, minimum=10
            ),
            retain_intermediates=bool(payload.get("retain_intermediates", True)),
            global_concurrency=_parse_int(
                payload.get("global_concurrency"), config_mod.DEFAULT_GLOBAL_CONCURRENCY, minimum=1
            ),
            pipeline_mode=config_mod.normalize_pipeline_mode(
                payload.get("pipeline_mode", config_mod.DEFAULT_PIPELINE_MODE)
            ),
            target_path=target_path,
        )
        res = self.get_config()
        res["saved_path"] = str(saved_path)
        return res

    def load_preset(self, preset_name: str) -> dict[str, Any]:
        name = (preset_name or "").strip()
        if not name or "/" in name or "\\" in name or ".." in name:
            raise ValueError("无效的预设名称")
        data_dir = config_mod.LLM_DATA_DIR.resolve()
        preset_path = (data_dir / name).resolve()
        if preset_path.parent != data_dir or not preset_path.is_file():
            raise FileNotFoundError(f"预设文件不存在: {name}")

        raw = _read_json_file(preset_path)
        if raw is None:
            raise ValueError(f"预设文件不是有效的 JSON 对象: {name}")

        backup_path = config_mod.backup_active_config()
        config_mod.save_api_config(
            api_base=str(raw.get("api_base", config_mod.DEFAULT_API_BASE)),
            api_key=str(raw.get("api_key", "")),
            model=str(raw.get("model", config_mod.DEFAULT_STAGE1_MODEL)),
            llm_timeout_sec=_parse_int(
                raw.get("llm_timeout_sec"), config_mod.DEFAULT_LLM_TIMEOUT_SEC, minimum=10
            ),
            retain_intermediates=bool(raw.get("retain_intermediates", True)),
            global_concurrency=_parse_int(
                raw.get("global_concurrency") or raw.get("max_workers"),
                config_mod.DEFAULT_GLOBAL_CONCURRENCY,
                minimum=1,
            ),
            pipeline_mode=config_mod.normalize_pipeline_mode(
                raw.get("pipeline_mode", config_mod.DEFAULT_PIPELINE_MODE)
            ),
            target_path=config_mod.ACTIVE_LLM_CONFIG_PATH,
        )
        res = self.get_config()
        res["loaded_preset"] = name
        res["backup_path"] = str(backup_path) if backup_path else None
        return res

    # ------------------------------------------------------------------
    # Batch execution & live status
    # ------------------------------------------------------------------

    def _notify_locked(self) -> None:
        self._version += 1
        self._cond.notify_all()

    def _append_log_locked(self, message: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self._logs.append(f"[{ts}] {message}")

    def _record_history_locked(self, book: dict[str, Any]) -> None:
        entry = dict(book)
        entry["finished_at"] = datetime.now().strftime("%H:%M:%S")
        self._history = [h for h in self._history if h.get("id") != entry["id"]]
        self._history.insert(0, entry)
        if len(self._history) > 500:
            self._history = self._history[:500]

    def clear_history(self) -> dict[str, Any]:
        with self._lock:
            self._history.clear()
            self._notify_locked()
            return self.get_snapshot_locked()

    def _handle_log(self, message: str) -> None:
        text = str(message).strip()
        if not text:
            return
        with self._lock:
            self._append_log_locked(text)
            if self._active_book_idx is not None and 1 <= self._active_book_idx <= len(self._books):
                book = self._books[self._active_book_idx - 1]
                if "[自动路由]" in text:
                    book["stage"] = "route_probe"
                elif "[简单偏移]" in text:
                    book["stage"] = "simple_probe"
                elif "[页码骨架]" in text or "[页码位置]" in text:
                    book["stage"] = "complex_skeleton"
                elif "[云端网格定位]" in text or "[简单网格定位]" in text:
                    book["stage"] = "grid_locate"
                elif "[整页目录识别]" in text:
                    book["stage"] = "page_tree"
                elif "[切片目录识别]" in text:
                    book["stage"] = "s1_extract"
                elif "[耗时明细]" in text:
                    parsed_timings: dict[str, float] = {}
                    for k, v in _TIMING_PAIR_RE.findall(text):
                        try:
                            parsed_timings[k] = round(float(v), 2)
                        except ValueError:
                            pass
                    if parsed_timings:
                        book["timings"] = parsed_timings
            self._notify_locked()

    def _find_book_locked(self, book_id: int) -> dict[str, Any] | None:
        for b in self._books:
            if b.get("id") == book_id:
                return dict(b)
        for h in self._history:
            if h.get("id") == book_id:
                return dict(h)
        return None

    def retry_book_complex(self, book_id: int) -> dict[str, Any]:
        """Re-run a single book from current batch or history using the complex line."""
        with self._lock:
            if self._running:
                raise RuntimeError("已有任务正在运行，请先等待完成或点击停止")
            book = self._find_book_locked(book_id)
            if book is None:
                raise KeyError(f"未找到编号为 {book_id} 的书籍记录")
            out_dir = self._out_dir
            if not out_dir and book.get("output"):
                out_dir = str(Path(book["output"]).parent)
        source_path = str(book.get("source") or "").strip()
        if not source_path or not Path(source_path).is_file():
            raise FileNotFoundError(f"源文件不存在: {source_path}")
        if not out_dir:
            raise ValueError("无法确定输出根目录")
        return self.start_task(
            {
                "input_mode": "pdf",
                "input_path": source_path,
                "out_dir": out_dir,
                "mode": "process",
                "pipeline_mode": "complex",
                "force": True,
                "retain_intermediates": True,
            }
        )

    def start_task(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if self._running:
                raise RuntimeError("已有任务正在运行，请先等待完成或点击停止")

        input_mode = str(payload.get("input_mode", "pdf") or "pdf").strip().lower()
        input_path_raw = str(payload.get("input_path", "") or "").strip()
        out_dir_raw = str(payload.get("out_dir", "") or "").strip()
        mode = str(payload.get("mode", "process") or "process").strip().lower()
        triage_only = mode == "preprocess"
        force = bool(payload.get("force", False))
        retain_intermediates = bool(payload.get("retain_intermediates", True))
        clean_attachments = bool(payload.get("clean_attachments", False))

        if not input_path_raw:
            raise ValueError("请选择单个 PDF 文件或待处理目录")
        if not out_dir_raw:
            raise ValueError("请选择输出根目录")

        input_path = Path(input_path_raw).expanduser().resolve()
        out_root = Path(out_dir_raw).expanduser().resolve()

        if input_mode == "pdf":
            if not input_path.is_file() or input_path.suffix.lower() != ".pdf":
                raise ValueError(f"无效的 PDF 文件: {input_path}")
            pdfs = [input_path]
            base_dir = input_path.parent
        else:
            if not input_path.is_dir():
                raise ValueError(f"无效的输入目录: {input_path}")
            pdfs = sorted(input_path.rglob("*.pdf"))
            base_dir = input_path

        if not pdfs:
            raise ValueError(f"未在路径下找到任何 PDF 文件: {input_path}")

        duplicate_groups = find_duplicate_output_names(pdfs)
        if duplicate_groups:
            dup_names = ", ".join(paths[0].name for paths in duplicate_groups[:5])
            raise ValueError(f"存在同名 PDF（输出到根目录会互相覆盖）: {dup_names}")

        cfg = config_mod.load_api_config()
        overrides = payload.get("config")
        if isinstance(overrides, dict):
            cfg.update({k: v for k, v in overrides.items() if v is not None})

        api_base = str(cfg.get("api_base", config_mod.DEFAULT_API_BASE))
        api_key = str(cfg.get("api_key", "")).strip()
        model = str(cfg.get("model", config_mod.DEFAULT_STAGE1_MODEL))
        timeout_sec = _parse_int(cfg.get("llm_timeout_sec"), config_mod.DEFAULT_LLM_TIMEOUT_SEC, minimum=10)
        concurrency = config_mod.resolve_concurrency(cfg)
        pipeline_mode = config_mod.normalize_pipeline_mode(
            payload.get("pipeline_mode") or cfg.get("pipeline_mode")
        )

        if not triage_only and not api_key:
            raise ValueError("未配置 API Key，请先在右上角「模型配置」中填写并保存")

        out_root.mkdir(parents=True, exist_ok=True)
        if not triage_only and any(
            pdf.resolve() == output_pdf_path(out_root, str(pdf.relative_to(base_dir))).resolve()
            for pdf in pdfs
        ):
            raise ValueError("输入文件与输出文件路径相同，为保护源文件请选择不同的输出根目录")
        targets: list[tuple[Path, str, Path, Path]] = []
        books_init: list[dict[str, Any]] = []
        with self._lock:
            for pdf in pdfs:
                rel = str(pdf.relative_to(base_dir))
                out_pdf = output_pdf_path(out_root, rel)
                work_dir = book_work_dir(out_root, rel)
                targets.append((pdf, rel, out_pdf, work_dir))
                book_id = self._next_book_id
                self._next_book_id += 1
                books_init.append(
                    {
                        "id": book_id,
                        "name": pdf.name,
                        "relative": rel,
                        "source": str(pdf),
                        "output": str(out_pdf),
                        "work_dir": str(work_dir),
                        "status": "pending",
                        "stage": "",
                        "route": "",
                        "route_reason": "",
                        "toc_count": 0,
                        "page_count": 0,
                        "elapsed": 0.0,
                        "summary": "",
                        "error": "",
                        "timings": {},
                    }
                )

            self._running = True
            self._mode = "preprocess" if triage_only else "process"
            self._started_at = time.time()
            self._finished_at = None
            self._out_dir = str(out_root)
            self._active_book_idx = None
            self._books = books_init
            self._logs.clear()
            self._stop_event.clear()
            self._append_log_locked(
                f"任务启动：共 {len(targets)} 本 PDF，模式={'仅预处理' if triage_only else pipeline_mode}，"
                f"模型={model}，并发={concurrency}"
            )
            self._notify_locked()

        def _worker() -> None:
            t0 = time.perf_counter()
            jobs: list[PdfJobResult] = []
            try:
                def _on_start(idx: int, total: int, pdf: Path) -> None:
                    with self._lock:
                        self._active_book_idx = idx
                        book = self._books[idx - 1]
                        book["status"] = "running"
                        book["stage"] = "triage"
                        self._append_log_locked(f"[{idx}/{total}] 开始处理: {pdf.name}")
                        self._notify_locked()

                def _on_skip(idx: int, _total: int, pdf: Path, spec: BookSpec) -> None:
                    with self._lock:
                        book = self._books[idx - 1]
                        book["status"] = "skipped"
                        book["stage"] = "done"
                        book["page_count"] = spec.total_pages
                        book["toc_count"] = spec.toc_count
                        book["summary"] = spec.reason
                        self._record_history_locked(book)
                        self._append_log_locked(f"[跳过] {pdf.name}: {spec.reason}")
                        self._notify_locked()

                def _on_done(
                    idx: int, _total: int, pdf: Path, out_pdf: Path, summary: str, sec: float
                ) -> None:
                    work_dir = Path(self._books[idx - 1]["work_dir"])
                    toc_res = _read_json_file(work_dir / "toc_result.json") or {}
                    timings_res = _read_json_file(work_dir / "timings.json") or {}
                    toc_count = int(toc_res.get("toc_items_count", 0) or 0)
                    if not toc_count:
                        m = _TOC_ITEMS_RE.search(summary)
                        if m:
                            toc_count = int(m.group(1))
                    timings = timings_res.get("stages") or toc_res.get("timings") or {}
                    actual_output = str(toc_res.get("output") or out_pdf)

                    with self._lock:
                        book = self._books[idx - 1]
                        book["status"] = "preprocessed" if triage_only else "processed"
                        book["stage"] = "done"
                        book["output"] = actual_output
                        book["route"] = str(toc_res.get("route") or "")
                        book["route_reason"] = str(toc_res.get("route_reason") or "")
                        book["toc_count"] = toc_count
                        book["page_count"] = int(toc_res.get("total_pages", 0) or 0)
                        book["elapsed"] = round(sec, 2)
                        book["summary"] = summary
                        if isinstance(timings, dict) and timings:
                            book["timings"] = {str(k): round(float(v), 2) for k, v in timings.items()}
                        self._record_history_locked(book)
                        self._append_log_locked(f"[完成] {pdf.name} ({summary}, {sec:.1f}s)")
                        self._notify_locked()

                def _on_fail(idx: int, _total: int, pdf: Path, exc: Exception) -> None:
                    work_dir = Path(self._books[idx - 1]["work_dir"])
                    timings_res = _read_json_file(work_dir / "timings.json") or {}
                    timings = timings_res.get("stages") or {}
                    with self._lock:
                        book = self._books[idx - 1]
                        book["status"] = "failed"
                        book["stage"] = "failed"
                        book["error"] = f"{type(exc).__name__}: {exc}"
                        if isinstance(timings, dict) and timings:
                            book["timings"] = {str(k): round(float(v), 2) for k, v in timings.items()}
                        self._record_history_locked(book)
                        self._append_log_locked(f"[失败] {pdf.name}: {type(exc).__name__}: {exc}")
                        self._notify_locked()

                jobs = run_batch(
                    targets,
                    call_llm_factory=lambda wd: config_mod.make_llm_caller(
                        wd, api_base=api_base, api_key=api_key, model=model, timeout_sec=timeout_sec
                    ),
                    force=force,
                    pipeline_mode=pipeline_mode,
                    triage_only=triage_only,
                    retain_intermediates=retain_intermediates,
                    max_workers=concurrency,
                    clean_attachments=clean_attachments,
                    logger=self._handle_log,
                    should_stop=self._stop_event.is_set,
                    on_book_start=_on_start,
                    on_book_skip=_on_skip,
                    on_book_done=_on_done,
                    on_book_fail=_on_fail,
                )
            except Exception as exc:
                with self._lock:
                    self._append_log_locked(f"[任务中止] {type(exc).__name__}: {exc}")
                    self._notify_locked()
            finally:
                total_elapsed = time.perf_counter() - t0
                if jobs:
                    try:
                        task_name = "预处理" if triage_only else "处理"
                        write_reports(
                            out_root / f"{task_name}汇总.txt",
                            out_root / f"{task_name}清单.json",
                            jobs,
                            out_root,
                            task_name=task_name,
                            elapsed_seconds=total_elapsed,
                        )
                    except Exception as exc:
                        with self._lock:
                            self._append_log_locked(f"[警告] 写入汇总报告失败: {exc}")
                with self._lock:
                    self._running = False
                    self._active_book_idx = None
                    self._finished_at = time.time()
                    self._append_log_locked(f"任务结束，总耗时 {total_elapsed:.1f}s")
                    self._notify_locked()

        self._worker = threading.Thread(target=_worker, name="pdf-toc-batch-worker", daemon=True)
        self._worker.start()
        return self.get_snapshot()

    def stop_task(self) -> dict[str, Any]:
        with self._lock:
            if not self._running:
                return self.get_snapshot_locked()
            self._stop_event.set()
            self._append_log_locked("已发送停止请求，等待当前步骤安全退出...")
            self._notify_locked()
            return self.get_snapshot_locked()

    def get_snapshot_locked(self) -> dict[str, Any]:
        stats = {
            "total": len(self._books),
            "pending": 0,
            "running": 0,
            "processed": 0,
            "skipped": 0,
            "failed": 0,
        }
        for b in self._books:
            st = b["status"]
            if st in ("processed", "preprocessed"):
                stats["processed"] += 1
            elif st in stats:
                stats[st] += 1

        elapsed = 0.0
        if self._started_at is not None:
            end = time.time() if self._running else (self._finished_at or time.time())
            elapsed = max(0.0, round(end - self._started_at, 1))

        return {
            "version": self._version,
            "running": self._running,
            "mode": self._mode,
            "started_at": self._started_at,
            "elapsed": elapsed,
            "out_dir": self._out_dir,
            "stats": stats,
            "books": [dict(b) for b in self._books],
            "history": [dict(h) for h in self._history],
            "logs": list(self._logs),
        }

    def get_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self.get_snapshot_locked()

    def wait_for_update(self, last_version: int, timeout: float = 15.0) -> dict[str, Any] | None:
        with self._cond:
            if self._version <= last_version:
                self._cond.wait(timeout=timeout)
            if self._version > last_version:
                return self.get_snapshot_locked()
            return None

    # ------------------------------------------------------------------
    # On-demand book detail (TOC tree + stage timings)
    # ------------------------------------------------------------------

    def get_book_detail(self, book_id: int) -> dict[str, Any]:
        with self._lock:
            book = self._find_book_locked(book_id)
            if book is None:
                raise KeyError(f"未找到编号为 {book_id} 的书籍记录")

        work_dir = Path(book["work_dir"]) if book.get("work_dir") else None
        toc_res = _read_json_file(work_dir / "toc_result.json") if work_dir else None
        timings_res = _read_json_file(work_dir / "timings.json") if work_dir else None
        spec_res = _read_json_file(work_dir / "book_spec.json") if work_dir else None

        items: list[list[Any]] = []
        toc_source = ""
        source_page_count = 0
        if toc_res and isinstance(toc_res.get("items"), list):
            items = toc_res["items"]
            toc_source = "result"
        elif book.get("output") and Path(book["output"]).is_file():
            try:
                with fitz.open(book["output"]) as doc:
                    items = [[int(lvl), str(title), int(page)] for lvl, title, page in doc.get_toc()]
                    source_page_count = doc.page_count
                    toc_source = "output"
            except Exception:
                items = []
        elif book.get("source") and Path(book["source"]).is_file():
            try:
                with fitz.open(book["source"]) as doc:
                    items = [[int(lvl), str(title), int(page)] for lvl, title, page in doc.get_toc()]
                    source_page_count = doc.page_count
                    toc_source = "source"
            except Exception:
                items = []

        open_pdf_path = ""
        if book.get("output") and Path(book["output"]).is_file():
            open_pdf_path = str(book["output"])
        elif book.get("source") and Path(book["source"]).is_file():
            open_pdf_path = str(book["source"])
        open_work_dir = str(work_dir) if (work_dir and work_dir.exists()) else ""

        timings: dict[str, float] = {}
        raw_timings = (
            (timings_res.get("stages") if timings_res else None)
            or (timings_res.get("timings") if timings_res else None)
            or (toc_res.get("timings") if toc_res else None)
            or book.get("timings")
            or {}
        )
        if isinstance(raw_timings, dict):
            for k, v in raw_timings.items():
                try:
                    timings[str(k)] = round(float(v), 2)
                except (TypeError, ValueError):
                    pass

        spans: list[dict[str, Any]] = []
        missing_gaps: list[dict[str, Any]] = []
        if spec_res and isinstance(spec_res.get("page_map_data"), dict):
            raw_spans = spec_res["page_map_data"].get("spans")
            if isinstance(raw_spans, list):
                spans = raw_spans
            raw_gaps = spec_res["page_map_data"].get("gaps")
            if isinstance(raw_gaps, list):
                missing_gaps = [
                    g for g in raw_gaps if isinstance(g, dict) and g.get("kind") == "missing_pages"
                ]

        unresolved = (toc_res or {}).get("unresolved") or []
        route = str((toc_res or {}).get("route") or (spec_res or {}).get("route") or book.get("route") or "")
        route_reason = str(
            (toc_res or {}).get("route_reason")
            or (spec_res or {}).get("route_reason")
            or book.get("route_reason")
            or ""
        )

        return {
            "book": book,
            "items": items,
            "toc_source": toc_source,
            "open_pdf_path": open_pdf_path,
            "open_work_dir": open_work_dir,
            "timings": timings,
            "total_pages": int(
                (toc_res or {}).get("total_pages")
                or (spec_res or {}).get("total_pages")
                or book.get("page_count")
                or source_page_count
                or 0
            ),
            "route": route,
            "route_reason": route_reason,
            "toc_ranges": (toc_res or {}).get("toc_ranges") or [],
            "offset": (toc_res or {}).get("offset"),
            "review_status": (toc_res or {}).get("review_status") or "",
            "summary": (toc_res or {}).get("summary") or book.get("summary") or "",
            "spans": spans,
            "missing_gaps": missing_gaps,
            "unresolved": unresolved,
            "failed_pages": (toc_res or {}).get("failed_pages") or [],
        }

    # ------------------------------------------------------------------
    # Cross-platform OS path opener
    # ------------------------------------------------------------------

    @staticmethod
    def open_path_in_os(path_str: str) -> None:
        raw = (path_str or "").strip()
        if not raw:
            raise ValueError("路径不能为空")
        target = Path(raw).expanduser().resolve()
        if not target.exists():
            raise FileNotFoundError(f"路径不存在: {target}")
        if os.name == "nt":
            os.startfile(str(target))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(target)])
        else:
            subprocess.Popen(["xdg-open", str(target)])
