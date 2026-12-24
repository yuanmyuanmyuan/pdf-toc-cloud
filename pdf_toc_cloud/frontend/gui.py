from __future__ import annotations

import json
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

from pdf_toc_cloud.entry.attachments import (
    clean_target_attachments_in_place,
    pdf_page_count,
    toc_item_stats,
)
from pdf_toc_cloud.entry.triage import should_process_toc
from pdf_toc_cloud.frontend.config import (
    ACTIVE_LLM_CONFIG_PATH,
    DEFAULT_API_BASE,
    DEFAULT_LLM_TIMEOUT_SEC,
    DEFAULT_S2_MODE,
    DEFAULT_STAGE1_MODEL,
    DEFAULT_STAGE2_MODEL,
    LLM_DATA_DIR,
    VALID_S2_MODES,
    backup_active_config,
    load_api_config,
    make_llm_callers,
    mask_api_key,
    normalize_s2_mode,
    resolve_concurrency,
    sanitize_config_name,
    save_api_config,
)
from pdf_toc_cloud.frontend.reporting import (
    book_work_dir,
    bool_zh,
    find_duplicate_output_names,
    format_elapsed,
    output_pdf_path,
    reason_zh,
    write_reports,
)
from pdf_toc_cloud.core.models import PdfJobResult
from pdf_toc_cloud.core.scheduler import run_batch


class App(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Reorganize TOC of PDF")
        self.geometry("1060x900")
        self.stop_event = threading.Event()

        self.pdf_var = tk.StringVar()
        self.input_dir_var = tk.StringVar()
        self.out_dir_var = tk.StringVar()
        api_cfg = load_api_config()
        self.api_base_var = tk.StringVar(value=str(api_cfg.get("api_base", DEFAULT_API_BASE)))
        self.api_key_var = tk.StringVar(value=str(api_cfg.get("api_key", "")))
        self.model_var = tk.StringVar(value=str(api_cfg.get("model", DEFAULT_STAGE1_MODEL)))
        self.llm_timeout_var = tk.StringVar(value=str(api_cfg.get("llm_timeout_sec", DEFAULT_LLM_TIMEOUT_SEC)))
        self._global_concurrency = resolve_concurrency(api_cfg)
        self._toc_range_mode = str(api_cfg.get("toc_range_mode", "auto") or "auto")
        self.s2_mode_var = tk.StringVar(value=normalize_s2_mode(api_cfg.get("s2_mode", DEFAULT_S2_MODE)))
        self.retain_intermediates_var = tk.BooleanVar(value=bool(api_cfg.get("retain_intermediates", True)))
        self.force_reprocess_var = tk.BooleanVar(value=False)
        self.content_api_base_var = tk.StringVar(
            value=str(api_cfg.get("content_api_base", DEFAULT_API_BASE))
        )
        self.content_api_key_var = tk.StringVar(value=str(api_cfg.get("content_api_key", "")))
        self.content_model_var = tk.StringVar(value=str(api_cfg.get("content_model", DEFAULT_STAGE2_MODEL)))
        self.status_var = tk.StringVar(value="就绪")
        self.api_cfg_source = str(api_cfg.get("_source", ""))
        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self) -> None:
        root = ttk.Frame(self, padding=12)
        root.pack(fill="both", expand=True)
        root.columnconfigure(1, weight=1)
        root.rowconfigure(12, weight=1)

        ttk.Label(root, text="单个PDF").grid(row=0, column=0, sticky="w", pady=4)
        ttk.Entry(root, textvariable=self.pdf_var, width=90).grid(row=0, column=1, sticky="ew", pady=4)
        ttk.Button(root, text="选择", command=self.pick_pdf).grid(row=0, column=2, padx=(8, 0), pady=4)

        ttk.Label(root, text="整个目录").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Entry(root, textvariable=self.input_dir_var, width=90).grid(row=1, column=1, sticky="ew", pady=4)
        ttk.Button(root, text="选择", command=self.pick_input_dir).grid(row=1, column=2, padx=(8, 0), pady=4)

        ttk.Label(root, text="输出根目录").grid(row=2, column=0, sticky="w", pady=4)
        ttk.Entry(root, textvariable=self.out_dir_var, width=90).grid(row=2, column=1, sticky="ew", pady=4)
        ttk.Button(root, text="选择", command=self.pick_out_dir).grid(row=2, column=2, padx=(8, 0), pady=4)

        ttk.Label(root, text="一阶段API地址").grid(row=3, column=0, sticky="w", pady=2)
        ttk.Entry(root, textvariable=self.api_base_var, width=90).grid(row=3, column=1, sticky="ew", pady=2)
        ttk.Label(root, text="一阶段API密钥").grid(row=4, column=0, sticky="w", pady=2)
        ttk.Entry(root, textvariable=self.api_key_var, width=90, show="*").grid(row=4, column=1, sticky="ew", pady=2)
        ttk.Label(root, text="一阶段模型").grid(row=5, column=0, sticky="w", pady=2)
        ttk.Entry(root, textvariable=self.model_var, width=36).grid(row=5, column=1, sticky="w", pady=2)
        ttk.Label(root, text="读取超时（秒）").grid(row=6, column=0, sticky="w", pady=2)
        ttk.Entry(root, textvariable=self.llm_timeout_var, width=12).grid(row=6, column=1, sticky="w", pady=2)

        ttk.Label(root, text="二阶段API地址").grid(row=7, column=0, sticky="w", pady=2)
        ttk.Entry(root, textvariable=self.content_api_base_var, width=90).grid(row=7, column=1, sticky="ew", pady=2)
        ttk.Label(root, text="二阶段API密钥").grid(row=8, column=0, sticky="w", pady=2)
        ttk.Entry(root, textvariable=self.content_api_key_var, width=90, show="*").grid(row=8, column=1, sticky="ew", pady=2)
        ttk.Label(root, text="二阶段模型").grid(row=9, column=0, sticky="w", pady=2)
        ttk.Entry(root, textvariable=self.content_model_var, width=36).grid(row=9, column=1, sticky="w", pady=2)

        option_row = ttk.Frame(root)
        option_row.grid(row=10, column=1, sticky="w", pady=(8, 2))
        self.force_reprocess_check = ttk.Checkbutton(
            option_row,
            text="强制清除现有目录并重新处理",
            variable=self.force_reprocess_var,
        )
        self.force_reprocess_check.pack(side="left")
        self.retain_intermediates_check = ttk.Checkbutton(
            option_row,
            text="保留中间件（调试）",
            variable=self.retain_intermediates_var,
        )
        self.retain_intermediates_check.pack(side="left", padx=(18, 0))
        ttk.Label(option_row, text="S2审查").pack(side="left", padx=(18, 4))
        self.s2_mode_combo = ttk.Combobox(
            option_row,
            textvariable=self.s2_mode_var,
            values=VALID_S2_MODES,
            state="readonly",
            width=8,
        )
        self.s2_mode_combo.pack(side="left")

        btn_row = ttk.Frame(root)
        btn_row.grid(row=11, column=1, sticky="w", pady=(2, 4))
        self.inventory_btn = ttk.Button(btn_row, text="清单判断", command=self.start_inventory_check)
        self.inventory_btn.pack(side="left")
        self.start_btn = ttk.Button(btn_row, text="开始处理", command=self.start_processing)
        self.start_btn.pack(side="left", padx=(8, 0))
        self.preprocess_btn = ttk.Button(btn_row, text="预处理", command=self.start_preprocess)
        self.preprocess_btn.pack(side="left", padx=(8, 0))
        self.recall_btn = ttk.Button(btn_row, text="回迁成功件", command=self.start_recall)
        self.recall_btn.pack(side="left", padx=(8, 0))
        ttk.Button(btn_row, text="保存配置", command=self.save_config).pack(side="left", padx=(8, 0))
        ttk.Button(btn_row, text="加载配置", command=self.load_config).pack(side="left", padx=(8, 0))
        self.stop_btn = ttk.Button(btn_row, text="停止", command=self.stop_run, state="disabled")
        self.stop_btn.pack(side="left", padx=(12, 0))
        self.log_text = tk.Text(root, wrap="word", height=18)
        self.log_text.grid(row=12, column=0, columnspan=3, sticky="nsew", pady=(6, 4))
        ttk.Label(root, textvariable=self.status_var).grid(row=13, column=0, columnspan=3, sticky="w")
        if self.api_cfg_source:
            self.append_log(f"[信息] 已加载API配置文件：{self.api_cfg_source}")

    def append_log(self, msg: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        self.log_text.insert("end", f"[{stamp}] {msg}\n")
        self.log_text.see("end")
        self.update_idletasks()

    def pick_pdf(self) -> None:
        p = filedialog.askopenfilename(title="选择PDF", filetypes=[("PDF", "*.pdf"), ("All", "*.*")])
        if p:
            self.pdf_var.set(p)

    def pick_input_dir(self) -> None:
        p = filedialog.askdirectory(title="选择输入目录")
        if p:
            self.input_dir_var.set(p)

    def pick_out_dir(self) -> None:
        p = filedialog.askdirectory(title="选择输出根目录")
        if p:
            self.out_dir_var.set(p)

    def _save_config(self, *, write_log: bool) -> None:
        saved = save_api_config(
            api_base=self.api_base_var.get(),
            api_key=self.api_key_var.get(),
            model=self.model_var.get(),
            content_api_base=self.content_api_base_var.get(),
            content_api_key=self.content_api_key_var.get(),
            content_model=self.content_model_var.get(),
            llm_timeout_sec=self._llm_timeout_sec(),
            retain_intermediates=self.retain_intermediates_var.get(),
            global_concurrency=self._global_concurrency,
            s2_mode=self.s2_mode_var.get(),
            toc_range_mode=self._toc_range_mode,
        )
        if write_log:
            self.append_log(f"[配置] 已保存：{saved}")

    def save_config(self) -> None:
        name = simpledialog.askstring(
            "保存配置",
            "请输入新配置名称（将保存在 core/llm_data/ 目录下）：",
            parent=self,
        )
        if name is None or not name.strip():
            return
        try:
            filename = sanitize_config_name(name)
            LLM_DATA_DIR.mkdir(parents=True, exist_ok=True)
            target = LLM_DATA_DIR / filename
            saved = save_api_config(
                api_base=self.api_base_var.get(),
                api_key=self.api_key_var.get(),
                model=self.model_var.get(),
                content_api_base=self.content_api_base_var.get(),
                content_api_key=self.content_api_key_var.get(),
                content_model=self.content_model_var.get(),
                llm_timeout_sec=self._llm_timeout_sec(),
                retain_intermediates=self.retain_intermediates_var.get(),
                global_concurrency=self._global_concurrency,
                s2_mode=self.s2_mode_var.get(),
                toc_range_mode=self._toc_range_mode,
                target_path=target,
            )
            self._save_config(write_log=False)
            self.append_log(f"[配置] 已保存到：{saved}")
        except Exception as exc:
            messagebox.showerror("配置错误", str(exc))

    def load_config(self) -> None:
        LLM_DATA_DIR.mkdir(parents=True, exist_ok=True)
        p = filedialog.askopenfilename(
            title="加载配置",
            initialdir=str(LLM_DATA_DIR),
            filetypes=[("JSON", "*.json"), ("All", "*.*")],
        )
        if not p:
            return
        try:
            selected = Path(p)
            raw = json.loads(selected.read_text(encoding="utf-8-sig"))
            if not isinstance(raw, dict):
                raise ValueError("配置文件顶层必须是 JSON 对象")

            if selected.resolve() != ACTIVE_LLM_CONFIG_PATH.resolve():
                backed_up = backup_active_config()
                if backed_up is not None:
                    self.append_log(f"[配置] 已将旧配置备份至：{backed_up}")

            self.api_base_var.set(str(raw.get("api_base") or DEFAULT_API_BASE).strip())
            self.api_key_var.set(str(raw.get("api_key") or "").strip())
            self.model_var.set(str(raw.get("model") or DEFAULT_STAGE1_MODEL).strip())
            self.content_api_base_var.set(str(raw.get("content_api_base") or DEFAULT_API_BASE).strip())
            self.content_api_key_var.set(str(raw.get("content_api_key") or "").strip())
            self.content_model_var.set(str(raw.get("content_model") or DEFAULT_STAGE2_MODEL).strip())
            self.llm_timeout_var.set(str(raw.get("llm_timeout_sec") or DEFAULT_LLM_TIMEOUT_SEC))
            self.retain_intermediates_var.set(bool(raw.get("retain_intermediates", True)))
            self.s2_mode_var.set(normalize_s2_mode(raw.get("s2_mode", DEFAULT_S2_MODE)))
            self._toc_range_mode = str(raw.get("toc_range_mode") or "auto").strip().lower()
            self._global_concurrency = resolve_concurrency(raw)

            self._save_config(write_log=False)
            self.append_log(
                f"[配置] 已加载并覆盖 {ACTIVE_LLM_CONFIG_PATH.name}：{selected} | "
                f"一阶段={self.model_var.get()} ({mask_api_key(self.api_key_var.get())}) | "
                f"二阶段={self.content_model_var.get()} ({mask_api_key(self.content_api_key_var.get())})"
            )
        except Exception as exc:
            messagebox.showerror("配置错误", str(exc))

    def stop_run(self) -> None:
        self.stop_event.set()
        self.stop_btn.configure(state="disabled")
        self.status_var.set("正在停止...")

    def _llm_timeout_sec(self) -> int:
        try:
            value = int(self.llm_timeout_var.get().strip())
        except ValueError as exc:
            raise RuntimeError("大模型读取超时必须是整数秒") from exc
        if value <= 0:
            raise RuntimeError("大模型读取超时必须大于 0 秒")
        return value

    def _on_close(self) -> None:
        try:
            self._save_config(write_log=False)
        except Exception:
            pass
        self.destroy()

    def _set_running(self, running: bool) -> None:
        state = "disabled" if running else "normal"
        self.start_btn.configure(state=state)
        self.inventory_btn.configure(state=state)
        self.preprocess_btn.configure(state=state)
        self.recall_btn.configure(state=state)
        self.retain_intermediates_check.configure(state=state)
        self.force_reprocess_check.configure(state=state)
        self.stop_btn.configure(state="normal" if running else "disabled")

    def _collect_targets(self) -> tuple[list[Path], bool, Path | None]:
        pdf_path = Path(self.pdf_var.get().strip()) if self.pdf_var.get().strip() else None
        input_dir = Path(self.input_dir_var.get().strip()) if self.input_dir_var.get().strip() else None
        if pdf_path and pdf_path.exists() and pdf_path.is_file():
            return [pdf_path], False, None
        if input_dir and input_dir.exists() and input_dir.is_dir():
            return sorted(input_dir.rglob("*.pdf")), True, input_dir
        raise RuntimeError("请选择单个PDF或整个目录")

    def _make_llm_callers(self, work_dir: Path):
        return make_llm_callers(
            work_dir,
            api_base=self.api_base_var.get(),
            api_key=self.api_key_var.get(),
            model=self.model_var.get(),
            content_api_base=self.content_api_base_var.get(),
            content_api_key=self.content_api_key_var.get(),
            content_model=self.content_model_var.get(),
            timeout_sec=self._llm_timeout_sec(),
        )

    def start_inventory_check(self) -> None:
        try:
            pdfs, _batch_mode, _input_dir = self._collect_targets()
        except Exception as exc:
            messagebox.showerror("参数错误", str(exc))
            return
        if not pdfs:
            messagebox.showerror("参数错误", "未找到可判断的PDF")
            return

        force_reprocess = self.force_reprocess_var.get()
        self._set_running(True)
        self.stop_event.clear()
        self.status_var.set("正在进行清单判断...")
        self.append_log(
            f"[清单判断开始] PDF总数={len(pdfs)}，强制重新处理={bool_zh(force_reprocess)}"
        )

        def worker() -> None:
            pending: list[tuple[Path, int, int, int, int, str]] = []
            skipped = 0
            errors: list[tuple[Path, str]] = []
            try:
                for index, pdf in enumerate(pdfs, 1):
                    if self.stop_event.is_set():
                        raise RuntimeError("用户请求停止")
                    try:
                        page_count = pdf_page_count(pdf)
                        toc_count, numeric_toc_count = toc_item_stats(pdf)
                        needs_process, reason, threshold = should_process_toc(
                            page_count, toc_count, numeric_toc_count
                        )
                        if force_reprocess:
                            needs_process = True
                            reason = "forced"
                        if needs_process:
                            pending.append((pdf, page_count, toc_count, numeric_toc_count, threshold, reason))
                        else:
                            skipped += 1
                    except Exception as exc:
                        errors.append((pdf, str(exc)))
                        self.after(
                            0,
                            self.append_log,
                            f"[清单判断错误] ({index}/{len(pdfs)}) {pdf}: {exc}",
                        )

                self.after(
                    0,
                    self.append_log,
                    f"[清单判断完成] PDF总数={len(pdfs)}，需要处理={len(pending)}，跳过={skipped}，判断失败={len(errors)}",
                )
                if pending:
                    self.after(0, self.append_log, "[需要处理的PDF]")
                    for list_index, (pdf, pages, toc_count, numeric_toc_count, threshold, reason) in enumerate(pending, 1):
                        self.after(
                            0,
                            self.append_log,
                            f"  {list_index}. {pdf}（页数={pages}，目录条目={toc_count}，纯数字条目={numeric_toc_count}/{threshold}，原因={reason_zh(reason)}）",
                        )
                else:
                    self.after(0, self.append_log, "[需要处理的PDF] 无")
                self.after(0, self._finish_inventory_ok, len(pending), skipped, len(errors))
            except Exception as exc:
                self.after(0, self._finish_err, str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def start_processing(self) -> None:
        out_root = Path(self.out_dir_var.get().strip()) if self.out_dir_var.get().strip() else None
        if out_root is None:
            messagebox.showerror("参数错误", "必须填写输出根目录")
            return
        try:
            pdfs, batch_mode, input_dir = self._collect_targets()
        except Exception as exc:
            messagebox.showerror("参数错误", str(exc))
            return
        if not pdfs:
            messagebox.showerror("参数错误", "未找到可处理的PDF")
            return
        duplicate_groups = find_duplicate_output_names(pdfs)
        if duplicate_groups:
            duplicate_text = "\n".join(str(path) for paths in duplicate_groups for path in paths)
            messagebox.showerror(
                "输出名称冲突",
                "不同位置存在同名PDF，统一放在输出根目录时会互相覆盖：\n" + duplicate_text,
            )
            return
        try:
            self._save_config(write_log=False)
        except Exception as exc:
            messagebox.showerror("参数错误", str(exc))
            return

        self._set_running(True)
        self.stop_event.clear()
        self.status_var.set("运行中...")
        force_reprocess = self.force_reprocess_var.get()
        self.append_log(f"[开始] 文件数={len(pdfs)}，强制重新处理={bool_zh(force_reprocess)}")

        def worker() -> None:
            started_at = time.perf_counter()
            try:
                out_root.mkdir(parents=True, exist_ok=True)
                targets = []
                for pdf in pdfs:
                    rel_path = pdf.name if not batch_mode or input_dir is None else str(pdf.relative_to(input_dir))
                    targets.append((pdf, rel_path, output_pdf_path(out_root, rel_path), book_work_dir(out_root, rel_path)))

                jobs = run_batch(
                    targets,
                    call_llm_factory=lambda wd: self._make_llm_callers(wd)[0],
                    call_content_llm_factory=lambda wd: self._make_llm_callers(wd)[1],
                    force=force_reprocess,
                    toc_range_mode=self._toc_range_mode,
                    s2_mode=normalize_s2_mode(self.s2_mode_var.get()),
                    retain_intermediates=bool(self.retain_intermediates_var.get()),
                    max_workers=self._global_concurrency,
                    clean_attachments=True,
                    logger=lambda msg: self.after(0, self.append_log, msg),
                    should_stop=self.stop_event.is_set,
                    on_book_start=lambda idx, total, pdf: self.after(0, self.append_log, f"[开始处理] ({idx}/{total}) {pdf}"),
                    on_book_skip=lambda _i, _t, pdf, spec: self.after(0, self.append_log, f"[跳过] {pdf.name}: {spec.reason}"),
                    on_book_done=lambda _i, _t, pdf, _out, summary, sec: self.after(0, self.append_log, f"[完成] {pdf.name} -> {summary} ({sec:.1f}s)"),
                    on_book_fail=lambda _i, _t, pdf, exc: self.after(0, self.append_log, f"[错误] {pdf.name}: {exc}"),
                )

                elapsed_seconds = time.perf_counter() - started_at
                elapsed_text = format_elapsed(elapsed_seconds)
                report_jobs = [job for job in jobs if job.status != "skipped"]
                for job in report_jobs:
                    pdf_output_dir = book_work_dir(out_root, job.relative)
                    pdf_output_dir.mkdir(parents=True, exist_ok=True)
                    write_reports(
                        pdf_output_dir / "process_report.txt",
                        pdf_output_dir / "process_manifest.json",
                        [job],
                        pdf_output_dir,
                        task_name="处理",
                        elapsed_seconds=elapsed_seconds,
                    )
                self.after(0, self.append_log, f"[总耗时] 处理用时={elapsed_text} ({elapsed_seconds:.1f}s)")
                self.after(0, self.append_log, f"[报告] 已写入 {len(report_jobs)} 个实际处理PDF文件夹；跳过文件不创建文件夹")
                self.after(0, self._finish_ok, str(out_root), elapsed_text)
            except Exception as exc:
                elapsed_seconds = time.perf_counter() - started_at
                self.after(0, self.append_log, f"[总耗时] 处理用时={format_elapsed(elapsed_seconds)} ({elapsed_seconds:.1f}s)")
                self.after(0, self._finish_err, str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def start_preprocess(self) -> None:
        out_root = Path(self.out_dir_var.get().strip()) if self.out_dir_var.get().strip() else None
        if out_root is None:
            messagebox.showerror("参数错误", "预处理时必须填写输出根目录")
            return
        try:
            pdfs, batch_mode, input_dir = self._collect_targets()
        except Exception as exc:
            messagebox.showerror("参数错误", str(exc))
            return
        if not pdfs:
            messagebox.showerror("参数错误", "未找到可预处理的PDF")
            return

        self._set_running(True)
        self.stop_event.clear()
        self.status_var.set("预处理中...")
        self.append_log(f"[预处理开始] 文件数={len(pdfs)}")

        def worker() -> None:
            jobs: list[PdfJobResult] = []
            summary_path = out_root / "preprocess_report.txt"
            manifest_path = out_root / "preprocess_manifest.json"
            started_at = time.perf_counter()

            try:
                out_root.mkdir(parents=True, exist_ok=True)
                for index, pdf in enumerate(pdfs, 1):
                    if self.stop_event.is_set():
                        raise RuntimeError("用户请求停止")
                    rel_path = pdf.name if not batch_mode or input_dir is None else str(pdf.relative_to(input_dir))
                    self.after(0, self.append_log, f"[预处理] ({index}/{len(pdfs)}) {pdf}")
                    try:
                        page_count = pdf_page_count(pdf)
                        attachments_removed = clean_target_attachments_in_place(pdf)
                        if attachments_removed:
                            self.after(0, self.append_log, f"[附件清理] {pdf.name}: removed={attachments_removed}")
                        else:
                            self.after(0, self.append_log, f"[附件清理] {pdf.name}: none")

                        toc_count, numeric_toc_count = toc_item_stats(pdf)
                        needs_process, reason, threshold = should_process_toc(
                            page_count, toc_count, numeric_toc_count
                        )
                        self.after(
                            0,
                            self.append_log,
                            f"[预处理结果] {pdf.name}: 页数={page_count}，目录条目={toc_count}，纯数字条目={numeric_toc_count}/{threshold}，原因={reason_zh(reason)}，需要处理={bool_zh(needs_process)}",
                        )

                        jobs.append(
                            PdfJobResult(
                                source=str(pdf),
                                output=None,
                                relative=rel_path,
                                status="preprocessed",
                                page_count=page_count,
                                toc_count=toc_count,
                                toc_threshold=threshold,
                                attachments_removed=attachments_removed,
                                needs_process=needs_process,
                            )
                        )
                    except Exception as exc:
                        jobs.append(
                            PdfJobResult(
                                source=str(pdf),
                                output=None,
                                relative=rel_path,
                                status="failed",
                                page_count=0,
                                toc_count=0,
                                toc_threshold=0,
                                attachments_removed=0,
                                needs_process=False,
                                error=str(exc),
                            )
                        )
                        self.after(0, self.append_log, f"[预处理错误] {pdf.name}: {exc}")

                elapsed_seconds = time.perf_counter() - started_at
                elapsed_text = format_elapsed(elapsed_seconds)
                write_reports(summary_path, manifest_path, jobs, out_root, task_name="预处理", elapsed_seconds=elapsed_seconds)
                self.after(0, self.append_log, f"[总耗时] 预处理用时={elapsed_text} ({elapsed_seconds:.1f}s)")
                self.after(0, self.append_log, f"[预处理报告] {summary_path}")
                self.after(0, self._finish_preprocess_ok, str(out_root), elapsed_text)
            except Exception as exc:
                elapsed_seconds = time.perf_counter() - started_at
                self.after(0, self.append_log, f"[总耗时] 预处理用时={format_elapsed(elapsed_seconds)} ({elapsed_seconds:.1f}s)")
                self.after(0, self._finish_err, str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def start_recall(self) -> None:
        out_root = Path(self.out_dir_var.get().strip()) if self.out_dir_var.get().strip() else None
        if out_root is None or not out_root.exists():
            messagebox.showerror("参数错误", "请先填写并完成输出根目录处理")
            return
        manifest_paths = sorted(out_root.rglob("process_manifest.json"))
        if not manifest_paths:
            messagebox.showerror("参数错误", "未找到各PDF文件夹中的处理清单")
            return
        jobs: list[dict[str, object]] = []
        manifest_errors: list[str] = []
        for manifest_path in manifest_paths:
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                for job in manifest.get("jobs") or []:
                    if isinstance(job, dict):
                        row = dict(job)
                        row["_manifest_dir"] = str(manifest_path.parent)
                        jobs.append(row)
            except Exception as exc:
                manifest_errors.append(f"{manifest_path}: {exc}")
        if manifest_errors:
            messagebox.showerror("参数错误", "部分处理清单读取失败：\n" + "\n".join(manifest_errors))
            return
        allowed_sources: set[str] | None = None
        try:
            selected_pdfs, _batch_mode, _input_dir = self._collect_targets()
            allowed_sources = {str(path.resolve()).casefold() for path in selected_pdfs}
        except Exception:
            pass

        recall_pairs: dict[str, tuple[Path, Path]] = {}
        for job in jobs:
            source_value = job.get("source")
            manifest_dir_value = job.get("_manifest_dir")
            if not source_value or not manifest_dir_value:
                continue
            src = Path(str(source_value))
            if allowed_sources is not None and str(src.resolve()).casefold() not in allowed_sources:
                continue
            manifest_dir = Path(str(manifest_dir_value))
            recorded_output = Path(str(job["output"])) if job.get("output") else None
            canonical_output = manifest_dir / src.name
            root_output = out_root / src.name
            if recorded_output is not None and recorded_output.exists():
                out = recorded_output
            elif root_output.exists():
                out = root_output
            elif canonical_output.exists():
                out = canonical_output
            else:
                continue
            recall_pairs[str(src.resolve()).casefold()] = (src, out)

        if not recall_pairs:
            messagebox.showinfo("回迁", "没有可回迁的成功输出件")
            return

        self.append_log(f"[回迁清单] 找到 {len(recall_pairs)} 个实际存在的成功输出件")
        count = 0
        errors: list[str] = []
        for src, out in recall_pairs.values():
            try:
                if not out.exists():
                    raise FileNotFoundError(out)
                src.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(out, src)
                count += 1
                self.append_log(f"[回迁] {out} -> {src}")
            except Exception as exc:
                errors.append(f"{src}: {exc}")
                self.append_log(f"[回迁失败] {src}: {exc}")

        self.append_log(f"[回迁完成] success={count}, failed={len(errors)}")
        if errors:
            messagebox.showwarning("回迁完成", f"部分回迁失败：{len(errors)}")
        else:
            messagebox.showinfo("回迁完成", f"已回迁 {count} 个成功输出件")

    def _finish_preprocess_ok(self, out_path: str, elapsed_text: str | None = None) -> None:
        self._set_running(False)
        self.status_var.set("预处理完成")
        if elapsed_text:
            self.append_log(f"[预处理完成] 输出目录：{out_path}，总耗时：{elapsed_text}")
        else:
            self.append_log(f"[预处理完成] 输出目录：{out_path}")

    def _finish_inventory_ok(self, pending: int, skipped: int, errors: int) -> None:
        self._set_running(False)
        self.status_var.set(f"清单判断完成：需要处理 {pending} 个PDF")
        self.append_log(f"[清单判断结束] 需要处理={pending}，跳过={skipped}，失败={errors}")

    def _finish_ok(self, out_path: str, elapsed_text: str | None = None) -> None:
        self._set_running(False)
        self.status_var.set("完成")
        if elapsed_text:
            self.append_log(f"[完成] 输出：{out_path}，总耗时：{elapsed_text}")
        else:
            self.append_log(f"[完成] 输出：{out_path}")

    def _finish_err(self, err: str) -> None:
        self._set_running(False)
        self.status_var.set("失败")
        self.append_log(f"[错误] {err}")
        messagebox.showerror("运行失败", err)
