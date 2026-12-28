from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Callable

from ..core.models import BookSpec, PdfJobResult, StageTimer
from ..entry.attachments import clean_target_attachments_in_place
from ..entry.triage import run_triage
from ..processing.llm_client import configure_concurrency
from ..processing.pipeline import LlmCallable, run_pipeline


Logger = Callable[[str], None]
ShouldStop = Callable[[], bool]


def run_batch(
    targets: list[tuple[Path, str, Path, Path]],
    *,
    call_llm_factory: Callable[[Path], LlmCallable],
    force: bool = False,
    pipeline_mode: str = "auto",
    triage_only: bool = False,
    retain_intermediates: bool = True,
    max_workers: int = 32,
    clean_attachments: bool = False,
    logger: Logger | None = None,
    should_stop: ShouldStop | None = None,
    on_book_start: Callable[[int, int, Path], None] | None = None,
    on_book_done: Callable[[int, int, Path, Path, str, float], None] | None = None,
    on_book_skip: Callable[[int, int, Path, BookSpec], None] | None = None,
    on_book_fail: Callable[[int, int, Path, Exception], None] | None = None,
) -> list[PdfJobResult]:
    """Batch scheduler: pure local triage -> unified pipeline (auto/simple/complex)."""
    configure_concurrency(max_workers)
    log = logger or (lambda _m: None)
    results: list[PdfJobResult] = []
    total = len(targets)

    for idx, (pdf_path, rel_path, out_pdf, work_dir) in enumerate(targets, 1):
        if should_stop and should_stop():
            raise RuntimeError("用户请求停止")
        if on_book_start:
            on_book_start(idx, total, pdf_path)

        t0 = time.perf_counter()
        timer = StageTimer()
        same_path = pdf_path.resolve() == out_pdf.resolve()
        existed_before = out_pdf.exists()
        try:
            if not triage_only and same_path:
                raise ValueError(f"输入与输出路径相同，已拦截以保护源文件: {pdf_path}")
            with timer.stage("triage"):
                spec = run_triage(
                    pdf_path=pdf_path,
                    work_dir=work_dir,
                    force=force,
                    logger=log,
                    should_stop=should_stop,
                )

            if spec.status == "SKIP":
                if on_book_skip:
                    on_book_skip(idx, total, pdf_path, spec)
                results.append(
                    PdfJobResult(
                        source=str(pdf_path),
                        output=None,
                        relative=rel_path,
                        status="skipped",
                        page_count=spec.total_pages,
                        toc_count=spec.toc_count,
                        toc_threshold=spec.toc_threshold,
                        attachments_removed=0,
                        needs_process=False,
                        error=spec.reason,
                        work_dir=str(work_dir) if retain_intermediates else None,
                    )
                )
                continue

            if spec.status == "REJECT":
                raise RuntimeError(spec.reason)

            if triage_only:
                elapsed = time.perf_counter() - t0
                summary = f"triage={spec.reason}"
                if on_book_done:
                    on_book_done(idx, total, pdf_path, out_pdf, summary, elapsed)
                results.append(
                    PdfJobResult(
                        source=str(pdf_path),
                        output=None,
                        relative=rel_path,
                        status="triaged",
                        page_count=spec.total_pages,
                        toc_count=spec.toc_count,
                        toc_threshold=spec.toc_threshold,
                        attachments_removed=0,
                        needs_process=True,
                        work_dir=str(work_dir),
                    )
                )
                continue

            if clean_attachments:
                with timer.stage("clean_attachments"):
                    removed = clean_target_attachments_in_place(pdf_path)
            else:
                removed = 0

            out_pdf.parent.mkdir(parents=True, exist_ok=True)
            job, summary = run_pipeline(
                spec,
                out_pdf=out_pdf,
                work_dir=work_dir,
                call_llm=call_llm_factory(work_dir),
                pipeline_mode=pipeline_mode,
                max_workers=max_workers,
                logger=log,
                should_stop=should_stop,
                relative_path=rel_path,
                attachments_removed=removed,
                timer=timer,
            )
            elapsed = time.perf_counter() - t0
            output_in_work_dir = bool(
                job.output and Path(job.output).resolve().parent == work_dir.resolve()
            )
            if not retain_intermediates and not output_in_work_dir:
                shutil.rmtree(work_dir, ignore_errors=True)
                job.work_dir = None
            if on_book_done:
                on_book_done(idx, total, pdf_path, out_pdf, summary, elapsed)
            log(f"[耗时明细] {pdf_path.name}: {timer.format_line()}")
            results.append(job)
        except Exception as exc:
            if not triage_only:
                if not same_path and not existed_before and not out_pdf.exists() and pdf_path.exists():
                    try:
                        out_pdf.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(pdf_path, out_pdf)
                    except Exception:
                        pass
                if work_dir.exists():
                    try:
                        (work_dir / "error.txt").write_text(
                            f"{type(exc).__name__}: {exc}\n", encoding="utf-8"
                        )
                        timer.save(work_dir / "timings.json", source=str(pdf_path), status="failed")
                    except Exception:
                        pass
            if on_book_fail:
                on_book_fail(idx, total, pdf_path, exc)
            log(f"[耗时明细] {pdf_path.name}: {timer.format_line()}")
            results.append(
                PdfJobResult(
                    source=str(pdf_path),
                    output=str(out_pdf) if (not triage_only and not same_path and out_pdf.exists()) else None,
                    relative=rel_path,
                    status="failed",
                    page_count=0,
                    toc_count=0,
                    toc_threshold=20,
                    attachments_removed=0,
                    needs_process=True,
                    error=f"{type(exc).__name__}: {exc}",
                    work_dir=str(work_dir) if work_dir.exists() else None,
                )
            )

    return results
