import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from pdf_toc_cloud.core.models import BookSpec
from pdf_toc_cloud.core.scheduler import run_batch
from pdf_toc_cloud.frontend.reporting import _safe_dir_name, book_work_dir, output_pdf_path
from pdf_toc_cloud.frontend.web_state import WebAppController
from pdf_toc_cloud.processing.pipeline import run_pipeline


class PathSafetyTests(unittest.TestCase):
    def test_trailing_space_in_pdf_stem_is_stripped_for_work_dir(self) -> None:
        out_root = Path("F:/test_out")
        work_dir = book_work_dir(out_root, "心理学与生活（第19版） (理查德·格里格) .pdf")
        self.assertFalse(work_dir.name.endswith(" "))
        self.assertEqual(work_dir.name, "心理学与生活（第19版） (理查德·格里格)")
        self.assertEqual(output_pdf_path(out_root, "sub/demo.pdf"), out_root / "demo.pdf")

    def test_trailing_dots_and_spaces_stripped(self) -> None:
        self.assertEqual(_safe_dir_name("book title . "), "book title")
        self.assertEqual(_safe_dir_name("   ...  "), "untitled")

    def test_cli_import_does_not_load_tkinter(self) -> None:
        import pdf_toc_cloud.frontend.cli  # noqa: F401

        self.assertNotIn("tkinter", sys.modules)

    def test_same_input_and_output_path_never_deletes_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "book.pdf"
            src.write_bytes(b"%PDF-1.4 original-content")
            work = root / "work"

            jobs = run_batch(
                [(src, "book.pdf", src, work)],
                call_llm_factory=lambda _wd: (lambda *_a, **_kw: "{}"),
            )
            self.assertEqual(len(jobs), 1)
            self.assertEqual(jobs[0].status, "failed")
            self.assertIn("输入与输出路径相同", jobs[0].error or "")
            self.assertTrue(src.exists())
            self.assertEqual(src.read_bytes(), b"%PDF-1.4 original-content")

            spec = BookSpec(pdf_path=str(src), total_pages=10, status="PASS")
            with self.assertRaises(ValueError):
                run_pipeline(spec, out_pdf=src, work_dir=work, call_llm=lambda *_a, **_kw: "{}")
            self.assertTrue(src.exists())
            self.assertEqual(src.read_bytes(), b"%PDF-1.4 original-content")

    def test_failed_run_does_not_overwrite_existing_output_pdf(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "in" / "book.pdf"
            out = root / "out" / "book.pdf"
            work = root / "out" / "附件" / "book"
            src.parent.mkdir(parents=True)
            out.parent.mkdir(parents=True)
            src.write_bytes(b"%PDF-1.4 raw-source")
            out.write_bytes(b"%PDF-1.4 existing-finished-with-toc")

            with mock.patch(
                "pdf_toc_cloud.core.scheduler.run_triage",
                side_effect=RuntimeError("simulated failure"),
            ):
                jobs = run_batch(
                    [(src, "book.pdf", out, work)],
                    call_llm_factory=lambda _wd: (lambda *_a, **_kw: "{}"),
                )
            self.assertEqual(jobs[0].status, "failed")
            self.assertTrue(out.exists())
            self.assertEqual(out.read_bytes(), b"%PDF-1.4 existing-finished-with-toc")

    def test_failed_run_copies_source_when_output_did_not_exist(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "in" / "book.pdf"
            out = root / "out" / "book.pdf"
            work = root / "out" / "附件" / "book"
            src.parent.mkdir(parents=True)
            src.write_bytes(b"%PDF-1.4 raw-source")

            with mock.patch(
                "pdf_toc_cloud.core.scheduler.run_triage",
                side_effect=RuntimeError("simulated failure"),
            ):
                jobs = run_batch(
                    [(src, "book.pdf", out, work)],
                    call_llm_factory=lambda _wd: (lambda *_a, **_kw: "{}"),
                )
            self.assertEqual(jobs[0].status, "failed")
            self.assertTrue(out.exists())
            self.assertEqual(out.read_bytes(), b"%PDF-1.4 raw-source")

    def test_web_controller_rejects_same_input_output_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "book.pdf"
            src.write_bytes(b"%PDF-1.4 source")
            ctrl = WebAppController()
            with self.assertRaises(ValueError) as ctx:
                ctrl.start_task(
                    {
                        "input_mode": "pdf",
                        "input_path": str(src),
                        "out_dir": str(root),
                        "mode": "process",
                        "config": {"api_key": "sk-dummy"},
                    }
                )
            self.assertIn("输入文件与输出文件路径相同", str(ctx.exception))

    def test_frozen_runtime_paths_for_pyinstaller(self) -> None:
        from pdf_toc_cloud.frontend import config as config_mod
        from pdf_toc_cloud.frontend import web_app

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundled_static = root / "pdf_toc_cloud" / "frontend" / "web_static"
            bundled_static.mkdir(parents=True)
            with mock.patch.object(sys, "_MEIPASS", str(root), create=True):
                self.assertEqual(web_app._resolve_web_static_dir(), bundled_static)

            fake_exe = root / "PDF-TOC-Cloud.exe"
            with (
                mock.patch.object(sys, "frozen", True, create=True),
                mock.patch.object(sys, "platform", "win32"),
                mock.patch.object(sys, "executable", str(fake_exe)),
            ):
                self.assertEqual(config_mod._resolve_runtime_config_root(), root.resolve())

            with (
                mock.patch.object(sys, "frozen", True, create=True),
                mock.patch.object(sys, "platform", "darwin"),
            ):
                self.assertEqual(config_mod._resolve_runtime_config_root(), Path.home() / ".pdf_toc_cloud")


if __name__ == "__main__":
    unittest.main()
