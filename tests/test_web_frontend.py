from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock
import urllib.error
import urllib.request

from pdf_toc_cloud.frontend import config as config_mod
from pdf_toc_cloud.frontend.cli import build_parser
from pdf_toc_cloud.frontend.web_app import create_web_server
from pdf_toc_cloud.frontend.web_state import WebAppController


class WebFrontendTests(unittest.TestCase):
    def test_cli_web_flags_parse(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["--browser", "--no-open", "--port", "8765", "--mode", "simple"])
        self.assertTrue(args.browser)
        self.assertTrue(args.no_open)
        self.assertEqual(args.port, 8765)
        self.assertEqual(args.mode, "simple")

    def test_controller_config_presets_and_backup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            active_cfg = tmp_path / "llm.json"
            data_dir = tmp_path / "llm_data"
            backup_cfg = data_dir / "backup_llm.json"

            with (
                mock.patch.object(config_mod, "ACTIVE_LLM_CONFIG_PATH", active_cfg),
                mock.patch.object(config_mod, "LLM_DATA_DIR", data_dir),
                mock.patch.object(config_mod, "BACKUP_LLM_CONFIG_PATH", backup_cfg),
                mock.patch.object(config_mod, "_candidate_config_paths", return_value=[active_cfg]),
            ):
                ctrl = WebAppController()
                ctrl.save_config(
                    {
                        "api_base": "https://example.com/v1",
                        "api_key": "sk-initial-111",
                        "model": "qwen3-vl-plus",
                        "pipeline_mode": "simple",
                        "global_concurrency": 16,
                    }
                )
                self.assertTrue(active_cfg.is_file())

                ctrl.save_config(
                    {
                        "api_base": "https://example.com/v1",
                        "api_key": "sk-preset-222",
                        "model": "qwen3.5-397b-a17b",
                        "pipeline_mode": "auto",
                        "global_concurrency": 32,
                    },
                    preset_name="qwen35",
                )
                self.assertTrue((data_dir / "qwen35.json").is_file())

                loaded = ctrl.load_preset("qwen35.json")
                self.assertEqual(loaded["config"]["model"], "qwen3.5-397b-a17b")
                self.assertEqual(loaded["config"]["api_key"], "sk-preset-222")
                self.assertTrue(backup_cfg.is_file())
                backup_raw = json.loads(backup_cfg.read_text(encoding="utf-8"))
                self.assertEqual(backup_raw["model"], "qwen3-vl-plus")

    def test_http_server_routes_and_book_detail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work_dir = Path(tmp) / "work"
            work_dir.mkdir(parents=True, exist_ok=True)
            (work_dir / "toc_result.json").write_text(
                json.dumps(
                    {
                        "total_pages": 338,
                        "toc_ranges": [[5, 8]],
                        "offset": 10,
                        "review_status": "SKIPPED_OFF",
                        "timings": {"triage": 1.8, "grid_locate": 2.4, "s1_extract": 7.5, "total": 11.7},
                        "toc_items_count": 2,
                        "items": [[1, "第一章 绪论", 1], [2, "1.1 概述", 3]],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            ctrl = WebAppController()
            ctrl._books = [
                {
                    "id": 1,
                    "name": "sample.pdf",
                    "relative": "sample.pdf",
                    "source": str(Path(tmp) / "sample.pdf"),
                    "output": str(Path(tmp) / "out.pdf"),
                    "work_dir": str(work_dir),
                    "status": "processed",
                    "stage": "done",
                    "toc_count": 2,
                    "page_count": 338,
                    "elapsed": 11.7,
                    "summary": "toc_items=2",
                    "error": "",
                    "timings": {"triage": 1.8, "total": 11.7},
                }
            ]

            server, url = create_web_server(ctrl, port=0, dialog_picker=lambda _k: str(work_dir))
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                with urllib.request.urlopen(f"{url}/") as resp:
                    self.assertEqual(resp.status, 200)
                    html = resp.read().decode("utf-8")
                    self.assertIn("PDF TOC Cloud", html)

                with urllib.request.urlopen(f"{url}/assets/app.js") as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertIn("EventSource", resp.read().decode("utf-8"))

                with urllib.request.urlopen(f"{url}/assets/style.css") as resp:
                    self.assertEqual(resp.status, 200)

                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(f"{url}/assets/..%2Fweb_app.py")
                self.assertEqual(ctx.exception.code, 404)

                with urllib.request.urlopen(f"{url}/api/bootstrap") as resp:
                    boot = json.loads(resp.read().decode("utf-8"))
                    self.assertIn("config", boot)
                    self.assertIn("snapshot", boot)

                with urllib.request.urlopen(f"{url}/api/books/1") as resp:
                    detail = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(detail["total_pages"], 338)
                    self.assertEqual(len(detail["items"]), 2)
                    self.assertEqual(detail["timings"]["s1_extract"], 7.5)

                # Archive into history and replace current batch; book 1 must still be inspectable
                with ctrl._lock:
                    ctrl._record_history_locked(ctrl._books[0])
                    ctrl._books = []

                with urllib.request.urlopen(f"{url}/api/books/1") as resp:
                    hist_detail = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(hist_detail["book"]["name"], "sample.pdf")
                    self.assertEqual(len(hist_detail["items"]), 2)

                req = urllib.request.Request(
                    f"{url}/api/history/clear",
                    data=b"{}",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req) as resp:
                    cleared = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(cleared["history"], [])

                # Retry-complex endpoint calls controller.retry_book_complex
                with mock.patch.object(ctrl, "retry_book_complex", return_value={"running": True, "books": []}) as m_retry:
                    req_retry = urllib.request.Request(
                        f"{url}/api/books/1/retry-complex",
                        data=b"{}",
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req_retry) as resp:
                        self.assertEqual(resp.status, 200)
                        retried = json.loads(resp.read().decode("utf-8"))
                        self.assertTrue(retried["running"])
                    m_retry.assert_called_once_with(1)
            finally:
                server.shutdown()
                server.server_close()

    def test_skipped_book_reads_existing_source_toc(self) -> None:
        import fitz

        with tempfile.TemporaryDirectory() as tmp:
            src_pdf = Path(tmp) / "already_has_toc.pdf"
            doc = fitz.open()
            doc.new_page()
            doc.new_page()
            doc.set_toc([[1, "Existing Ch1", 1], [2, "1.1 Intro", 2]])
            doc.save(src_pdf)
            doc.close()

            ctrl = WebAppController()
            ctrl._books = [
                {
                    "id": 7,
                    "name": src_pdf.name,
                    "relative": src_pdf.name,
                    "source": str(src_pdf),
                    "output": str(Path(tmp) / "not_written.pdf"),
                    "work_dir": str(Path(tmp) / "no_work_dir"),
                    "status": "skipped",
                    "stage": "done",
                    "toc_count": 2,
                    "page_count": 2,
                    "elapsed": 0.0,
                    "summary": "ok",
                    "error": "",
                    "timings": {},
                }
            ]
            detail = ctrl.get_book_detail(7)
            self.assertEqual(detail["toc_source"], "source")
            self.assertEqual(detail["open_pdf_path"], str(src_pdf))
            self.assertEqual(detail["open_work_dir"], "")
            self.assertEqual(detail["items"], [[1, "Existing Ch1", 1], [2, "1.1 Intro", 2]])


if __name__ == "__main__":
    unittest.main()
