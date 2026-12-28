from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

try:
    import pymupdf as fitz
except ImportError:
    import fitz  # type: ignore[no-redef]

from pdf_toc_cloud.entry.triage import run_triage
from pdf_toc_cloud.processing.pipeline import run_pipeline
from pdf_toc_cloud.processing.router import decide_route_from_probe


def _make_synthetic_pdf(path: Path, pages: int = 30) -> None:
    with fitz.open() as doc:
        for p in range(1, pages + 1):
            page = doc.new_page(width=400, height=600)
            page.insert_text((40, 80), f"Page {p} horizontal sample text line 1", fontsize=12)
            page.insert_text((40, 120), f"Page {p} horizontal sample text line 2", fontsize=12)
        doc.save(path)


class RouterAndDualLineTests(unittest.TestCase):
    def test_decide_route_from_probe_cases(self) -> None:
        # 1. Clean single-volume book -> simple
        route, _, offset = decide_route_from_probe({1: None, 20: 10, 60: 50, 100: 90, 140: 130}, {3}, 160)
        self.assertEqual(route, "simple")
        self.assertEqual(offset, 10)

        # 2. Multi-volume / missing-page offset jump -> complex
        route, _, offset = decide_route_from_probe({1: None, 20: 10, 80: 70, 140: 12, 180: 52}, set(), 200)
        self.assertEqual(route, "complex")
        self.assertIsNone(offset)

        # 3. Unnumbered PDF -> complex
        route, _, _ = decide_route_from_probe({1: None, 20: None, 60: None, 100: None}, set(), 120)
        self.assertEqual(route, "complex")

        # 4. Too few valid body points -> complex
        route, _, _ = decide_route_from_probe({1: None, 20: 10, 60: 50, 100: None}, set(), 120)
        self.assertEqual(route, "complex")

        # 5. Back-of-book TOC mark after offset -> complex
        route, _, _ = decide_route_from_probe({1: None, 20: 10, 60: 50, 100: 90, 150: None}, {150}, 160)
        self.assertEqual(route, "complex")

        # 6. Excessive front matter (offset > max(40, 25%)) -> complex
        route, _, _ = decide_route_from_probe({1: None, 60: 10, 90: 40, 120: 70}, set(), 150)
        self.assertEqual(route, "complex")

        # 7. Zero offset (no front gap) -> complex
        route, _, _ = decide_route_from_probe({1: 1, 20: 20, 60: 60, 100: 100}, set(), 120)
        self.assertEqual(route, "complex")

    def test_simple_mode_end_to_end_with_mock_llm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "simple_book.pdf"
            out = root / "out" / "simple_book.pdf"
            work = root / "out" / "附件" / "simple_book"
            _make_synthetic_pdf(src, pages=30)

            spec = run_triage(src, work)
            self.assertEqual(spec.status, "PASS")

            stages_called: list[str] = []

            def mock_llm(stage: str, prompt: str, images: list[Path]) -> str:
                del prompt, images
                stages_called.append(stage)
                if "简单偏移采样" in stage:
                    # sample_pages for 30p = [6, 12, 18, 24], offset = +4
                    return json.dumps({"pages": {"1": 2, "2": 8, "3": 14, "4": 20}})
                if "简单网格目录定位" in stage:
                    return json.dumps({"found": True, "ranges": [[2, 3]]})
                if "目录切片识别" in stage:
                    if "片1-" in stage:
                        return json.dumps({"items": [[1, "第1章 绪论", 1], [2, "1.1 概述", 5], [1, "第2章 结论", 20]]})
                    return json.dumps({"items": []})
                raise AssertionError(f"Unexpected stage: {stage}")

            job, summary = run_pipeline(
                spec, out_pdf=out, work_dir=work, call_llm=mock_llm, pipeline_mode="simple", max_workers=4
            )
            self.assertEqual(job.status, "processed")
            self.assertEqual(job.route, "simple")
            self.assertIn("route=simple", summary)
            with fitz.open(out) as doc:
                self.assertEqual(
                    doc.get_toc(),
                    [[1, "第1章 绪论", 5], [2, "1.1 概述", 9], [1, "第2章 结论", 24]],
                )

    def test_auto_mode_fast_lane_and_complex_fallback_reuses_seed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "auto_book.pdf"
            out = root / "out" / "auto_book.pdf"
            work = root / "out" / "附件" / "auto_book"
            _make_synthetic_pdf(src, pages=30)
            spec = run_triage(src, work)

            # Case A: auto routes to simple fast lane and skips simple_probe
            called_a: list[str] = []
            # _initial_probe_pages(30) -> [2, 11, 19, 28], plus {1, 30} -> [1, 2, 11, 19, 28, 30]
            probe_map = {1: [None, None, False], 2: [None, None, True], 11: [7, "E", False],
                         19: [15, "E", False], 28: [24, "E", False], 30: [26, "E", False]}
            probe_order = [1, 2, 11, 19, 28, 30]
            probe_cursor = [0]

            def mock_auto_simple(stage: str, prompt: str, images: list[Path]) -> str:
                del prompt, images
                called_a.append(stage)
                if "自动路由探针" in stage:
                    batch = probe_order[probe_cursor[0] : probe_cursor[0] + 2]
                    probe_cursor[0] += len(batch)
                    return json.dumps({"pages": {str(i + 1): probe_map[p] for i, p in enumerate(batch)}})
                if "简单网格目录定位" in stage:
                    return json.dumps({"found": True, "ranges": [[2, 3]]})
                if "目录切片识别" in stage:
                    return json.dumps({"items": [[1, "第1章", 1], [1, "第2章", 15]]})
                raise AssertionError(f"Unexpected stage: {stage}")

            job_a, _ = run_pipeline(
                spec, out_pdf=out, work_dir=work, call_llm=mock_auto_simple, pipeline_mode="auto", max_workers=4
            )
            self.assertEqual(job_a.route, "simple")
            self.assertFalse(any("简单偏移采样" in s for s in called_a))

            # Case B: auto falls back to complex when simple front grid finds nothing, reusing seed (0 Round-0 repeats)
            work_b = root / "out" / "附件" / "auto_book_b"
            out_b = root / "out" / "auto_book_b.pdf"
            called_b: list[str] = []
            probe_cursor_b = [0]

            def mock_auto_fallback(stage: str, prompt: str, images: list[Path]) -> str:
                del images
                called_b.append(stage)
                if "自动路由探针" in stage:
                    batch = probe_order[probe_cursor_b[0] : probe_cursor_b[0] + 2]
                    probe_cursor_b[0] += len(batch)
                    return json.dumps({"pages": {str(i + 1): probe_map[p] for i, p in enumerate(batch)}})
                if "简单网格目录定位" in stage:
                    return json.dumps({"found": False, "ranges": []})
                if "页码多叉细化" in stage:
                    import re
                    m = re.search(r"共 (\d+) 格", prompt)
                    cnt = int(m.group(1)) if m else 1
                    # Return None for front matter probes so span stays [11..30] -> [7..26]
                    return json.dumps({"pages": {str(i + 1): None for i in range(cnt)}})
                if "目录抽样定位" in stage:
                    import re
                    m = re.search(r"共 (\d+) 格", prompt)
                    cnt = int(m.group(1)) if m else 1
                    return json.dumps({"toc": [True] * cnt})
                if "整页目录" in stage:
                    return json.dumps({"items": [[1, "第#章", "第1章 绪论", 7], [1, "第#章", "第2章 结论", 15]]})
                raise AssertionError(f"Unexpected stage: {stage}")

            job_b, _ = run_pipeline(
                spec, out_pdf=out_b, work_dir=work_b, call_llm=mock_auto_fallback, pipeline_mode="auto", max_workers=4
            )
            self.assertEqual(job_b.route, "complex")
            self.assertFalse(any("全书锚点初探" in s for s in called_b))


if __name__ == "__main__":
    unittest.main()
