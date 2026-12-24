from __future__ import annotations

import json
from pathlib import Path
import re
import tempfile
import unittest

try:
    import pymupdf as fitz
except ImportError:
    import fitz  # type: ignore[no-redef]

from pdf_toc_cloud.core.models import (
    PageSpan,
    TocEntry,
    analyze_span_gaps,
    extract_physical_gaps,
    map_printed_page_in_spans,
    map_toc_items_to_physical,
    merge_page_spans,
)
from pdf_toc_cloud.entry.triage import run_triage
from pdf_toc_cloud.frontend.config import DEFAULT_CONFIG, load_api_config
from pdf_toc_cloud.processing.cloud_locator import (
    build_cloud_page_map,
    locate_toc_pages_across_gaps,
    parse_anchor_pages,
    parse_grid_toc_range,
)
from pdf_toc_cloud.processing.llm_client import parse_json_object
from pdf_toc_cloud.processing.pipeline import run_pipeline
from pdf_toc_cloud.processing.toc_apply import apply_toc
from pdf_toc_cloud.processing.toc_recognition import clean_and_dedup_entries, needs_s2_review


class ProcessingProtocolTests(unittest.TestCase):
    def test_parse_json_object_strips_fences_and_validates(self) -> None:
        self.assertEqual(parse_json_object('{"a": 1}'), {"a": 1})
        self.assertEqual(parse_json_object('```json\n{"pages": [1, null, 3]}\n```'), {"pages": [1, None, 3]})
        with self.assertRaises(ValueError):
            parse_json_object("not json at all")
        with self.assertRaises(ValueError):
            parse_json_object("[1, 2, 3]")

    def test_parse_anchor_and_grid_json(self) -> None:
        self.assertEqual(parse_anchor_pages('{"pages": [2, 8, 11, 14]}', 4), [2, 8, 11, 14])
        self.assertEqual(parse_anchor_pages('{"P1": 2, "P2": null, "P3": 11}', 3), [2, None, 11])
        self.assertEqual(parse_grid_toc_range('{"found": true, "ranges": [[2, 3]]}'), (True, [(2, 3)]))
        self.assertEqual(parse_grid_toc_range('{"found": false, "ranges": []}'), (False, []))

    def test_page_span_merge_gap_analysis_and_mapping(self) -> None:
        # Adjacent spans with same offset merge into a single pair
        merged = merge_page_spans(
            [
                PageSpan(24, 100, 1, 77),
                PageSpan(101, 200, 78, 177),
            ]
        )
        self.assertEqual([s.to_pair() for s in merged], [[[24, 200], [1, 177]]])

        # Insert pages + missing pages + multivolume boundary detection
        multi = merge_page_spans(
            [
                PageSpan(18, 100, 1, 83),
                PageSpan(103, 200, 84, 181),   # 2 unnumbered insert pages (101..102)
                PageSpan(201, 250, 184, 233),  # 2 missing printed pages (182..183)
                PageSpan(265, 400, 1, 136),    # Volume 2 starts after front matter 251..264
            ]
        )
        gaps = analyze_span_gaps(multi, total_pages=400)
        self.assertEqual(
            [g["kind"] for g in gaps],
            ["front_matter", "insert_pages", "missing_pages", "next_volume_front"],
        )
        self.assertEqual(gaps[0]["phys_range"], [1, 17])
        self.assertEqual(gaps[3]["phys_range"], [251, 264])

        # Exact hit & gap extrapolation
        vol1_spans = multi[:3]
        self.assertEqual(map_printed_page_in_spans(vol1_spans, 1), 18)
        self.assertEqual(map_printed_page_in_spans(vol1_spans, 84), 103)
        self.assertEqual(map_printed_page_in_spans(vol1_spans, 184), 201)

    def test_clean_dedup_needs_s2_and_config_defaults(self) -> None:
        raw_entries = [
            TocEntry(1, "目录", None),
            TocEntry(1, "第1章 绪论", 1),
            TocEntry(1, "第1章 绪论", 1),
            TocEntry(2, "1.1 背景", 2),
            TocEntry(2, "1.2 目标", 4),
            TocEntry(1, "第2章 方法", 10),
            TocEntry(2, "2.1 原理", 12),
        ]
        cleaned = clean_and_dedup_entries(raw_entries)
        self.assertEqual(len(cleaned), 5)
        self.assertEqual(cleaned[0].title, "第1章 绪论")

        need, reason = needs_s2_review(cleaned)
        self.assertFalse(need)
        self.assertEqual(reason, "local_ok")

        broken = [
            TocEntry(1, "第1章", 10),
            TocEntry(2, "1.1", 50),
            TocEntry(2, "1.2", 20),
            TocEntry(2, "1.3", 60),
            TocEntry(2, "1.4", 30),
            TocEntry(2, "1.5", 70),
            TocEntry(2, "1.6", 40),
        ]
        need_broken, reason_broken = needs_s2_review(broken)
        self.assertTrue(need_broken)
        self.assertIn("page_inversions", reason_broken)

        with tempfile.TemporaryDirectory() as tmp:
            partial_cfg = Path(tmp) / "partial.json"
            partial_cfg.write_text(json.dumps({"api_key": "sk-test"}), encoding="utf-8")
            loaded = load_api_config(partial_cfg)
            self.assertEqual(loaded["api_key"], "sk-test")
            self.assertEqual(loaded["s2_mode"], DEFAULT_CONFIG["s2_mode"])
            self.assertEqual(loaded["global_concurrency"], DEFAULT_CONFIG["global_concurrency"])
            self.assertEqual(loaded["llm_timeout_sec"], DEFAULT_CONFIG["llm_timeout_sec"])

    def test_monotonic_span_mapping_single_continuous_and_restarted_multivolume(self) -> None:
        # 1. Continuous-numbered multivolume with middle TOC gap (216..240)
        cont_spans = [
            PageSpan(16, 215, 1, 200),
            PageSpan(241, 500, 201, 460),
        ]
        cont_toc = [
            (1, "第1章", 1),
            (2, "1.1", 10),
            (2, "1.2", 10),  # same-page sibling stays in span 0
            (1, "第10章", 200),
            (1, "第11章", 201),  # advances to span 1
            (1, "第20章", 460),
        ]
        self.assertEqual(
            map_toc_items_to_physical(cont_spans, cont_toc, total_pages=500),
            [
                (1, "第1章", 16),
                (2, "1.1", 25),
                (2, "1.2", 25),
                (1, "第10章", 215),
                (1, "第11章", 241),
                (1, "第20章", 500),
            ],
        )

        # 2. Restarted multivolume with leading preface before Vol 1 Chapter 1 via apply_toc
        restarted_spans = [
            PageSpan(24, 223, 1, 200),
            PageSpan(240, 489, 1, 250),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "multi.pdf"
            out = root / "multi_out.pdf"
            with fitz.open() as doc:
                for _ in range(500):
                    doc.new_page(width=200, height=300)
                doc.save(src)
            toc_items = [
                (1, "前言", 20),
                (1, "第1章 上册", 1),
                (2, "1.1 同页一", 10),
                (2, "1.2 同页二", 10),
                (1, "第10章 上册末", 200),
                (1, "第1章 下册", 1),
                (1, "第12章 下册末", 250),
            ]
            apply_toc(
                src,
                toc_items,
                out,
                offset=23,
                page_map={"total_pages": 500, "spans": [s.to_pair() for s in restarted_spans]},
            )
            with fitz.open(out) as doc:
                written = doc.get_toc()
        self.assertEqual(
            written,
            [
                [1, "前言", 20],
                [1, "第1章 上册", 24],
                [2, "1.1 同页一", 33],
                [2, "1.2 同页二", 33],
                [1, "第10章 上册末", 223],
                [1, "第1章 下册", 240],
                [1, "第12章 下册末", 489],
            ],
        )

        # 3. Killer case A: Vol 1 missing scanned page 105 must NOT jump to Vol 2
        missing_spans = [
            PageSpan(16, 119, 1, 104),    # Vol 1 part 1 (offset=15)
            PageSpan(120, 214, 106, 200), # Vol 1 part 2 (offset=14, page 105 missing)
            PageSpan(230, 479, 1, 250),   # Vol 2 (offset=229)
        ]
        missing_toc = [
            (1, "第1章", 1),
            (1, "第4章", 104),
            (1, "第5章(缺扫105)", 105),
            (1, "第6章", 106),
            (1, "第10章", 200),
            (1, "下册第1章", 1),
            (1, "下册末章", 250),
        ]
        missing_mapped = map_toc_items_to_physical(missing_spans, missing_toc, total_pages=480)
        self.assertEqual([p for _l, _t, p in missing_mapped[:2]], [16, 119])
        self.assertIn(missing_mapped[2][2], (119, 120))  # stays in Vol 1, never jumps to Vol 2 (334)
        self.assertEqual([p for _l, _t, p in missing_mapped[3:]], [120, 214, 230, 479])

        # 4. Killer case B: Vol 1 OCR typo (40 -> 450 -> 46) rescued by sandwich clamping without jumping to Vol 2
        typo_spans = [
            PageSpan(16, 215, 1, 200),    # Vol 1 (offset=15)
            PageSpan(230, 479, 1, 250),   # Vol 2 (offset=229)
        ]
        typo_toc = [
            (1, "第1章", 1),
            (1, "第2章", 40),
            (1, "第3章(误认450)", 450),
            (2, "3.1", 46),
            (1, "第10章", 200),
            (1, "下册第1章", 1),
            (1, "下册末章", 250),
        ]
        typo_mapped = map_toc_items_to_physical(typo_spans, typo_toc, total_pages=480)
        self.assertEqual(
            [p for _l, _t, p in typo_mapped],
            [16, 55, 61, 61, 215, 230, 479],
        )

        # 5. Three-volume omnibus with narrower Vol 2/3 spans missing page 1, Vol 2/3 prefaces & trailing refs
        three_vol_spans = [
            PageSpan(7, 454, 1, 448),     # Vol 1 (offset=6)
            PageSpan(463, 870, 2, 409),   # Vol 2 (offset=461, page 1 unnumbered)
            PageSpan(881, 1188, 2, 309),  # Vol 3 (offset=879, page 1 unnumbered)
        ]
        three_vol_toc = [
            (1, "第 1 章", 1),
            (1, "第 2 章", 81),
            (1, "第 3 章", 153),
            (1, "第 4 章", 245),
            (1, "第 6 章", 328),
            (1, "参考文献", 449),
            (1, "前言", 2),
            (1, "第 7 章", 1),
            (1, "第 8 章", 54),
            (1, "第 11 章", 296),
            (1, "参考文献", 412),
            (1, "前言", 1),
            (1, "第 12 章", 1),
            (1, "第 13 章", 77),
            (1, "第 16 章", 244),
        ]
        three_vol_phys = [5, 5, 5, 6, 6, 6, 459, 459, 460, 461, 462, 877, 877, 878, 880]
        # Works BOTH with toc_phys_pages and without toc_phys_pages (master TOC)!
        for tp_arg in (three_vol_phys, None):
            res = map_toc_items_to_physical(
                three_vol_spans, three_vol_toc, total_pages=1188, toc_phys_pages=tp_arg
            )
            phys_out = [p for _l, _t, p in res]
            # Vol 1: 7, 87, 159, 251, 334, 455
            self.assertEqual(phys_out[:6], [7, 87, 159, 251, 334, 455])
            # Vol 2: preface & Ch7 in 455..463, Ch8=515, Ch11=757, Ref=873
            self.assertTrue(455 <= phys_out[6] <= 463)
            self.assertTrue(455 <= phys_out[7] <= 463)
            self.assertEqual(phys_out[8:11], [515, 757, 873])
            # Vol 3: preface & Ch12 in 871..881, Ch13=956, Ch16=1123
            self.assertTrue(871 <= phys_out[11] <= 881)
            self.assertTrue(871 <= phys_out[12] <= 881)
            self.assertEqual(phys_out[13:15], [956, 1123])

    def test_end_to_end_triage_and_pipeline_with_mock_llm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_pdf = root / "demo.pdf"
            out_pdf = root / "out" / "demo.pdf"
            work_dir = root / "out" / "附件" / "demo"

            # Create a 24-page horizontal-text synthetic PDF (body starts at physical page 5, offset = 4)
            with fitz.open() as doc:
                for p in range(1, 25):
                    page = doc.new_page(width=400, height=600)
                    page.insert_text((40, 80), f"Page {p} horizontal sample text line 1", fontsize=12)
                    page.insert_text((40, 120), f"Page {p} horizontal sample text line 2", fontsize=12)
                doc.save(src_pdf)

            def _extract_prompt_pages(prompt: str) -> list[int]:
                m = re.search(r"物理页顺序为：(\[[^\]]+\])", prompt)
                return json.loads(m.group(1)) if m else []

            def mock_vlm(stage: str, prompt: str, images: list[Path]) -> str:
                del images
                if "锚点" in stage or "细化" in stage:
                    # Physical page -> printed page = phys - 4 (body_start=5, offset=4)
                    pages = [p - 4 for p in _extract_prompt_pages(prompt)]
                    return json.dumps({"pages": pages})
                if "网格" in stage:
                    return json.dumps({"found": True, "ranges": [[2, 3]]})
                if "片1-" not in stage:
                    return json.dumps({"items": []})
                return json.dumps(
                    {
                        "items": [
                            [1, "第1章 绪论", 1],
                            [2, "1.1 背景", 2],
                            [1, "第2章 方法", 6],
                            [2, "2.1 Windows 11", 8],
                        ]
                    },
                    ensure_ascii=False,
                )

            def mock_s2(stage: str, prompt: str, images: list[Path]) -> str:
                del stage, prompt, images
                return json.dumps(
                    {
                        "status": "PATCH",
                        "summary": "测试书籍目录。",
                        "patches": [{"op": "update", "id": 3, "title": "第2章 核心方法"}],
                    },
                    ensure_ascii=False,
                )

            spec = run_triage(src_pdf, work_dir, call_llm=mock_vlm)
            self.assertEqual(spec.status, "PASS")
            self.assertEqual(spec.volumes[0].body_start, 5)
            self.assertEqual(spec.volumes[0].anchor_offset, 4)
            self.assertEqual(spec.page_map_data.get("spans"), [[[5, 24], [1, 20]]])
            self.assertFalse((work_dir / "page_map.json").exists())

            job, _summary = run_pipeline(
                spec,
                out_pdf=out_pdf,
                work_dir=work_dir,
                call_llm=mock_vlm,
                call_content_llm=mock_s2,
                s2_mode="always",
            )
            self.assertEqual(job.status, "processed")
            self.assertTrue(out_pdf.exists())
            attachment_pdf = work_dir / out_pdf.name
            self.assertTrue(attachment_pdf.exists())
            self.assertTrue((work_dir / "toc_result.json").exists())
            timings_path = work_dir / "timings.json"
            self.assertTrue(timings_path.exists())
            timings_data = json.loads(timings_path.read_text(encoding="utf-8"))
            self.assertGreaterEqual(timings_data["total_sec"], 0.0)
            for stage_name in ("grid_locate", "render_slice", "s1_extract", "pre_normalize", "s2_review", "apply_toc"):
                self.assertIn(stage_name, timings_data["stages"])
            # Verify no redundant markdown intermediate files were created
            self.assertFalse((work_dir / "toc_clean.md").exists())
            self.assertFalse((work_dir / "toc_pages_merged_raw.md").exists())
            self.assertFalse((work_dir / "toc_pages_joined.md").exists())
            self.assertFalse((work_dir / "toc_review_summary.md").exists())
            self.assertFalse((work_dir / "process_meta.txt").exists())

            with fitz.open(out_pdf) as doc:
                toc = doc.get_toc()
            self.assertEqual(
                toc,
                [
                    [1, "第1章 绪论", 5],
                    [2, "1.1 背景", 6],
                    [1, "第2章 核心方法", 10],
                    [2, "2.1 Windows 11", 12],
                ],
            )


    def test_adaptive_bisect_page_map_single_and_multivolume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf_500 = root / "book500.pdf"
            with fitz.open() as doc:
                for _ in range(500):
                    doc.new_page(width=200, height=300)
                doc.save(pdf_500)

            def _prompt_pages(prompt: str) -> list[int]:
                m = re.search(r"物理页顺序为：(\[[^\]]+\])", prompt)
                return json.loads(m.group(1)) if m else []

            # 1. Single-volume fast path: 1 VLM call, 1 PageSpan
            calls = 0

            def single_vlm(_stage: str, prompt: str, _images: list[Path]) -> str:
                nonlocal calls
                calls += 1
                pages = [p - 15 for p in _prompt_pages(prompt)]
                return json.dumps({"pages": pages})

            pm_single, body_s, off_s = build_cloud_page_map(pdf_500, 500, root / "w1", single_vlm)
            self.assertEqual(calls, 1)
            self.assertEqual((body_s, off_s), (16, 15))
            self.assertEqual(pm_single["spans"], [[[16, 500], [1, 485]]])

            # 2. Two-volume omnibus: Vol 1 (16..215 <-> 1..200), gap (216..240), Vol 2 (241..500 <-> 1..260)
            def multi_vlm(_stage: str, prompt: str, _images: list[Path]) -> str:
                out = []
                for phys in _prompt_pages(prompt):
                    if 16 <= phys <= 215:
                        out.append(phys - 15)
                    elif 241 <= phys <= 500:
                        out.append(phys - 240)
                    else:
                        out.append(None)
                return json.dumps({"pages": out})

            pm_multi, body_m, off_m = build_cloud_page_map(pdf_500, 500, root / "w2", multi_vlm)
            self.assertEqual((body_m, off_m), (16, 15))
            self.assertEqual(len(pm_multi["spans"]), 2)
            self.assertEqual(pm_multi["spans"][0][0][0], 16)
            self.assertEqual(pm_multi["spans"][1][0][0], 241)
            self.assertGreaterEqual(pm_multi["spans"][1][0][1], 498)
            gap_kinds = [g["kind"] for g in pm_multi["gaps"]]
            self.assertEqual(gap_kinds, ["front_matter", "next_volume_front"])

            # 3. Reverse-order PDF rejected
            def rev_vlm(_stage: str, prompt: str, _images: list[Path]) -> str:
                pages = [600 - p for p in _prompt_pages(prompt)]
                return json.dumps({"pages": pages})

            with self.assertRaisesRegex(RuntimeError, "倒序"):
                build_cloud_page_map(pdf_500, 500, root / "w3", rev_vlm)


    def test_locate_toc_pages_across_multiple_gaps_and_ignore_empty_gaps(self) -> None:
        spans = [
            PageSpan(16, 119, 1, 104),
            PageSpan(120, 215, 106, 201),  # 0-width missing page gap -> skipped
            PageSpan(241, 497, 1, 257),
        ]
        gaps = extract_physical_gaps(spans, total_pages=500)
        self.assertEqual(gaps, [(1, 15), (216, 240), (498, 500)])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf_500 = root / "multi.pdf"
            with fitz.open() as doc:
                for _ in range(500):
                    doc.new_page(width=200, height=300)
                doc.save(pdf_500)

            def mock_grid(stage: str, _prompt: str, _images: list[Path]) -> str:
                if "1-15" in stage:
                    return json.dumps({"found": True, "ranges": [[7, 15]]})
                if "216-240" in stage:
                    return json.dumps({"found": True, "ranges": [[222, 230]]})
                return json.dumps({"found": False, "ranges": []})

            toc_pages, toc_ranges = locate_toc_pages_across_gaps(pdf_500, gaps, root / "g", mock_grid)
            self.assertEqual(toc_ranges, [[7, 15], [222, 230]])
            self.assertEqual(toc_pages, list(range(7, 16)) + list(range(222, 231)))


if __name__ == "__main__":
    unittest.main()
