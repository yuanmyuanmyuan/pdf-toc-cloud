from __future__ import annotations

import json
from pathlib import Path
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
    map_printed_page_in_spans,
    map_toc_items_to_physical,
    merge_page_spans,
)
from pdf_toc_cloud.frontend.config import DEFAULT_CONFIG, load_api_config
from pdf_toc_cloud.processing.llm_client import parse_json_object
from pdf_toc_cloud.processing.simple_line import clean_and_dedup_entries, parse_grid_toc_range
from pdf_toc_cloud.processing.toc_apply import apply_toc


class ProcessingProtocolTests(unittest.TestCase):
    def test_parse_json_object_strips_fences_and_validates(self) -> None:
        self.assertEqual(parse_json_object('{"a": 1}'), {"a": 1})
        self.assertEqual(parse_json_object('```json\n{"pages": [1, null, 3]}\n```'), {"pages": [1, None, 3]})
        with self.assertRaises(ValueError):
            parse_json_object("not json at all")
        with self.assertRaises(ValueError):
            parse_json_object("[1, 2, 3]")

    def test_parse_grid_json(self) -> None:
        self.assertEqual(parse_grid_toc_range('{"found": true, "ranges": [[2, 3]]}'), (True, [(2, 3)]))
        self.assertEqual(parse_grid_toc_range('{"found": false, "ranges": []}'), (False, []))

    def test_page_span_merge_gap_analysis_and_mapping(self) -> None:
        merged = merge_page_spans([PageSpan(24, 100, 1, 77), PageSpan(101, 200, 78, 177)])
        self.assertEqual([s.to_pair() for s in merged], [[[24, 200], [1, 177]]])

        multi = merge_page_spans(
            [
                PageSpan(18, 100, 1, 83),
                PageSpan(103, 200, 84, 181),
                PageSpan(201, 250, 184, 233),
                PageSpan(265, 400, 1, 136),
            ]
        )
        gaps = analyze_span_gaps(multi, total_pages=400)
        self.assertEqual(
            [g["kind"] for g in gaps],
            ["front_matter", "insert_pages", "missing_pages", "next_volume_front"],
        )
        self.assertEqual(gaps[0]["phys_range"], [1, 17])
        self.assertEqual(gaps[3]["phys_range"], [251, 264])

        vol1_spans = multi[:3]
        self.assertEqual(map_printed_page_in_spans(vol1_spans, 1), 18)
        self.assertEqual(map_printed_page_in_spans(vol1_spans, 84), 103)
        self.assertEqual(map_printed_page_in_spans(vol1_spans, 184), 201)

    def test_clean_dedup_and_config_defaults(self) -> None:
        raw_entries = [
            TocEntry(1, "目录", None),
            TocEntry(1, "第1章 绪论", 1),
            TocEntry(1, "第1章 绪论", 1),
            TocEntry(2, "1.1 背景", 2),
        ]
        cleaned = clean_and_dedup_entries(raw_entries)
        self.assertEqual(len(cleaned), 2)
        self.assertEqual(cleaned[0].title, "第1章 绪论")

        with tempfile.TemporaryDirectory() as tmp:
            partial_cfg = Path(tmp) / "partial.json"
            partial_cfg.write_text(json.dumps({"api_key": "sk-test"}), encoding="utf-8")
            loaded = load_api_config(partial_cfg)
            self.assertEqual(loaded["api_key"], "sk-test")
            self.assertEqual(loaded["pipeline_mode"], DEFAULT_CONFIG["pipeline_mode"])
            self.assertEqual(loaded["global_concurrency"], DEFAULT_CONFIG["global_concurrency"])
            self.assertEqual(loaded["llm_timeout_sec"], DEFAULT_CONFIG["llm_timeout_sec"])

    def test_monotonic_span_mapping_single_continuous_and_restarted_multivolume(self) -> None:
        cont_spans = [PageSpan(16, 215, 1, 200), PageSpan(241, 500, 201, 460)]
        cont_toc = [
            (1, "第1章", 1),
            (2, "1.1", 10),
            (2, "1.2", 10),
            (1, "第10章", 200),
            (1, "第11章", 201),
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

        restarted_spans = [PageSpan(24, 223, 1, 200), PageSpan(240, 489, 1, 250)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "multi.pdf"
            out = root / "multi_out.pdf"
            with fitz.open() as doc:
                for _ in range(500):
                    doc.new_page(width=200, height=300)
                doc.save(src)
            toc_items = [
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
                [1, "第1章 上册", 24],
                [2, "1.1 同页一", 33],
                [2, "1.2 同页二", 33],
                [1, "第10章 上册末", 223],
                [1, "第1章 下册", 240],
                [1, "第12章 下册末", 489],
            ],
        )


if __name__ == "__main__":
    unittest.main()
