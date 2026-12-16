from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

try:
    import pymupdf as fitz
except ImportError:
    import fitz

from reorganize_toc_two_stage.main import _save_watermarked_candidate_png
from reorganize_toc_two_stage.page_map import (
    _clean_header_footer_text,
    _dominant_segment_offset,
    _interpolate_missing_pages,
    recognize_printed_page_no,
)
from reorganize_toc_two_stage.toc_scan import keep_first_candidates_per_consecutive_run


class HeaderFooterNoiseTests(unittest.TestCase):
    def _eval_top_left_text(self, text: str, expected: int | None = 15) -> int | None:
        with fitz.open() as doc:
            page = doc.new_page(width=400, height=600)

            def fake_crop(_page, ocr, region, scale):
                del _page, ocr, scale
                if region == (0.00, 0.00, 0.40, 0.15):
                    return [{"text": text, "score": 0.99, "box": None}]
                return []

            with patch("reorganize_toc_two_stage.page_map._ocr_crop_entries", side_effect=fake_crop):
                printed, _score, _cands = recognize_printed_page_no(
                    page,
                    ocr=None,
                    scale=1.5,
                    expected_printed_page=expected,
                    max_printed_page=500,
                )
                return printed

    def test_running_headers_extracted_accurately(self):
        self.assertEqual(self._eval_top_left_text("14地理学与生活", expected=14), 14)
        self.assertEqual(self._eval_top_left_text("14天文学导论", expected=14), 14)
        self.assertEqual(self._eval_top_left_text("14人类简史", expected=14), 14)
        self.assertEqual(self._eval_top_left_text("第1章绪论15", expected=15), 15)
        self.assertEqual(self._eval_top_left_text("Chapter 2 Climate 42", expected=42), 42)

    def test_body_units_and_figures_rejected(self):
        for noisy in (
            "量为100kg",
            "图1.12",
            "图1.14 地球系统",
            "表3-2 统计值",
            "速度为20m/s",
            "高15米，宽12米",
            "2024年5月3日",
            "第12章",
        ):
            with self.subTest(noisy=noisy):
                self.assertIsNone(self._eval_top_left_text(noisy, expected=14))

    def test_clean_header_footer_helper(self):
        self.assertEqual(_clean_header_footer_text("第1章 绪论 15"), "绪论 15")
        self.assertEqual(_clean_header_footer_text("图1.12 地球自转"), "地球自转")


class PageMapInterpolationTests(unittest.TestCase):
    def test_dominant_segment_offset_prefers_longer_span(self):
        segments = [
            {"from_physical": 24, "to_physical": 26, "from_printed": 1, "to_printed": 3, "offset": 23},
            {"from_physical": 30, "to_physical": 300, "from_printed": 7, "to_printed": 277, "offset": 23},
            {"from_physical": 28, "to_physical": 29, "from_printed": 1, "to_printed": 2, "offset": 27},
        ]
        self.assertEqual(_dominant_segment_offset(segments, fallback_offset=27), 23)

    def test_piecewise_interpolation_preserves_missing_page_offset_shift(self):
        # Printed 1..10 have offset +20 (phys 21..30); printed 11 is unnumbered divider;
        # after 2 missing scanned pages, printed 15..20 have offset +18 (phys 33..38).
        pages = {str(p): (p + 20) for p in range(1, 11)}
        for p in range(11, 15):
            pages[str(p)] = None
        for p in range(15, 21):
            pages[str(p)] = p + 18

        filled = _interpolate_missing_pages(
            pages,
            right_printed_page=20,
            total_pages=50,
            default_offset=20,
        )
        self.assertEqual(filled, 4)
        self.assertEqual(pages["11"], 31)
        self.assertEqual(pages["12"], 32)
        # Clamped cleanly below right neighbor phys=33
        self.assertLess(pages["14"], pages["15"])


class CandidatePruningAndWatermarkTests(unittest.TestCase):
    def test_keep_first_candidates_retains_explicit_toc_titles(self):
        rows = [
            {"physical_page": 8, "matched_block": "第1章"},
            {"physical_page": 9, "matched_block": "第2章"},
            {"physical_page": 10, "matched_block": "第3章"},
            {"physical_page": 11, "matched_block": "第4章"},
            {"physical_page": 12, "matched_block": "简明目录"},
            {"physical_page": 13, "matched_block": "目录"},
            {"physical_page": 14, "matched_block": "第2章"},
        ]
        kept = keep_first_candidates_per_consecutive_run(rows, keep_count=3)
        self.assertEqual([r["physical_page"] for r in kept], [8, 9, 10, 12, 13])

    def test_watermarked_candidate_png_adds_top_banner(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cand.png"
            with fitz.open() as doc:
                page = doc.new_page(width=200, height=300)
                _save_watermarked_candidate_png(page, 1.5, 13, out)
            self.assertTrue(out.exists())
            pix = fitz.Pixmap(str(out))
            self.assertEqual(pix.width, 300)
            self.assertGreater(pix.height, 450)


if __name__ == "__main__":
    unittest.main()
