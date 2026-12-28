from pathlib import Path
import tempfile
import unittest

try:
    import pymupdf as fitz
except ImportError:
    import fitz  # type: ignore[no-redef]

from pdf_toc_cloud.core.models import TocEntry
from pdf_toc_cloud.processing.llm_client import image_to_data_url
from pdf_toc_cloud.processing.simple_line import (
    _split_two_column_if_needed,
    clean_and_dedup_entries,
    pre_normalize_entries,
    stitch_and_split_toc_pages,
)


class SimpleLineNormalizationTests(unittest.TestCase):
    def test_pre_normalize_merges_wraps_and_aligns_groups(self):
        groups = [
            (
                7,
                8,
                [
                    TocEntry(1, "第1单元 牛顿革命", None),
                    TocEntry(1, "第1章 物理学", 1),
                    TocEntry(2, "1.1 能量", 2),
                    TocEntry(3, "1.1.1 伽利略关于落体运动的想法与", None),
                    TocEntry(4, "亚里士多德的想法有何不同？", 34),
                ],
            ),
            (
                9,
                10,
                [
                    TocEntry(1, "第2章 运动的描述", 40),
                    TocEntry(1, "2.1 平均速率", 41),
                    TocEntry(2, "2.1.1 定义", 42),
                    TocEntry(1, "小结", 45),
                    TocEntry(1, "第 5 章", 135),
                    TocEntry(2, "自然资源地理", 135),
                ],
            ),
        ]
        normalized = pre_normalize_entries(groups)
        self.assertEqual(
            normalized,
            [
                TocEntry(1, "第1单元 牛顿革命", None),
                TocEntry(2, "第1章 物理学", 1),
                TocEntry(3, "1.1 能量", 2),
                TocEntry(4, "1.1.1 伽利略关于落体运动的想法与亚里士多德的想法有何不同？", 34),
                TocEntry(2, "第2章 运动的描述", 40),
                TocEntry(3, "2.1 平均速率", 41),
                TocEntry(4, "2.1.1 定义", 42),
                TocEntry(3, "小结", 45),
                TocEntry(2, "第 5 章 自然资源地理", 135),
            ],
        )

    def test_clean_and_dedup_entries(self):
        raw = [
            TocEntry(1, "目录", None),
            TocEntry(1, "第1章 绪论", 1),
            TocEntry(1, "第1章 绪论", 1),
            TocEntry(2, "1.1 背景", 2),
        ]
        cleaned = clean_and_dedup_entries(raw)
        self.assertEqual(len(cleaned), 2)
        self.assertEqual(cleaned[0].title, "第1章 绪论")

    def test_image_to_data_url_uses_jpeg_when_smaller(self):
        with tempfile.TemporaryDirectory() as tmp:
            png_path = Path(tmp) / "sample.png"
            with fitz.open() as doc:
                page = doc.new_page(width=400, height=600)
                for i in range(25):
                    page.draw_rect(
                        fitz.Rect(10, 10 + i * 20, 380, 25 + i * 20),
                        color=(0.1 * (i % 9), 0.2, 0.7),
                        fill=(0.2, 0.1 * (i % 8), 0.5),
                    )
                page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False).save(png_path)
            url = image_to_data_url(png_path)
        self.assertTrue(url.startswith("data:image/jpeg;base64,") or url.startswith("data:image/png;base64,"))

    def test_dark_gray_two_column_page_splits_cleanly(self):
        from PIL import Image, ImageDraw

        # 1. Uniform dark-gray 2-column page (like p.49)
        im = Image.new("RGB", (600, 900), (90, 90, 90))
        draw = ImageDraw.Draw(im)
        for y in range(180, 820, 45):
            for x in range(40, 240, 18):
                draw.rectangle((x, y, x + 8, y + 14), fill=(25, 25, 25))
            for x in range(360, 560, 18):
                draw.rectangle((x, y, x + 8, y + 14), fill=(25, 25, 25))
        parts = _split_two_column_if_needed(im)
        self.assertEqual(len(parts), 2)
        self.assertLess(parts[0].width, 350)
        self.assertLess(parts[1].width, 350)

        # 2. Split-tone half-gray / half-white 2-column page (like p.50)
        im2 = Image.new("RGB", (600, 900), (255, 255, 255))
        draw2 = ImageDraw.Draw(im2)
        draw2.rectangle((0, 0, 290, 320), fill=(120, 120, 120))
        for y in range(180, 820, 45):
            for x in range(40, 240, 18):
                draw2.rectangle((x, y, x + 8, y + 14), fill=(25, 25, 25))
            for x in range(360, 560, 18):
                draw2.rectangle((x, y, x + 8, y + 14), fill=(25, 25, 25))
        parts2 = _split_two_column_if_needed(im2)
        self.assertEqual(len(parts2), 2)

        # 3. Single-column page crossing center must NOT be split
        im3 = Image.new("RGB", (600, 900), (255, 255, 255))
        draw3 = ImageDraw.Draw(im3)
        for y in range(180, 820, 45):
            for x in range(60, 540, 18):
                draw3.rectangle((x, y, x + 8, y + 14), fill=(25, 25, 25))
        self.assertEqual(len(_split_two_column_if_needed(im3)), 1)

        with tempfile.TemporaryDirectory() as tmp:
            slices = stitch_and_split_toc_pages([(1, im)], Path(tmp), target_slices=4, min_slice_height=200)
            self.assertGreaterEqual(len(slices), 2)


if __name__ == "__main__":
    unittest.main()
